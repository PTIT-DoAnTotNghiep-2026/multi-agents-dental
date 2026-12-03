"""A3 supplementation: BYT first, bounded live PubMed fallback; never veto A2."""
import re
import time
from langchain_core.messages import HumanMessage, SystemMessage
from src.training.a3_v2_protocol import (
    A3_THINKING_V4_PROTOCOL,
    A3_THINKING_V5_PROTOCOL,
    detect_supplementation_status,
    extract_public_citations,
    make_a3_messages,
    make_a3_v4_messages,
    make_a3_v5_messages,
)

_REFUSAL_START_RE = re.compile(
    r"^(?:Các đoạn tài liệu|Tài liệu|Đoạn tài liệu|Hiện tại,\s*các đoạn|Hiện tại,\s*tài liệu|Rất tiếc|Xin lỗi|Không có thông tin|Chưa có thông tin|Nghiên cứu được cung cấp không)",
    re.IGNORECASE,
)
_REFUSAL_PHRASES = (
    "không đề cập", "chưa đề cập", "không có thông tin", "chưa có thông tin",
    "không chứa thông tin", "không cung cấp", "chưa có căn cứ", "không có căn cứ",
    "không có đủ căn cứ", "không đủ căn cứ", "chưa đủ căn cứ",
    "chưa đủ thông tin", "không đủ thông tin", "không nêu", "từ chối trả lời",
)
_PUBMED_GAP_PHRASES = (
    "chưa đủ thông tin", "chưa đủ căn cứ", "chưa đủ bằng chứng", "chưa đủ dữ liệu",
    "chưa có thông tin", "chưa có căn cứ", "chưa có bằng chứng", "chưa có dữ liệu",
    "không có thông tin", "không có căn cứ", "không có đủ căn cứ", "không đủ căn cứ",
    "không đủ thông tin", "không đề cập", "chưa đề cập", "còn thiếu", "không nêu", "chưa nêu",
)
_SCOPE_SUMMARY_RE = re.compile(
    r"(?:tài\s+liệu|đoạn\s+tài\s+liệu|nguồn|phạm\s+vi\s+(?:thực\s+tế|cụ\s+thể|của\s+các\s+tài\s+liệu|tài\s+liệu))"
    r".{0,100}?(?:chỉ\s+(?:đề\s+cập|trình\s+bày|nêu|mô\s+tả|nói\s+về|tập\s+trung|cung\s+cấp)|gồm\s*:)",
    re.IGNORECASE | re.DOTALL,
)
_P_CITE_RE = re.compile(r"\[P\d+(?:\s*,\s*P\d+)*\]")
_P_SENT_SPLIT_RE = re.compile(r"([.!?…])\s*(\[(?:P\d+(?:\s*,\s*P\d+)*)\](?:\s*\[(?:P\d+(?:\s*,\s*P\d+)*)\])*)")


def _has_uncited_gap(text: str) -> bool:
    for line in (text or "").splitlines():
        s = line.strip()
        if not s:
            continue
        marked = _P_SENT_SPLIT_RE.sub(r"\1 \2\n", s)
        for part in marked.splitlines():
            for seg in re.split(r"(?<=[.!?…])\s+(?!\[P\d+)", part.strip()):
                seg = seg.strip()
                if not seg or _P_CITE_RE.search(seg):
                    continue
                low = " ".join(seg.lower().split())
                if any(phrase in low for phrase in _PUBMED_GAP_PHRASES):
                    return True
    return False


class OpenSupplementAgent:
    def __init__(self, retriever, llm, *, coverage_check=None, local_first=False, protocol="a3_supplement_v1", pubmed_translator=None):
        self.retriever, self.llm = retriever, llm
        self.local_first = local_first
        self.protocol = protocol
        self.pubmed_translator = pubmed_translator
        # Optional semantic coverage callback(question, documents) -> bool.
        # Without one, do not confuse retrieval hits with sufficient evidence.
        self.coverage_check = coverage_check

    def _classify_v4(self, thinking: str, answer: str, used: list[str]) -> str:
        if not used:
            if any(p in answer.lower() for p in _REFUSAL_PHRASES):
                return "insufficient_evidence"
            return "invalid"
        blocks = [b.strip() for b in answer.split("\n\n") if b.strip()]
        first_para = blocks[0] if blocks else ""
        first_low = first_para.lower()
        starts_with_refusal = bool(_REFUSAL_START_RE.search(first_para)) and any(p in first_low for p in _REFUSAL_PHRASES)
        if starts_with_refusal:
            rest_cited = [b for b in blocks[1:] if _P_CITE_RE.search(b)]
            if not rest_cited:
                return "insufficient_evidence"
            if blocks[1].lower().startswith("phạm vi") or all(
                bool(_SCOPE_SUMMARY_RE.search(b))
                or "phạm vi" in b.lower()
                or "chỉ đề cập" in b.lower()
                or "chỉ trình bày" in b.lower()
                or "chỉ nêu" in b.lower()
                for b in rest_cited
            ):
                return "insufficient_evidence"
        return "added"

    def _answer(self, question, draft, docs, *, translated_bodies=None):
        thinking_mode = self.protocol in (A3_THINKING_V4_PROTOCOL, A3_THINKING_V5_PROTOCOL)
        if self.protocol == A3_THINKING_V5_PROTOCOL:
            messages = make_a3_v5_messages(question, docs, translated_bodies=translated_bodies)
        elif self.protocol == A3_THINKING_V4_PROTOCOL:
            messages = make_a3_v4_messages(question, docs, translated_bodies=translated_bodies)
        else:
            messages = make_a3_messages(question, draft, docs)
        response = self.llm.invoke([
            SystemMessage(content=messages[0]["content"]),
            HumanMessage(content=messages[1]["content"]),
        ])
        raw = response.content.strip()
        if getattr(response, "response_metadata", {}).get("limit_reached"):
            raise ValueError("A3 output invalid or truncated")
        if thinking_mode:
            think_part, boundary, ans_part = raw.partition("</think>")
            if not boundary or not ans_part.strip() or "<think>" in ans_part or "</think>" in ans_part:
                raise ValueError("A3 thiếu ranh giới <think>...</think>")
            thinking = think_part.replace("<think>", "", 1).strip()
            text = ans_part.strip()
            if text.startswith("Trả lời câu hỏi:"):
                text = text[len("Trả lời câu hỏi:"):].lstrip()
            used = extract_public_citations(text)
            status = self._classify_v4(thinking, text, used)
            if (re.search(r"\[I\d+\]", raw)
                    or set(used) - {f"P{i}" for i in range(1, len(docs)+1)}
                    or status == "invalid"):
                raise ValueError("A3 output invalid or truncated")
            return text, status, thinking
        text = raw
        used = extract_public_citations(text)
        status = detect_supplementation_status(text)
        if (re.search(r"\[I\d+\]|</?think>", text)
                or set(used) - {f"P{i}" for i in range(1, len(docs)+1)}
                or status == "invalid"):
            raise ValueError("A3 output invalid or truncated")
        return text, status, ""

    def run(self, question, draft="", *, pre_retrieved_local=None):
        started = time.perf_counter()
        result = dict(role="add_information", can_veto_a2=False, text="", evidence=[], trace={"protocol": self.protocol})
        try:
            local = list(pre_retrieved_local) if pre_retrieved_local is not None else self.retriever.search_local(question, top_k=3)
            local_res = None
            if local and self.local_first:
                try:
                    local_res = self._answer(question, draft, local)
                except (OSError, ValueError, RuntimeError) as exc:
                    result["trace"]["byt_first_pass_error"] = str(exc)
            local_text = local_res[0] if local_res else None
            local_status = local_res[1] if local_res else None
            if local_text:
                result['trace']['byt_answer'] = local_text
                if local_res[2]:
                    result['trace']['byt_thinking'] = local_res[2]
            gap = bool(local_text and _has_uncited_gap(local_text))
            # Unknown coverage falls back conservatively; at most one live search.
            covered = bool(local) and self.coverage_check is not None and self.coverage_check(question, local) is True
            if self.local_first:
                covered = bool(local_text) and local_status in ('added', 'no_new_information') and not gap
            docs = local
            result["trace"].update(local_hits=len(local), coverage="sufficient" if covered else "unknown_or_insufficient", pubmed_triggered=not covered)
            if not covered:
                try:
                    live = self.retriever.search_pubmed(question, top_k=2, ranking_query=question)
                    # Preserve cited BYT evidence (up to 2 chunks) while giving live articles room in top 3.
                    if live:
                        kept_local = []
                        if local_text:
                            for pid in extract_public_citations(local_text):
                                idx = int(pid[1:]) - 1
                                if 0 <= idx < len(local) and local[idx] not in kept_local:
                                    kept_local.append(local[idx])
                        if not kept_local:
                            kept_local = local[:1]
                        kept_local = kept_local[:2]
                        docs = kept_local + live[: max(1, 3 - len(kept_local))]
                        result["trace"]["kept_byt_ids"] = [d.id for d in kept_local]
                    else:
                        docs = local
                    result["trace"]["pubmed"] = getattr(self.retriever, "last_trace", None)
                except (OSError, ValueError, RuntimeError) as exc:
                    result["trace"]["pubmed_error"] = str(exc)
            result["evidence"] = [dict(context_id=f"P{i}", **d.model_dump()) for i, d in enumerate(docs, 1)]
            if not docs:
                result.update(status="insufficient_evidence", text="Chưa có căn cứ công khai phù hợp để bổ sung.")
                return result
            if local_res and docs == local:
                text, status, thinking = local_res
            else:
                try:
                    translated_bodies = None
                    if self.pubmed_translator is not None:
                        translated_bodies, trans_trace = self.pubmed_translator.translate_docs(docs)
                        result["trace"]["pubmed_translation"] = trans_trace
                    text, status, thinking = self._answer(question, draft, docs, translated_bodies=translated_bodies)
                    if status != "added" and local_res and local_status == "added" and local_text:
                        # Pass 2 returned valid format (e.g. insufficient_evidence) without adding value:
                        # restore the already-valid BYT supplementation AND its exact P1..P3 mapping.
                        docs = local
                        result["evidence"] = [dict(context_id=f"P{i}", **d.model_dump()) for i, d in enumerate(docs, 1)]
                        result["trace"]["pubmed_second_pass_status"] = status
                        result["trace"]["pubmed_fallback_to_byt"] = True
                        text, status, thinking = local_res
                except (OSError, ValueError, RuntimeError) as exc:
                    if local_res and local_status == "added" and local_text:
                        # Preserve already-succeeded BYT supplementation rather than discarding it on 2nd-pass failure.
                        docs = local
                        result["evidence"] = [dict(context_id=f"P{i}", **d.model_dump()) for i, d in enumerate(docs, 1)]
                        result["trace"]["pubmed_second_pass_error"] = str(exc)
                        result["trace"]["pubmed_fallback_to_byt"] = True
                        text, status, thinking = local_res
                    else:
                        raise
            if thinking:
                result["trace"]["thinking"] = thinking
            result.update(status=status, text=text)
        except (OSError, ValueError, RuntimeError) as exc:
            result.update(status="error", error=str(exc))
        result['trace']['milliseconds'] = (time.perf_counter()-started)*1000
        return result
