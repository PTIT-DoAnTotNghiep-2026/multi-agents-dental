"""A2 direct, cited Vietnamese answer; synced prompt and parser for SFT and runtime inference."""
import json
import re
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import Field

from src.protocols.evidence import Citation, Evidence, StrictModel, citation_of
from src.protocols.internal_answer import A2_V5_SYSTEM_PROMPT, _GAP_PHRASES
from src.protocols import relation_answer, thinking_answer

PROTOCOL = "internal_answer_v1"
INSUFFICIENT = "Tài liệu được cung cấp chưa đủ thông tin để trả lời câu hỏi này."
MISSING_PREFIX = "Thông tin còn thiếu:"
SYSTEM_PROMPT = A2_V5_SYSTEM_PROMPT

_CITATION = re.compile(r"\[(I\d+(?:\s*,\s*I\d+)*)\]")
_SENT_SPLIT_RE = re.compile(r"([.!?…])\s*(\[(?:I\d+(?:\s*,\s*I\d+)*)\](?:\s*\[(?:I\d+(?:\s*,\s*I\d+)*)\])*)")


def _split_segments_preserve_cites(text: str) -> list[str]:
    """Split text into lines/sentences keeping trailing [Ix] citations attached to their sentence."""
    marked = _SENT_SPLIT_RE.sub(r"\1 \2\n", text.strip())
    return [line.strip() for line in marked.splitlines() if line.strip()]


def is_refusal_text(text: str) -> bool:
    """Return True when an uncited answer explicitly states missing/insufficient evidence in sources."""
    low = " ".join(text.lower().split())
    if not low or _CITATION.search(text):
        return False
    return low == INSUFFICIENT.lower() or any(phrase in low for phrase in _GAP_PHRASES)


def _is_uncited_gap_segment(segment: str) -> bool:
    """Return True when a standalone uncited sentence/segment states an information gap."""
    s = segment.strip()
    if not s or _CITATION.search(s):
        return False
    low = " ".join(s.lower().split())
    return any(phrase in low for phrase in _GAP_PHRASES)


def split_partial_answer(text: str) -> tuple[str, str]:
    """Split answer text into (supported_body, limitations) handling both MISSING_PREFIX and natural gap sentences."""
    if MISSING_PREFIX in text:
        body, limitations = text.split(MISSING_PREFIX, 1)
        limitations = limitations.strip()
        if not limitations or _CITATION.search(limitations):
            raise ValueError("Phần thiếu thông tin không hợp lệ")
        return body.strip(), limitations

    supported_lines: list[str] = []
    gap_parts: list[str] = []
    # Walk paragraphs preserving blank lines for block-level citation validation
    for para in text.strip().splitlines():
        stripped_line = para.strip()
        if not stripped_line:
            supported_lines.append("")
            continue
        segments = _split_segments_preserve_cites(stripped_line)
        kept_segs: list[str] = []
        for seg in segments:
            if _is_uncited_gap_segment(seg):
                gap_parts.append(seg)
            else:
                kept_segs.append(seg)
        if kept_segs:
            supported_lines.append(" ".join(kept_segs))

    body = "\n".join(supported_lines).strip()
    limitations = " ".join(gap_parts).strip()
    return body, limitations


class InternalAnswer(StrictModel):
    status: Literal["answered", "partial", "insufficient_evidence"]
    text: str
    citations: list[Citation] = Field(default_factory=list)
    limitations: str = ""
    missing_aspects: list[str] = Field(default_factory=list)
    supported_text: str | None = None
    protocol: str = PROTOCOL


def make_messages(question, evidence, history=None):
    if not question.strip():
        raise ValueError("Câu hỏi rỗng")
    if len(evidence) > 3 or any(e.warehouse != "internal" or
            e.metadata.get("warehouse") != "internal" for e in evidence):
        raise ValueError("A2 chỉ nhận tối đa 3 đoạn nội bộ")
    lines = [f"Câu hỏi: {question.strip()}", "", "Tài liệu:"]
    lines.extend(f"[{e.evidence_id}] {e.content.strip()}" for e in evidence)
    text = "\n".join(lines)
    if history:
        # Prior generated answers must not become an internal knowledge source.
        previous = [turn for turn in history if turn.get("role") == "user"][-2:]
        if previous:
            text += "\n\nCâu hỏi trước để hiểu chủ đề:\n" + "\n".join(
                turn["content"][:600] for turn in previous)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text}]


def parse_answer(raw, evidence, *, require_block_citations=True):
    text = raw.strip()
    if not text:
        raise ValueError("A2 trả nội dung rỗng")
    if text.startswith(("{", "```")) or "<think>" in text or "</think>" in text:
        raise ValueError("A2 trả sai giao thức văn bản")
    catalog = {e.evidence_id: e for e in evidence}
    if re.search(r"\[[^\]\n]+\]", _CITATION.sub("", text)):
        raise ValueError("A2 dùng định dạng trích dẫn không hợp lệ")
    used = list(dict.fromkeys(key.strip() for match in _CITATION.finditer(text)
                             for key in match.group(1).split(",")))
    if not used:
        if is_refusal_text(text):
            return InternalAnswer(status="insufficient_evidence", text=text)
        raise ValueError("A2 thiếu trích dẫn hoặc dùng mã ngoài ngữ cảnh")
    if set(used) - set(catalog):
        raise ValueError("A2 thiếu trích dẫn hoặc dùng mã ngoài ngữ cảnh")

    body, limitations = split_partial_answer(text)
    if not body:
        raise ValueError("A2 thiếu phần nội dung có trích dẫn")
    # Check source syntax on supported blocks; do not claim semantic verification by this parser.
    blocks = re.split(r"\n\s*\n|\n(?=\s*[-*•]\s)", body) if require_block_citations else ()
    for block in blocks:
        if block.strip() and not _CITATION.search(block):
            if not block.strip().startswith("#") and not block.rstrip().endswith(":"):
                raise ValueError("Có đoạn trả lời chưa gắn nguồn")
    return InternalAnswer(status="partial" if limitations else "answered", text=text,
                          limitations=limitations, citations=[citation_of(catalog[k]) for k in used])


class InternalAnswerAgent:
    def __init__(self, llm, evidence_selector=None, message_builder=None, protocol=PROTOCOL):
        self.llm = llm
        self.evidence_selector = evidence_selector
        self.message_builder = message_builder or make_messages
        self.protocol = protocol
        self.last_trace = []

    def _invoke(self, messages):
        message_types = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}
        response = self.llm.invoke([message_types[m["role"]](content=m["content"]) for m in messages])
        metadata = getattr(response, "response_metadata", {})
        self.last_trace.append(dict(protocol=self.protocol, raw=response.content,
                                    model_identity=getattr(self.llm, "identity", None), **metadata))
        return response.content, metadata.get("limit_reached")

    def _relation_result(self, text, evidence, gaps):
        if not relation_answer.citation_ids(text):
            return InternalAnswer(status="insufficient_evidence", text=INSUFFICIENT,
                                  protocol=self.protocol, missing_aspects=gaps, supported_text="")
        result = parse_answer(text, evidence)
        result.protocol = self.protocol
        result.missing_aspects = gaps
        result.supported_text = split_partial_answer(text)[0]
        if gaps:
            result.status = "partial"
            if not result.limitations:
                result.limitations = "Tài liệu chưa đủ thông tin về " + "; ".join(gaps) + "."
                result.text += "\n\n" + result.limitations
        return result

    def _run_relation(self, messages, evidence):
        sources = {item.evidence_id: item.content for item in evidence}

        def inspect(raw, truncated):
            answer, rows, issues, gaps = relation_answer.inspect_output(raw, sources)
            if truncated:
                issues.append("Đầu ra chạm giới hạn token")
            if not issues:
                try:
                    return self._relation_result(answer, evidence, gaps), answer, rows, issues, gaps
                except ValueError as error:
                    issues.append(str(error))
            return None, answer, rows, issues, gaps

        raw, truncated = self._invoke(messages)
        result, draft, rows, issues, gaps = inspect(raw, truncated)
        self.last_trace[-1].update(valid=not issues, findings=issues)
        if result is not None:
            return result

        supported = {r["candidate_source"] for r in rows if r["relation"] == "supports"}
        protected = []
        for segment in _split_segments_preserve_cites(draft):
            ids = relation_answer.citation_ids(segment)
            # Preserve complete cited segments. Segments with unresolved sources stay editable.
            if ids and ids <= supported and not re.search(r"\[[^\]\n]+\]", _CITATION.sub("", segment)):
                protected.append(segment)
        locked = [r for r in rows if r["relation"] == "supports"]
        repair = "\n- ".join(issues)
        safeguards = json.dumps(dict(preserve_sub_questions=locked, preserve_answer_segments=protected,
                                      unresolved_aspects=gaps), ensure_ascii=False)
        correction = {"role": "user", "content": "Sửa câu trả lời trước dựa trên các đoạn nguồn ban đầu. "
                      "Giữ nguyên các mục và đoạn được đánh dấu cần giữ. Xử lý từng ý chưa giải quyết. "
                      "Nếu sai câu trích, chép nguyên văn từ đoạn thực sự hỗ trợ ý hỏi. "
                      "Trả duy nhất một JSON có đúng hai khóa sub_questions và answer.\n"
                      "Lỗi cần sửa:\n- " + repair + "\nDữ liệu đối chiếu:\n" + safeguards}
        try:
            repaired_raw, truncated = self._invoke([*messages, {"role": "assistant", "content": raw}, correction])
            result, revised, revised_rows, repair_issues, revised_gaps = inspect(repaired_raw, truncated)
            revised_segments = {relation_answer.normalize(s) for s in _split_segments_preserve_cites(revised)}
            if any(row not in revised_rows for row in locked) or any(
                    relation_answer.normalize(segment) not in revised_segments for segment in protected):
                repair_issues.append("Lượt sửa đã đổi hoặc bỏ phần trả lời được giữ lại")
            resolved = {relation_answer.normalize(r["aspect"]) for r in revised_rows if r["relation"] == "supports"}
            if any(relation_answer.normalize(gap) not in resolved and gap not in revised_gaps for gap in gaps):
                repair_issues.append("Lượt sửa bỏ ý chưa được giải quyết")
            self.last_trace[-1].update(repair=True, valid=not repair_issues, findings=repair_issues)
            if result is not None and not repair_issues:
                return result
        except (ValueError, RuntimeError, OSError) as error:
            self.last_trace.append(dict(protocol=self.protocol, repair=True, valid=False, findings=[str(error)]))
        # Keep only the original cited segments that passed the structural checks.
        retained = "\n\n".join(protected)
        covered = relation_answer.citation_ids(retained)
        gaps = list(dict.fromkeys([*gaps, *(r["aspect"].strip() for r in locked if r["candidate_source"] not in covered)]))
        self.last_trace.append(dict(protocol=self.protocol, stage="repair_fallback", preserved_segments=len(protected)))
        return self._relation_result(retained, evidence, gaps)

    def run(self, question, evidence, history=None):
        self.last_trace = []
        if self.evidence_selector is not None and evidence:
            evidence, selection_trace = self.evidence_selector.select(question, evidence)
            self.last_trace.append(dict(stage='evidence_selection', **selection_trace))
        messages = self.message_builder(question, evidence, history)
        if not evidence:
            return InternalAnswer(status="insufficient_evidence", text=INSUFFICIENT, protocol=self.protocol)
        if self.protocol == relation_answer.PROTOCOL:
            messages[0] = {"role": "system", "content": relation_answer.SYSTEM_PROMPT}
            return self._run_relation(messages, evidence)
        thinking = self.protocol == thinking_answer.PROTOCOL
        if thinking:
            messages[0] = {"role": "system", "content": thinking_answer.RUNTIME_PROMPT}
        raw, truncated = self._invoke(messages)
        try:
            if truncated:
                raise ValueError("A2_OUTPUT_TRUNCATED: câu trả lời chạm giới hạn token")
            result = parse_answer(thinking_answer.final_answer(raw) if thinking else raw, evidence,
                                  require_block_citations=not thinking)
        except ValueError as error:
            self.last_trace[-1].update(valid=False, findings=[str(error)])
            raise
        if thinking:
            result.protocol = self.protocol
            result.supported_text, _ = split_partial_answer(result.text)
            if result.limitations:
                result.missing_aspects = [result.limitations]
        self.last_trace[-1]["valid"] = True
        return result
