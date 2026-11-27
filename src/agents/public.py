"""A3 supplementation: BYT first, bounded live PubMed fallback; never veto A2."""
import re
import time
from langchain_core.messages import HumanMessage, SystemMessage
from src.protocols.public_answer import (
    detect_supplementation_status,
    extract_public_citations,
    make_a3_messages,
)


class OpenSupplementAgent:
    def __init__(self, retriever, llm, *, coverage_check=None, local_first=False):
        self.retriever, self.llm = retriever, llm
        self.local_first = local_first
        # Optional semantic coverage callback(question, documents) -> bool.
        # Without one, do not confuse retrieval hits with sufficient evidence.
        self.coverage_check = coverage_check

    def _answer(self, question, draft, docs, missing_aspects=()):
        messages = make_a3_messages(question, draft, docs)
        if missing_aspects:
            messages[1]["content"] += ("\nƯu tiên các ý còn thiếu trong A2 (dữ liệu đối chiếu):\n- "
                                       + "\n- ".join(missing_aspects))
        response = self.llm.invoke([
            SystemMessage(content=messages[0]["content"]),
            HumanMessage(content=messages[1]["content"]),
        ])
        text = response.content.strip()
        used = extract_public_citations(text)
        if (getattr(response, "response_metadata", {}).get("limit_reached")
                or re.search(r"\[I\d+\]|</?think>", text)
                or set(used) - {f"P{i}" for i in range(1, len(docs)+1)}
                or detect_supplementation_status(text) == "invalid"):
            raise ValueError("A3 output invalid or truncated")
        return text

    def run(self, question, draft="", *, retrieval_query=None, missing_aspects=()):
        started = time.perf_counter()
        result = dict(role="add_information", can_veto_a2=False, text="", evidence=[], trace={})
        query = retrieval_query or question
        if missing_aspects:
            query = " | ".join(missing_aspects)[:360] + "\n" + query
            result["trace"]["missing_aspects"] = list(missing_aspects)
        try:
            local = self.retriever.search_local(query, top_k=3)
            local_text = self._answer(question, draft, local, missing_aspects) if local and self.local_first else None
            if local_text:
                result['trace']['byt_answer'] = local_text
            gap = bool(local_text and any(p in local_text.lower() for p in ('chưa đủ', 'chưa có', 'không có căn cứ', 'không đề cập', 'còn thiếu', 'không nêu')))
            # Unknown coverage falls back conservatively; at most one live search.
            covered = bool(local) and self.coverage_check is not None and self.coverage_check(question, local) is True
            if self.local_first:
                accepted = ('added',) if missing_aspects else ('added', 'no_new_information')
                covered = bool(local_text) and detect_supplementation_status(local_text) in accepted and not gap
            docs = local
            result["trace"].update(local_hits=len(local), coverage="sufficient" if covered else "unknown_or_insufficient", pubmed_triggered=not covered)
            if not covered:
                try:
                    live = self.retriever.search_pubmed(query, top_k=2, ranking_query=query)
                    # Preserve BYT evidence while giving live articles room in top 3.
                    docs = (local[:1] + live[:2]) if live else local
                    result["trace"]["pubmed"] = getattr(self.retriever, "last_trace", None)
                except (OSError, ValueError, RuntimeError) as exc:
                    result["trace"]["pubmed_error"] = str(exc)
            result["evidence"] = [dict(context_id=f"P{i}", **d.model_dump()) for i, d in enumerate(docs, 1)]
            if not docs:
                result.update(status="insufficient_evidence", text="Chưa có căn cứ công khai phù hợp để bổ sung.")
                return result
            text = local_text if local_text and docs == local else self._answer(question, draft, docs, missing_aspects)
            result.update(status=detect_supplementation_status(text), text=text)
        except (OSError, ValueError, RuntimeError) as exc:
            result.update(status="error", error=str(exc))
        result['trace']['milliseconds'] = (time.perf_counter()-started)*1000
        return result
