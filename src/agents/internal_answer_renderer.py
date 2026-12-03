"""Render A2 with audited internal source IDs; no public-source approval required."""
import re

from src.agents.contracts import Evidence, citation_of
from src.agents.internal_answer import INSUFFICIENT, InternalAnswer, _CITATION, split_partial_answer
from src.agents.synthesis import AnswerClaim, FinalAnswer, source_of


class InternalAnswerRenderer:
    def run(self, knowledge):
        try:
            if knowledge.get("status") == "needs_review":
                raise ValueError(knowledge.get("error", "A2 output invalid"))
            answer = InternalAnswer.model_validate(knowledge["a2_answer"])
            if answer.status == "insufficient_evidence":
                return FinalAnswer(status="insufficient_evidence", message=answer.text or INSUFFICIENT,
                                   strategy="internal_rag_answer_v1", evidence_basis="internal").model_dump()
            if answer.status not in ("answered", "partial"):
                raise ValueError("Trạng thái A2 không hợp lệ")
            if knowledge.get("review", {}).get("citation_integrity_ok") is not True:
                raise ValueError("Nguồn nội bộ chưa qua kiểm tra tính toàn vẹn")
            catalog = {e.evidence_id: e for e in map(Evidence.model_validate, knowledge["internal_evidence"])}
            if not answer.citations or any(c.warehouse != "internal" or c.evidence_id not in catalog
                    or c != citation_of(catalog[c.evidence_id]) for c in answer.citations):
                raise ValueError("Trích dẫn A2 không khớp nguồn nội bộ")
            aliases = {c.evidence_id: str(i) for i, c in enumerate(answer.citations, 1)}
            def replace(match):
                return "[" + ", ".join(aliases[key.strip()] for key in match.group(1).split(",")) + "]"
            body = _CITATION.sub(replace, answer.text)
            sources = [source_of(catalog[c.evidence_id], aliases[c.evidence_id]) for c in answer.citations]
            supported_text, _ = split_partial_answer(answer.text) if answer.status == "partial" else (answer.text, "")
            claims = []
            for block in re.split(r"\n\s*\n|\n(?=\s*[-*•]\s)", supported_text):
                ids = list(dict.fromkeys(aliases[k.strip()] for m in _CITATION.finditer(block) for k in m.group(1).split(",")))
                if ids:
                    claims.append(AnswerClaim(claim_id=f"a2_{len(claims)+1}", text=_CITATION.sub("", block).strip(), reference_ids=ids))
            lines = [body, "", "Nguồn nội bộ:"]
            for source in sources:
                location = " (trang PDF " + ", ".join(map(str, source.pages)) + ")" if source.pages else ""
                lines.append(f"[{source.reference_id}] {source.title}{location}" + (f" — {source.url}" if source.url else ""))
            return FinalAnswer(status=answer.status, message="\n".join(lines), claims=claims, sources=sources,
                               strategy="internal_rag_answer_v1", evidence_basis="internal").model_dump()
        except (ValueError, KeyError, TypeError) as exc:
            return FinalAnswer(status="needs_review", message="Câu trả lời chưa có trích dẫn hợp lệ từ kho nội bộ; cần kiểm tra lại.",
                               strategy="internal_rag_answer_v1", audit_issues=[str(exc)]).model_dump()
