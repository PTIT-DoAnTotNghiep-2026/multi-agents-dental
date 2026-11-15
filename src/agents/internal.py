"""A2 direct, cited Vietnamese answer; synced prompt and parser for SFT and runtime inference."""
import re
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from src.protocols.evidence import Citation, Evidence, StrictModel, citation_of
from src.protocols.internal_answer import A2_V5_SYSTEM_PROMPT, _GAP_PHRASES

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


def parse_answer(raw, evidence):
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
    for block in re.split(r"\n\s*\n|\n(?=\s*[-*•]\s)", body):
        if block.strip() and not _CITATION.search(block):
            if not block.strip().startswith("#") and not block.rstrip().endswith(":"):
                raise ValueError("Có đoạn trả lời chưa gắn nguồn")
    return InternalAnswer(status="partial" if limitations else "answered", text=text,
                          limitations=limitations, citations=[citation_of(catalog[k]) for k in used])


class InternalAnswerAgent:
    def __init__(self, llm):
        self.llm = llm
        self.last_trace = []

    def run(self, question, evidence, history=None):
        self.last_trace = []
        messages = make_messages(question, evidence, history)
        if not evidence:
            return InternalAnswer(status="insufficient_evidence", text=INSUFFICIENT)
        response = self.llm.invoke([SystemMessage(content=messages[0]["content"]),
                                    HumanMessage(content=messages[1]["content"])])
        metadata = getattr(response, "response_metadata", {})
        self.last_trace.append(dict(protocol=PROTOCOL, raw=response.content,
                                    model_identity=getattr(self.llm, "identity", None), **metadata))
        if metadata.get("limit_reached"):
            raise ValueError("A2_OUTPUT_TRUNCATED: câu trả lời chạm giới hạn token")
        result = parse_answer(response.content, evidence)
        self.last_trace[-1]["valid"] = True
        return result
