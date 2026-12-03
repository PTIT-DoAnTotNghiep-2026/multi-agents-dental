"""Shared Gold-Standard text hygiene utilities for all 6 textbook Parent-Unit Builders.

Fixes three structural issues cleanly BEFORE/DURING Parent assembly:
  1. Removes standalone figure/diagram placeholder lines (`[Hình ...]`, `*[Hình 47]*`, `[*Hình 52*]`, `[Sơ đồ ...]`).
  2. Lifts page-bottom footnote blocks (`---` followed by `($^k$)` / `(*)` / `\\*` / `^(*)`) out of
     mid-sentence/mid-paragraph positions:
       - Drops pure bibliographic/citation footnotes (`Nxb Y học`, `Tài liệu đã dẫn`, `Tuyển tập công trình...`, `Hình Thái Học`).
       - Preserves substantive clinical/terminology footnotes and appends them cleanly at the end of the Parent.
  3. Joins mid-sentence line/paragraph breaks ONLY across actual `<!-- PDF_PAGE: N -->` page boundaries
     (never merges intentional paragraph breaks inside the same page!).
"""
from __future__ import annotations

import re

# Pure bibliographic citation patterns (no clinical value when interrupting prose)
BIBLIO_FOOTNOTE_RX = re.compile(
    r"(?i)(tài liệu đã dẫn|nxb y học|tuyển tập công trình|hình thái học,\s*tập|xem bài\s+mô răng|xem hoàng tử hùng)"
)

# Standalone figure/diagram tag lines (including italicized variants like *[Hình 47]* or [*Hình 52*])
STANDALONE_FIG_LINE_RX = re.compile(
    r"(?m)^\s*\*?(?:\[\*?(?:Hình|Sơ đồ|Ảnh|Biểu đồ)[^\n\]]*\*?\]\s*)+\*?\s*\n?"
)

# Page-bottom footnote block sitting right before a `<!-- PDF_PAGE: N -->` or end-of-block:
# Matches a horizontal rule `---` followed by 1+ footnote lines starting with ($^1$), (*), ^(*), \*, or * Thuật ngữ
FOOTNOTE_BLOCK_RX = re.compile(
    r"(?m)\n*^---\s*\n+"
    r"((?:(?:\(\$\^\d+\$\)|\(\\?\*\)|\^\(\*\)|\\\*|\*\s+Thuật ngữ|(?:\d+\)))\s*[^\n]+(?:\n(?!(?:<!-- PDF_PAGE:|#{1,5}\s|\s*$))[^\n]+)*\n*)+)"
)

# Lines that must NOT be merged onto the previous line across a page break
BLOCK_START_RX = re.compile(
    r"^(?:#{1,5}\s|[-+*•]\s|\d+(?:\.\d+)*[\.\)]\s|[a-zA-Z]\)\s|\.\s|\||Bảng\s+\d|Phân loại\s|Quy trình\s|So sánh\s|Hướng dẫn\s|Thông số\s|Ký hiệu\s|Tỷ lệ\s|Ghi chú:)"
)

# Terminal punctuation indicating the previous line ended a complete sentence/heading
TERMINAL_PUNCT_RX = re.compile(r"[\.\:\;\?\!\…\"”»\]\)\°\*]\s*$")
# Exception: lines ending with a closing parenthesis like `(abc)` or `(Hình 4-5)` CAN still continue mid-sentence
# if the next line starts with a lowercase letter or comma/semicolon!
NEXT_LOWER_RX = re.compile(r"^[a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ,;]")
NEXT_CONTINUATION_CAPS_RX = re.compile(r"^(?:[A-ZĐÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]{2,}|\d+)")


def strip_standalone_figures(text: str) -> str:
    return STANDALONE_FIG_LINE_RX.sub("", text)


def extract_and_clean_footnotes(text: str) -> tuple[str, list[str]]:
    """Remove inline `---` footnote blocks from body text; return (clean_text, clinical_notes)."""
    clinical_notes: list[str] = []

    def _repl(m: re.Match[str]) -> str:
        raw_block = m.group(1).strip()
        # Split individual footnote lines
        for line in raw_block.splitlines():
            s = line.strip()
            if not s:
                continue
            if BIBLIO_FOOTNOTE_RX.search(s):
                continue
            # Clean leading marker like ($^1$), (*), ^(*), \*
            cleaned = re.sub(r"^(?:\(\$\^\d+\$\)|\(\*\)|\^\(\*\)|\\\*|\*)\s*", "", s).strip()
            if cleaned:
                clinical_notes.append(cleaned)
        return "\n"

    cleaned_text = FOOTNOTE_BLOCK_RX.sub(_repl, text)
    return cleaned_text, clinical_notes


def join_across_page_breaks(lines: list[str]) -> tuple[list[str], set[int]]:
    """Process a block's raw lines (containing `<!-- PDF_PAGE: N -->` markers).

    Returns (cleaned_lines_without_page_comments, set_of_pages) while stitching
    sentences that were split right across a PDF page boundary.
    """
    out: list[str] = []
    pages: set[int] = set()
    cur_page: int | None = None
    saw_page_break = False

    for raw in lines:
        s = raw.strip()
        pm = re.match(r"^<!-- PDF_PAGE: (\d+) -->$", s)
        if pm:
            cur_page = int(pm.group(1))
            saw_page_break = True
            continue

        if not s:
            if not saw_page_break:
                out.append("")
            continue

        if cur_page is not None:
            pages.add(cur_page)

        if saw_page_break:
            saw_page_break = False
            # Find last non-empty line in `out`
            last_idx = len(out) - 1
            while last_idx >= 0 and not out[last_idx].strip():
                last_idx -= 1

            should_join = False
            if last_idx >= 0 and not BLOCK_START_RX.match(s):
                prev = out[last_idx].rstrip()
                # Join if previous line has no terminal punctuation (including comma/hyphen/word ending)
                prev_no_bold = prev.rstrip("*_")
                ends_cleanly = bool(re.search(r"[\.\:\;\?\!\…]$", prev_no_bold))
                if not ends_cleanly:
                    if NEXT_LOWER_RX.match(s):
                        should_join = True
                    elif prev_no_bold.isupper() and NEXT_CONTINUATION_CAPS_RX.match(s):
                        # ALL-CAPS paragraph split across pages (common in HVQY)
                        should_join = True
                    elif re.search(r"(?:như|của|với|và|hay|hoặc|từ|đến|tới|ở|tại|theo|trong|ngoài|trên|dưới|giữa|là|bị|do|vì|khi|nếu|để|cho|bằng|gồm|về|vào|ra|lên|xuống|so|cần|có|không|được|phải|sẽ|đã|đang|rất|hơn|nhất|các|những|một|hai|ba|này|đó|nên|mà|thì|bởi|qua|tạo|gây|làm|cắt|bảo|lực|thể|hình|chức|tổ|độ|đồng|tận|chỉ|vùng|nhóm|mặt|răng|lồi|cơ|xương|dây|ống|khe|lớp|người|bệnh|những|tất)\s*$", prev_no_bold, re.IGNORECASE) and not re.match(r"^[A-ZĐÀ-Ỹ][a-zà-ỹ]+\s*:", s):
                        # Preposition/conjunction/incomplete word at end of page (e.g., "so với\nLMTĐ", "30 đến\n300", "nút chêm\nC1")
                        should_join = True

            if should_join:
                # Trim trailing blank lines after last_idx and stitch with single space
                del out[last_idx + 1 :]
                # Handle bold wrapping split across pages (e.g. `**...TEXT**` + `MORE...`)
                out[last_idx] = out[last_idx].rstrip() + " " + s
            else:
                if out and out[-1] != "":
                    out.append("")
                out.append(raw)
        else:
            out.append(raw)

    return out, pages


def finalize_parent_body(raw_body: str, clinical_notes: list[str] | None = None) -> str:
    body = strip_standalone_figures(raw_body)
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    if clinical_notes:
        uniq_notes = list(dict.fromkeys(clinical_notes))
        note_block = "\n".join(f"Ghi chú: {n}" for n in uniq_notes)
        body = f"{body}\n\n{note_block}"
    return body
