"""Làm sạch văn bản PDF, gỡ bảng giả một cột giữ đúng thứ tự đọc, lọc mục thừa và gộp chunk BYT ~200–360 tokens."""
import math
import re

from src.data.public_chunks import count_tokens
from src.data.public_schema import (
    Block,
    DocumentBuilder,
    Locator,
    Processing,
    PublicDocument,
    Section,
    TableCell,
    TableData,
    make_document,
    table_text,
)

_EXCLUDED_HEADING_RE = re.compile(
    r"^(?:5\s*\.\s*(?:chuẩn bị|[1-8]\b)|tài liệu tham khảo\b)",
    re.IGNORECASE,
)
_CLERICAL_LINE_RE = re.compile(
    r"^[-+•]?\s*(?:Hoàn thiện ghi chép bệnh án,\s*lưu hồ sơ|Bàn giao người bệnh cho bộ phận tiếp theo[^.]*)\.?$",
    re.IGNORECASE,
)
_WRAP_END_PUNCT = (".", ":", "!", "?", "…", ")", "]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")

_DIACRITIC_CHARS = (
    "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
)
_TONE_VOWEL_LOWER = "àáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
_CONSONANT_BREAK_RE = re.compile(
    rf"\b([^\W\d_]*[{_DIACRITIC_CHARS}][^\W\d_]*)[ \t]+(ch|ng|nh|[tcnmp]|CH|NG|NH|[TCNMP])\b"
)
_VOWEL_GLIDE_LOWER_RE = re.compile(rf"\b([^\W\d_]*[{_TONE_VOWEL_LOWER}])[ \t]+([ioa])\b")
_VOWEL_Y_LOWER_RE = re.compile(r"\b([^\W\d_]*[ấầẩẫậảáàủ])[ \t]+(y)\b")
_CAPS_BROKEN_I_RE = re.compile(r"\b(SỎ|LỢ|HOẠ|KHỐ|DƯỚ|NGƯỜ|LOẠ|NỘ|MỚ)[ \t]+I\b")
_BROKEN_U_STEM_RE = re.compile(
    r"\b([Đđ]ầ|[Cc]ầ|[Pp]hẫ|[Nn]hiề|[Bb]iể|[Cc]hiề|[Đđ]ề|ĐIỀ|[Nn]ế|[Yy]ế|[Dd]ấ|[Hh]iệ|[Tt]riệ|[Tt]hiế|[Mm]ầ|[Cc]hẩ|[Tt]ầ|[Kk]ề|[Kk]iề|[Đđ]iề|[Rr]ầ|[Nn]ầ|[Bb]ầ)[ \t]+([uU])\b"
)
_ONSET_BREAK_RE = re.compile(
    rf"\b(ngh|Ngh|ch|Ch|nh|Nh|ng|Ng|tr|Tr|th|Th|ph|Ph|kh|Kh|gh|Gh|gi|Gi|qu|Qu|đ|Đ)[ \t]+([{_TONE_VOWEL_LOWER}][^\W\d_]*)\b"
)
_BROKEN_MAU_RE = re.compile(
    r"\b(chảy|mạch|tụ|mất|thiếu|truyền|cầm|rỉ|ỉa|nôn|đông|loãng|đọng|bầm|nhóm)[ \t]+má[ \t]+u\b",
    re.IGNORECASE,
)

_ROMAN_HEADING_RE = re.compile(r"^[IVX]+\s*\.\s+[A-ZĐÀ-Ỹ].*")
_UPPER_NUM_HEADING_RE = re.compile(r"^\d+\s*\.\s+[A-ZĐÀ-Ỹ][A-ZĐÀ-Ỹ0-9\s,./-]{2,}$")
_DECIMAL_HEADING_RE = re.compile(r"^\d+(?:\.\d+)+\.?\s+[A-ZĐÀ-Ỹ].*")
_SUB_NUM_HEADING_RE = re.compile(r"^\d+\s*\.\s*[A-ZĐÀ-Ỹ].*")
_ALPHA_HEADING_RE = re.compile(r"^([a-z])\s*\.\s*([A-ZĐÀ-Ỹ].*)")
_ROMAN_CHAPTER_INLINE_RE = re.compile(
    r"(?:^|[ \t]+)(I{1,3}|IV|V|VI)\s*\.\s*(ĐỊNH NGHĨA|NGUYÊN NHÂN|CHẨN ĐOÁN|ĐIỀU TRỊ|TIÊN LƯỢNG(?:\s+VÀ\s+BIẾN\s+CHỨNG)?|PHÒNG BỆNH)\b"
)
_NORMAL_EMBEDDED_SUB_RE = re.compile(
    r"^(\d+)\s*\.\s*(Chẩn đoán(?:\s+(?:xác định|phân biệt|giai đoạn))?|Nguyên nhân\s+(?:bên\s+trong|bên\s+ngoài)|Tiên lượng|Biến chứng)$"
)
_STUB_TABLE_LEADIN_RE = re.compile(r"^[-+*•]?\s*(?:Giai đoạn|Các mức độ)\s*:\s*-?$", re.IGNORECASE)


def _norm_space(text: str) -> str:
    return " ".join(text.split())


def repair_vietnamese_pdf_text(text: str) -> str:
    """Nối các từ tiếng Việt bị tách chữ bởi PDF (vd: 'mộ t', 'cá c', 'vớ i', 'CHẨ N ĐOÁ N') và khoảng trắng trước dấu câu."""
    if not text:
        return text

    def _merge_consonant(match: re.Match) -> str:
        p1, p2 = match.group(1), match.group(2)
        if p2.islower() and (p1.islower() or (len(p1) >= 2 and p1[0].isupper() and p1[1:].islower())):
            return p1 + p2
        if p1.isupper() and len(p1) >= 2 and p2.isupper():
            return p1 + p2
        return match.group(0)

    def _merge_u(match: re.Match) -> str:
        p1, p2 = match.group(1), match.group(2)
        if p1.isupper() and p2.isupper():
            return p1 + p2
        if not p1.isupper() and p2.islower():
            return p1 + p2
        return match.group(0)

    repaired = text
    repaired = _CONSONANT_BREAK_RE.sub(_merge_consonant, repaired)
    repaired = _VOWEL_GLIDE_LOWER_RE.sub(lambda m: m.group(1) + m.group(2), repaired)
    repaired = _VOWEL_Y_LOWER_RE.sub(lambda m: m.group(1) + m.group(2), repaired)
    repaired = _CAPS_BROKEN_I_RE.sub(lambda m: m.group(1) + "I", repaired)
    repaired = _BROKEN_U_STEM_RE.sub(_merge_u, repaired)
    repaired = _ONSET_BREAK_RE.sub(lambda m: m.group(1) + m.group(2), repaired)
    repaired = _BROKEN_MAU_RE.sub(r"\1 máu", repaired)
    repaired = re.sub(r"\b([Cc]hẩn)\s+đóan\b", r"\1 đoán", repaired)
    repaired = re.sub(r"(?<=[^\W\d_])[ \t]+([,;])(?=[ \t]|$)", r"\1", repaired)
    repaired = re.sub(r"(?<=[^\W\d_])[ \t]+\.(?=[ \t]|$)", ".", repaired)
    return repaired


def is_excluded_byt_section(heading_path: list[str]) -> bool:
    """Loại bỏ phần chuẩn bị hành chính (5.*) và tài liệu tham khảo khỏi kho kiến thức BYT."""
    return any(_EXCLUDED_HEADING_RE.match(_norm_space(item)) for item in heading_path[1:])


def _is_real_table(block: Block) -> bool:
    if block.table is None or "|" not in block.text:
        return False
    non_empty_cols = {cell.column for cell in block.table.cells if cell.text.strip()}
    return len(non_empty_cols) >= 2


_STAGE_NUMERAL_RE = re.compile(r"^(?:0|I|II|III|IV|V|IA|IB|IIA|IIB|IIIA|IIIB|IVA|IVB|IVC)$", re.IGNORECASE)


def _repair_table(table: TableData) -> TableData:
    repaired_cells = [
        TableCell(
            row=c.row,
            column=c.column,
            text=repair_vietnamese_pdf_text(c.text),
            rowspan=c.rowspan,
            colspan=c.colspan,
            is_header=c.is_header,
        )
        for c in table.cells
    ]
    grid: dict[tuple[int, int], str] = {}
    for c in repaired_cells:
        txt = _norm_space(c.text)
        if txt and (c.row, c.column) not in grid:
            grid[(c.row, c.column)] = txt

    # 1. Mở rộng ô có rowspan > 1 xuống các hàng kế tiếp nếu đang rỗng.
    for c in repaired_cells:
        txt = _norm_space(c.text)
        if txt and c.rowspan > 1:
            for dr in range(1, c.rowspan):
                grid.setdefault((c.row + dr, c.column), txt)

    # 2. Phục hồi nhãn cột 0 bị gộp ô trong bảng phân giai đoạn (vd: III / IV với rỗng ở hàng dưới).
    rows = sorted({c.row for c in repaired_cells})
    cols_in_table = sorted({c.column for c in repaired_cells})
    col0_hdr = grid.get((rows[0], 0), "").lower() if rows else ""
    is_stage_col0 = "giai đoạn" in col0_hdr
    last_col0 = ""
    for r in rows:
        c0_val = grid.get((r, 0), "")
        has_other_vals = any(grid.get((r, col), "") for col in cols_in_table if col > 0)
        if c0_val:
            if r > (rows[0] if rows else 0) or not is_stage_col0:
                last_col0 = c0_val
        elif has_other_vals and r > (rows[0] if rows else 0) and last_col0:
            if is_stage_col0 or _STAGE_NUMERAL_RE.match(last_col0):
                grid[(r, 0)] = last_col0

    cells = [
        TableCell(
            row=c.row,
            column=c.column,
            text=grid.get((c.row, c.column), c.text) if not _norm_space(c.text) else c.text,
            rowspan=c.rowspan,
            colspan=c.colspan,
            is_header=c.is_header,
        )
        for c in repaired_cells
    ]
    return TableData(
        label=repair_vietnamese_pdf_text(table.label) if table.label else None,
        caption=repair_vietnamese_pdf_text(table.caption) if table.caption else None,
        footnotes=[repair_vietnamese_pdf_text(f) for f in table.footnotes],
        cells=cells,
        original_markup=table.original_markup,
        header_inferred=table.header_inferred,
    )


def _heading_level(line: str) -> int:
    clean = _norm_space(line)
    if _ROMAN_HEADING_RE.match(clean) or _UPPER_NUM_HEADING_RE.match(clean) or clean.upper() == "TÀI LIỆU THAM KHẢO":
        return 1
    if _DECIMAL_HEADING_RE.match(clean) or _SUB_NUM_HEADING_RE.match(clean):
        return 2
    if _ALPHA_HEADING_RE.match(clean):
        return 3
    return 2


def _parse_embedded_heading(line: str) -> tuple[int, str] | None:
    clean = _norm_space(line)
    if not clean or len(clean) > 150 or clean.startswith(("-", "+", "•", "*")):
        return None
    if clean.upper() == "TÀI LIỆU THAM KHẢO":
        return 1, clean
    if _ROMAN_HEADING_RE.match(clean) and len(clean) < 120:
        return 1, clean
    if _UPPER_NUM_HEADING_RE.match(clean) and len(clean) < 120:
        return 1, clean
    if _DECIMAL_HEADING_RE.match(clean) and len(clean) < 140 and not clean.endswith("."):
        return 2, clean
    # Chấp nhận dạng '6.3. Bước 3: Xác định đường rạch.' có dấu chấm ở cuối.
    if re.match(r"^\d+\.\d+\.\s+Bước\s+\d+", clean):
        return 2, clean
    if _SUB_NUM_HEADING_RE.match(clean) and len(clean) < 90 and not re.search(r"\(\d{4}\)", clean) and not clean.endswith("."):
        return 2, clean
    alpha = _ALPHA_HEADING_RE.match(clean)
    if alpha and len(clean) < 110 and not clean.endswith("."):
        return 3, f"{alpha.group(1)}. {alpha.group(2)}"
    return None


def _push_stack(stack: list[tuple[int, str]], level: int, title: str) -> list[tuple[int, str]]:
    clean = _norm_space(title)
    if not clean:
        return stack
    new_stack = [item for item in stack if item[0] < level]
    new_stack.append((level, clean))
    return new_stack


def _fake_table_text(table: TableData) -> str:
    """Trích văn bản sạch từ bảng giả 1 cột (bỏ cột rỗng để tránh ký tự '|' thừa)."""
    rows: dict[int, list[tuple[int, str]]] = {}
    for cell in table.cells:
        txt = cell.text.strip()
        if txt:
            rows.setdefault(cell.row, []).append((cell.column, txt))
    lines: list[str] = []
    for row_idx in sorted(rows):
        row_parts = [txt for _, txt in sorted(rows[row_idx], key=lambda item: item[0])]
        lines.extend(" ".join(row_parts).splitlines())
    return "\n".join(lines)


def _split_inline_roman_chapters(line: str) -> list[str]:
    """Tách các tiêu mục La Mã lớn bị nuốt ở giữa/cuối dòng (vd: '...ung thư. III.CHẨN ĐOÁN')."""
    pieces: list[str] = []
    pos = 0
    for m in _ROMAN_CHAPTER_INLINE_RE.finditer(line):
        before = line[pos : m.start()].strip()
        if before:
            pieces.append(before)
        pieces.append(f"{m.group(1)}. {_norm_space(m.group(2))}")
        pos = m.end()
    tail = line[pos:].strip()
    if tail:
        pieces.append(tail)
    return pieces or [line]


def _unwrap_prose_lines(raw_text: str) -> list[str]:
    """Tách block hoặc bảng giả một cột thành các dòng logic, nối lại các dòng văn xuôi bị ngắt giữa câu."""
    out: list[str] = []
    for raw_line in raw_text.splitlines():
        normed = _norm_space(repair_vietnamese_pdf_text(raw_line))
        if not normed:
            continue
        for line in _split_inline_roman_chapters(normed):
            if not line or _CLERICAL_LINE_RE.match(line):
                continue
            is_heading = _parse_embedded_heading(line) is not None
            is_bullet = line.startswith(("-", "+", "•", "*"))
            if (
                out
                and not is_heading
                and not is_bullet
                and _parse_embedded_heading(out[-1]) is None
                and not out[-1].endswith(_WRAP_END_PUNCT)
            ):
                out[-1] = f"{out[-1]} {line}"
            else:
                out.append(line)
    return out


def _dedupe_locators(locators: list[Locator]) -> list[Locator]:
    seen = set()
    unique = []
    for loc in locators:
        key = (loc.url, loc.source_id, loc.path, loc.pdf_page, loc.printed_page, tuple(loc.bbox or ()))
        if key in seen:
            continue
        seen.add(key)
        unique.append(loc.model_copy(deep=True))
    return unique


def _format_section_text(sub_path: list[str], lines: list[str]) -> str:
    if not lines:
        return ""
    if not sub_path:
        return "\n".join(lines)
    leaf = _norm_space(sub_path[-1])
    first = lines[0]
    parent_prefix = " > ".join(_norm_space(h) for h in sub_path[:-1])
    if (
        len(lines) == 1
        and not first.startswith(("-", "+", "•", "*"))
        and first[0].islower()
        and not leaf.endswith(_WRAP_END_PUNCT)
    ):
        joined = f"{leaf} {first}"
        return f"{parent_prefix} > {joined}" if parent_prefix else joined

    heading = " > ".join(_norm_space(h) for h in sub_path)
    heading_line = heading if heading.endswith(":") else f"{heading}:"
    if len(lines) == 1 and not first.startswith(("-", "+", "•", "*")) and len(first) <= 220:
        return f"{heading_line} {first}"
    return heading_line + "\n" + "\n".join(lines)


def _compact_label(sub_paths: list[list[str]]) -> str:
    labels = []
    for sub in sub_paths:
        if not sub:
            continue
        first = _norm_space(sub[0])
        if first and first not in labels:
            labels.append(first)
    if not labels:
        return ""
    if len(labels) == 1:
        return labels[0][:120]
    joined = f"{labels[0]} – {labels[-1]}"
    return joined[:120] if len(joined) > 120 else joined


def _group_tokens(doc_title: str, top_title: str, group_items: list[dict], tokenizer) -> int:
    label = _compact_label([it["sub_path"] for it in group_items])
    prefix = f"{doc_title}\n{top_title}" + (f" > {label}" if label else "")
    body = "\n\n".join(it["text"] for it in group_items)
    return count_tokens(tokenizer, f"passage: {prefix}\n{body}")


def _split_oversized_item(
    doc_title: str,
    top_title: str,
    item: dict,
    tokenizer,
    *,
    target_tokens: int,
    max_tokens: int,
) -> list[dict]:
    hard_cap = max_tokens - 16
    if _group_tokens(doc_title, top_title, [item], tokenizer) <= hard_cap:
        return [item]

    lines = [line.strip() for line in item["text"].splitlines() if line.strip()]
    units: list[str] = []
    header_hint = ""
    if lines and lines[0].endswith(":") and len(lines) > 1:
        header_hint = lines[0]
        body_lines = lines[1:]
    else:
        body_lines = lines

    for line in body_lines:
        if count_tokens(tokenizer, line) > 160:
            units.extend(part.strip() for part in _SENTENCE_SPLIT_RE.split(line) if part.strip())
        else:
            units.append(line)

    if len(units) <= 1:
        return [item]

    label = _compact_label([item["sub_path"]])
    prefix = f"passage: {doc_title}\n{top_title}" + (f" > {label}" if label else "") + "\n"
    overhead = count_tokens(tokenizer, prefix + (header_hint + "\n" if header_hint else ""))
    total_units_tokens = sum(max(1, count_tokens(tokenizer, u) - 2) for u in units)
    n_parts = max(2, math.ceil(total_units_tokens / max(120, target_tokens - overhead)))
    soft_cap = min(hard_cap, max(200, overhead + math.ceil(total_units_tokens / n_parts) + 28))

    pieces: list[dict] = []
    buf: list[str] = []
    for unit in units:
        if not buf:
            buf.append(unit)
            continue
        candidate_lines = ([header_hint] if header_hint else []) + [*buf, unit]
        cand_tokens = count_tokens(tokenizer, prefix + "\n".join(candidate_lines))
        limit = soft_cap if len(pieces) + 1 < n_parts else hard_cap
        if cand_tokens <= limit:
            buf.append(unit)
        else:
            text_out = "\n".join(([header_hint] if header_hint else []) + buf)
            pieces.append({**item, "text": text_out})
            buf = [unit]
    if buf:
        text_out = "\n".join(([header_hint] if header_hint else []) + buf)
        pieces.append({**item, "text": text_out})
    return pieces


def _flush_text_group(builder: DocumentBuilder, top_sec: Section, group_items: list[dict]) -> None:
    if not group_items:
        return
    label = _compact_label([item["sub_path"] for item in group_items])
    locs = _dedupe_locators([loc for item in group_items for loc in item["locators"]])
    body = "\n\n".join(item["text"] for item in group_items).strip()
    if not body:
        return
    target_sec = builder.section(label, locs[0], parent=top_sec) if label else top_sec
    builder.block(target_sec, "paragraph", body, locs)


def _pack_contiguous_text_run(
    builder: DocumentBuilder,
    top_sec: Section,
    doc_title: str,
    text_run: list[dict],
    tokenizer,
    *,
    target_tokens: int,
    max_tokens: int,
) -> None:
    if not text_run:
        return
    expanded: list[dict] = []
    for item in text_run:
        expanded.extend(
            _split_oversized_item(
                doc_title,
                top_sec.title,
                item,
                tokenizer,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
            )
        )

    hard_cap = max_tokens - 16
    groups: list[list[dict]] = []
    current: list[dict] = []
    for item in expanded:
        if not current:
            current.append(item)
            continue
        curr_top = _norm_space(current[-1]["sub_path"][0]) if current[-1]["sub_path"] else ""
        next_top = _norm_space(item["sub_path"][0]) if item["sub_path"] else ""
        # Khi chuyển sang khía cạnh lớn mới (vd: Chẩn đoán -> Điều trị) và nhóm hiện tại đã đủ dày (>= 180 tok), ngắt chunk mới cho rạch ròi.
        if curr_top and next_top and curr_top != next_top:
            if _group_tokens(doc_title, top_sec.title, current, tokenizer) >= 180:
                groups.append(current)
                current = [item]
                continue
        cand_items = [*current, item]
        if _group_tokens(doc_title, top_sec.title, cand_items, tokenizer) <= hard_cap:
            current = cand_items
        else:
            groups.append(current)
            current = [item]
    if current:
        groups.append(current)

    if len(groups) >= 2:
        last_tok = _group_tokens(doc_title, top_sec.title, groups[-1], tokenizer)
        while last_tok < 150 and len(groups[-2]) >= 2:
            moved = groups[-2][-1]
            cand_last = [moved, *groups[-1]]
            cand_last_tok = _group_tokens(doc_title, top_sec.title, cand_last, tokenizer)
            cand_prev_tok = _group_tokens(doc_title, top_sec.title, groups[-2][:-1], tokenizer)
            if cand_last_tok <= hard_cap and cand_prev_tok >= 140:
                groups[-2].pop()
                groups[-1] = cand_last
                last_tok = cand_last_tok
            else:
                break

    for group in groups:
        _flush_text_group(builder, top_sec, group)


def _is_table_leadin_stub(item: dict) -> bool:
    if item["kind"] != "text":
        return False
    txt = _norm_space(item["text"])
    if _STUB_TABLE_LEADIN_RE.match(txt):
        return True
    if ":\n" in item["text"] or ": " in txt:
        tail = txt.rsplit(": ", 1)[-1].strip() if ": " in txt else txt.splitlines()[-1].strip()
        if _STUB_TABLE_LEADIN_RE.match(tail):
            return len(txt) <= 130
    return False


def _group_procedure_items(
    builder: DocumentBuilder,
    top_sec: Section,
    doc_title: str,
    items: list[dict],
    tokenizer,
    *,
    target_tokens: int,
    max_tokens: int,
) -> None:
    """Giữ đúng thứ tự đọc gốc của văn bản và bảng thật; gộp đoạn văn liên tiếp và giữ bảng gọn nguyên khối."""
    text_run: list[dict] = []
    for item in items:
        if item["kind"] == "text":
            text_run.append(item)
            continue

        tbl_text = item["table"].text_value
        tbl_tok = count_tokens(tokenizer, tbl_text)
        compact_table = tbl_tok <= 220

        if compact_table and text_run and text_run[-1]["sub_path"] == item["sub_path"] and _is_table_leadin_stub(text_run[-1]):
            text_run.pop()

        # Bảng tiên lượng/nhỏ (<= 70 tok) gộp trực tiếp vào đoạn cùng tiêu mục đủ dày (>= 40 tok) để tránh chunk quá vụn.
        if (
            compact_table
            and tbl_tok <= 70
            and text_run
            and text_run[-1]["sub_path"] == item["sub_path"]
            and count_tokens(tokenizer, text_run[-1]["text"]) >= 40
        ):
            merged_last = dict(text_run[-1])
            merged_last["text"] = f"{text_run[-1]['text']}\n{tbl_text}"
            merged_last["locators"] = _dedupe_locators([*text_run[-1]["locators"], *item["locators"]])
            if _group_tokens(doc_title, top_sec.title, [*text_run[:-1], merged_last], tokenizer) <= max_tokens - 16:
                text_run[-1] = merged_last
                continue

        _pack_contiguous_text_run(
            builder,
            top_sec,
            doc_title,
            text_run,
            tokenizer,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
        )
        text_run = []
        label = _compact_label([item["sub_path"]]) or "Bảng chuyên môn"
        tbl_sec = builder.section(label, item["locators"][0], parent=top_sec)
        if compact_table:
            sub_prefix = " > ".join(_norm_space(h) for h in item["sub_path"][1:]) if len(item["sub_path"]) >= 2 else ""
            block_txt = f"{sub_prefix}:\n{tbl_text}" if sub_prefix else tbl_text
            builder.block(
                tbl_sec,
                "paragraph",
                block_txt,
                _dedupe_locators(item["locators"]),
                quality_flags=list(item["quality_flags"]),
            )
        else:
            builder.block(
                tbl_sec,
                "table",
                tbl_text,
                _dedupe_locators(item["locators"]),
                table=item["table"].data,
                quality_flags=list(item["quality_flags"]),
            )

    _pack_contiguous_text_run(
        builder,
        top_sec,
        doc_title,
        text_run,
        tokenizer,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
    )


class _RepairedTableHolder:
    __slots__ = ("data", "text_value")

    def __init__(self, table: TableData):
        self.data = _repair_table(table)
        self.text_value = table_text(self.data)


def _repair_heading_spacing(text: str) -> str:
    clean = _norm_space(repair_vietnamese_pdf_text(text))
    clean = re.sub(r"^(I{1,3}|IV|V|VI)\s*\.\s*([A-ZĐÀ-Ỹ])", r"\1. \2", clean)
    clean = re.sub(r"^(\d+)\s*\.\s*([A-ZĐÀ-Ỹ])", r"\1. \2", clean)
    return clean


def _parse_normal_block_heading(line: str) -> tuple[int, str] | None:
    clean = _norm_space(line)
    m_roman = _ROMAN_CHAPTER_INLINE_RE.match(clean)
    if m_roman and m_roman.end() == len(clean):
        return 1, f"{m_roman.group(1)}. {_norm_space(m_roman.group(2))}"
    m_sub = _NORMAL_EMBEDDED_SUB_RE.match(clean)
    if m_sub:
        return 2, f"{m_sub.group(1)}. {m_sub.group(2)}"
    return None


def _semantic_repair_raw_sub(raw_sub: list[str], poisoned_raw_top: str | None, active_top: str | None) -> tuple[list[str], str | None]:
    fixed = [_repair_heading_spacing(h) for h in raw_sub]
    if not fixed:
        return fixed, None
    orig_first = fixed[0]
    if poisoned_raw_top and orig_first == poisoned_raw_top and active_top:
        fixed[0] = active_top
    elif poisoned_raw_top and orig_first != poisoned_raw_top:
        poisoned_raw_top = None

    if len(fixed) >= 2:
        h0_up = fixed[0].upper()
        h1_lo = fixed[1].lower()
        if "ĐỊNH NGHĨA" in h0_up and "nguyên nhân" in h1_lo:
            fixed[0] = "II. NGUYÊN NHÂN"
        elif "NGUYÊN NHÂN" in h0_up and ("chẩn đoán" in h1_lo or "lâm sàng" in h1_lo):
            fixed[0] = "III. CHẨN ĐOÁN"
        elif "ĐIỀU TRỊ" in h0_up and ("tiên lượng" in h1_lo or "biến chứng" in h1_lo):
            fixed[0] = "V. TIÊN LƯỢNG VÀ BIẾN CHỨNG"
    return fixed, poisoned_raw_top


def _extract_ordered_items(
    raw_sections: list[Section],
) -> tuple[list[tuple[str, Locator, list[dict]]], dict[str, int]]:
    """Duyệt tài liệu đúng thứ tự đọc: gỡ bảng giả 1 cột, khôi phục tiêu mục ẩn và lọc mục thừa."""
    grouped: list[tuple[str, Locator, list[dict]]] = []
    group_map: dict[str, int] = {}
    stats = {"dropped_sections": 0, "kept_sections": 0, "unwrapped_fake_tables": 0, "kept_real_tables": 0}

    current_top = ""
    last_raw_sub: list[str] = []
    stack: list[tuple[int, str]] = []
    unwrapped_shifted = False
    poisoned_raw_top: str | None = None

    def append_segment(top_title: str, top_loc: Locator, sub_path: list[str], lines: list[str], locs: list[Locator]) -> None:
        if not lines:
            return
        if is_excluded_byt_section([top_title, *sub_path]):
            stats["dropped_sections"] += 1
            return
        if top_title not in group_map:
            group_map[top_title] = len(grouped)
            grouped.append((top_title, top_loc, []))
        proc_items = grouped[group_map[top_title]][2]
        formatted = _format_section_text(sub_path, lines)
        if not formatted:
            return
        # Gộp hai segment liền kề cùng sub_path để danh sách gạch đầu dòng liền mạch sau khi gỡ bảng giả.
        if proc_items and proc_items[-1]["kind"] == "text" and proc_items[-1]["sub_path"] == sub_path:
            prev_text = proc_items[-1]["text"]
            body_lines = _format_section_text([], lines)
            proc_items[-1]["text"] = f"{prev_text}\n{body_lines}"
            proc_items[-1]["locators"] = _dedupe_locators([*proc_items[-1]["locators"], *locs])
        else:
            proc_items.append({
                "kind": "text",
                "sub_path": list(sub_path),
                "text": formatted,
                "locators": _dedupe_locators(locs),
            })

    for section in raw_sections:
        if not section.blocks:
            continue
        repaired_hp = [_repair_heading_spacing(h) for h in section.heading_path]
        top_title = repaired_hp[0] if repaired_hp else _repair_heading_spacing(section.title)
        orig_raw_sub = repaired_hp[1:]

        if top_title != current_top:
            current_top = top_title
            last_raw_sub = []
            stack = []
            unwrapped_shifted = False
            poisoned_raw_top = None

        active_top = next((t for lvl, t in stack if lvl == 1), None)
        raw_sub, poisoned_raw_top = _semantic_repair_raw_sub(orig_raw_sub, poisoned_raw_top, active_top)

        if raw_sub != last_raw_sub:
            if unwrapped_shifted and last_raw_sub and len(raw_sub) > len(last_raw_sub) and raw_sub[: len(last_raw_sub)] == last_raw_sub:
                # Section con bị kẹp dưới tiền tố cũ trong PDF gốc: chỉ đẩy phần đuôi mới lên stack đã sửa.
                for item in raw_sub[len(last_raw_sub) :]:
                    stack = _push_stack(stack, _heading_level(item), item)
            elif unwrapped_shifted and raw_sub and _heading_level(raw_sub[0]) >= 2 and stack:
                for item in raw_sub:
                    stack = _push_stack(stack, _heading_level(item), item)
            else:
                stack = []
                for item in raw_sub:
                    stack = _push_stack(stack, _heading_level(item), item)
                unwrapped_shifted = False
            last_raw_sub = raw_sub

        top_loc = section.locator.model_copy(deep=True)
        for block in section.blocks:
            locs = _dedupe_locators(list(block.locators)) or [top_loc]
            if _is_real_table(block):
                sub_path = [item[1] for item in stack]
                if is_excluded_byt_section([top_title, *sub_path]):
                    stats["dropped_sections"] += 1
                    continue
                stats["kept_real_tables"] += 1
                if top_title not in group_map:
                    group_map[top_title] = len(grouped)
                    grouped.append((top_title, top_loc, []))
                grouped[group_map[top_title]][2].append({
                    "kind": "table",
                    "sub_path": sub_path,
                    "table": _RepairedTableHolder(block.table),
                    "locators": locs,
                    "quality_flags": list(block.quality_flags),
                })
                continue

            if block.table is not None:
                stats["unwrapped_fake_tables"] += 1
                lines = _unwrap_prose_lines(_fake_table_text(block.table) or block.text)
                buf: list[str] = []
                for line in lines:
                    embedded = _parse_embedded_heading(line)
                    if embedded is not None:
                        if buf:
                            append_segment(top_title, top_loc, [item[1] for item in stack], buf, locs)
                            buf = []
                        lvl, title = embedded
                        stack = _push_stack(stack, lvl, title)
                        unwrapped_shifted = True
                        if lvl == 1 and orig_raw_sub and orig_raw_sub[0] != title:
                            poisoned_raw_top = orig_raw_sub[0]
                    else:
                        buf.append(line)
                if buf:
                    append_segment(top_title, top_loc, [item[1] for item in stack], buf, locs)
                continue

            lines = _unwrap_prose_lines(block.text)
            if lines:
                buf = []
                for line in lines:
                    embedded = _parse_normal_block_heading(line)
                    if embedded is not None:
                        if buf:
                            append_segment(top_title, top_loc, [item[1] for item in stack], buf, locs)
                            buf = []
                        lvl, title = embedded
                        stack = _push_stack(stack, lvl, title)
                        unwrapped_shifted = True
                        if lvl == 1 and orig_raw_sub and orig_raw_sub[0] != title:
                            poisoned_raw_top = orig_raw_sub[0]
                    else:
                        buf.append(line)
                if buf:
                    append_segment(top_title, top_loc, [item[1] for item in stack], buf, locs)

        if not is_excluded_byt_section([top_title, *(item[1] for item in stack)]):
            stats["kept_sections"] += 1

    return grouped, stats


def compact_byt_document(
    document: PublicDocument,
    tokenizer,
    *,
    target_tokens: int = 330,
    max_tokens: int = 380,
) -> tuple[PublicDocument, dict]:
    """Lọc mục không cần thiết, gỡ bảng giả, giữ nguyên thứ tự đọc và gộp chunk BYT ~200–380 tokens."""
    grouped, stats = _extract_ordered_items(document.sections)

    builder = DocumentBuilder(document.document_id)
    for top_title, top_loc, items in grouped:
        if not items:
            continue
        top_sec = builder.section(top_title, top_loc)
        _group_procedure_items(
            builder,
            top_sec,
            document.title,
            items,
            tokenizer,
            target_tokens=target_tokens,
            max_tokens=max_tokens,
        )

    compacted_sections = builder.finish_sections()
    meta = dict(document.source_metadata)
    meta["compacted"] = {
        **stats,
        "excluded_rules": ["5. CHUẨN BỊ (5.1-5.8)", "TÀI LIỆU THAM KHẢO"],
        "target_tokens": target_tokens,
        "max_tokens": max_tokens,
    }
    compacted_doc = make_document(
        schema_version=document.schema_version,
        document_id=document.document_id,
        title=document.title,
        source=document.source,
        source_type=document.source_type,
        language=document.language,
        source_url=document.source_url,
        content_type=document.content_type,
        content_scope=document.content_scope,
        publication_date=document.publication_date,
        updated_date=document.updated_date,
        source_metadata=meta,
        raw=document.raw.model_copy(deep=True),
        processing=Processing(
            parser=document.processing.parser,
            parser_version=document.processing.parser_version,
            method=document.processing.method,
            quality_flags=[*document.processing.quality_flags, "byt_compacted_option_b_v2"],
        ),
        sections=compacted_sections,
    )
    stats_out = {
        **stats,
        "procedures_or_diseases": len(grouped),
        "compacted_sections": len(compacted_sections),
    }
    return compacted_doc, stats_out
