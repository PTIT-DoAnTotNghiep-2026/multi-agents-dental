"""Extract YHUE (13 chapters, direct Unicode PDF) and HVQY (17 lessons, TCVN3 span-decoded PDF)
into clean, hierarchical Markdown (`# / ## / ### / ####`) matching the 4 Vision-OCR books under
`data/processed/internal_books_clean_md/{YHUE,HVQY}/`.

Preserves:
  - Exact heading tree (`#` chapter -> `##` `1.`/`I.` -> `###` `1.1.` -> `####` `1.1.1.`)
  - Clean joined paragraphs, bullet lists, and verified Markdown tables
  - `<!-- PDF_PAGE: N -->` markers

Removes:
  - Mục tiêu học tập blocks, Câu hỏi tự lượng giá, Tài liệu tham khảo, running headers/footers,
    page numbers, standalone `[Hình ...]` captions, and obsolete HVQY Bài 6 (As2O3 2003).
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pdfplumber

REPO = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main")
sys.path.insert(0, str(REPO))

from src.data.internal_v3_builder import (
    STANDALONE_FIG_RE,
    _hvqy_decoded_lines,
    _hvqy_word_decode,
    normalize_vi_text,
)
from src.data.internal_v3_tables import _words_into_y_lines, extract_pdf_table_rows

RAW_INTERNAL = REPO / "data/raw/internal"
OUT_ROOT = REPO / "data/processed/internal_books_clean_md"
MANIFEST_PATH = OUT_ROOT / "chapters_manifest.json"

_H2_RE = re.compile(
    r"^(?:(?:[IVX]+|\d{1,2})\.\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ])"
)
_H3_RE = re.compile(
    r"^\d{1,2}\.\d{1,2}\.?\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"
)
_H4_RE = re.compile(
    r"^\d{1,2}\.\d{1,2}\.\d{1,2}\.?\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"
)
_BULLET_RE = re.compile(r"^(?:[-–•+❖*]|\([a-z0-9]+\)|[a-z]\))\s+", re.I)
_SENT_END_RE = re.compile(r"[.!?:;…»”\"']\s*$")


def _classify_heading(line: str, book: str) -> tuple[int, str] | None:
    """Return (level 2..4, text) if `line` is a genuine section heading, else None."""
    s = line.strip()
    if not s or len(s) > 135:
        return None
    # Reject numbered sentences that are clearly body text or learning objectives
    if re.match(r"^\d+\.\s+(?:Trình\s+bày|Nêu|Mô\s+tả|Phân\s+tích|Thực\s+hiện|Giải\s+thích|Kể\s+tên|Chẩn\s+đoán\s+được|Áp\s+dụng\s+được)", s, re.I):
        return None
    if _H4_RE.match(s) and len(s) <= 115:
        return 4, s
    if _H3_RE.match(s) and len(s) <= 115:
        return 3, s
    if _H2_RE.match(s):
        # For `1. ...` distinguish true H2 headings (ALL CAPS or short title without long body sentence)
        # from numbered list items inside a paragraph.
        m = re.match(r"^(?:[IVX]+|\d{1,2})\.\s+(.+)$", s)
        if not m:
            return None
        body = m.group(1).strip()
        letters = [c for c in body if c.isalpha()]
        upper_ratio = (sum(1 for c in letters if c.isupper()) / len(letters)) if letters else 0.0
        if upper_ratio >= 0.65 and len(s) <= 125:
            return 2, s
        # Roman numerals I./II./III. are almost always H2 even in title case if concise
        if re.match(r"^[IVX]+\.\s+", s) and len(s) <= 105 and not s.endswith(","):
            return 2, s
    return None


def _table_to_markdown(caption: str | None, headers: list[str], rows: list[list[str]]) -> str:
    cols = max(len(headers), max((len(r) for r in rows), default=0))
    if cols == 0:
        return ""
    norm_h = [(headers[i] if i < len(headers) else "").replace("|", "/").replace("\n", " ").strip() for i in range(cols)]
    lines = []
    if caption:
        lines.append(f"**{caption.strip()}**\n")
    lines.append("| " + " | ".join(norm_h) + " |")
    lines.append("| " + " | ".join("---" for _ in range(cols)) + " |")
    for r in rows:
        norm_r = [(r[i] if i < len(r) else "").replace("|", "/").replace("\n", " ").strip() for i in range(cols)]
        if any(norm_r):
            lines.append("| " + " | ".join(norm_r) + " |")
    return "\n".join(lines)


def _flush_paragraph_buf(buf: list[str], out: list[str]) -> None:
    if not buf:
        return
    paras: list[str] = []
    cur = ""
    for ln in buf:
        s = ln.strip()
        if not s:
            continue
        if _BULLET_RE.match(s):
            if cur:
                paras.append(cur)
            cur = s
        elif not cur:
            cur = s
        else:
            # Join wrapped PDF line smoothly unless previous ended clearly and next starts a new short label
            if _SENT_END_RE.search(cur) and (
                re.match(r"^[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ][a-zà-ỹ\s]{1,35}:", s)
                or len(cur) > 380
            ):
                paras.append(cur)
                cur = s
            else:
                if cur.endswith("-") and not cur.endswith(" -"):
                    cur = cur + s
                else:
                    cur = cur + " " + s
    if cur:
        paras.append(cur)
    out.extend(paras)
    buf.clear()


def extract_yhue() -> list[dict]:
    pdf_path = RAW_INTERNAL / "Giao_Trinh_Rang_Ham_Mat_YHue.pdf"
    chapter_titles: dict[int, str] = {
        1: "Răng và bộ răng",
        2: "Sự mọc răng và dự phòng lệch lạc răng",
        3: "Bệnh sâu răng",
        4: "Bệnh lý tủy răng và vùng quanh chóp",
        5: "Bệnh nha chu",
        6: "Viêm nhiễm miệng - hàm mặt",
        7: "Chấn thương hàm mặt",
        8: "Dị tật bẩm sinh hàm mặt",
        9: "Các khối u lành tính hay gặp ở vùng miệng - hàm mặt",
        10: "Ung thư niêm mạc miệng",
        11: "Chăm sóc răng miệng ban đầu",
        12: "Dự phòng bệnh răng miệng",
        13: "Liên quan giữa sức khỏe răng miệng và sức khỏe toàn thân",
    }
    chapter_starts = {4: 1, 10: 2, 17: 3, 27: 4, 34: 5, 45: 6, 57: 7, 70: 8, 78: 9, 83: 10, 89: 11, 95: 12, 101: 13}
    chapter_pages: dict[int, list[int]] = defaultdict(list)
    cur_ch = 0
    for pno in range(4, 108):
        if pno in chapter_starts:
            cur_ch = chapter_starts[pno]
        if cur_ch:
            chapter_pages[cur_ch].append(pno)

    out_dir = OUT_ROOT / "YHUE"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.md"):
        old.unlink()

    records = []
    with pdfplumber.open(pdf_path) as doc:
        for ch_num in sorted(chapter_pages):
            ch_id = f"YHUE_CH{ch_num:02d}"
            ch_title = chapter_titles[ch_num]
            pages = chapter_pages[ch_num]
            out_blocks: list[str] = [f"# Chương {ch_num}: {ch_title}"]
            buf: list[str] = []
            in_objectives = False
            skip_rest = False
            pending_caption: str | None = None
            used_pages: list[int] = []

            for pno in pages:
                if skip_rest:
                    break
                page = doc.pages[pno - 1]
                words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
                raw_tables = page.find_tables() if pno in {13, 18, 34, 95} else []
                real_tables = []
                for t in raw_tables:
                    bx0, by0, bx1, by1 = t.bbox
                    if by1 - by0 <= 45 or bx1 - bx0 <= 120:
                        continue
                    grid = extract_pdf_table_rows(page, t, words_list=words)
                    flat = " ".join(" ".join(r) for r in grid).lower()
                    if "trường đại học y dược huế" in flat or len(grid) < 2:
                        continue
                    real_tables.append((t.bbox, grid))

                table_bboxes = [tb for tb, _ in real_tables]
                non_table_words = [
                    w for w in words
                    if not any(
                        bx0 - 2 <= (w["x0"] + w["x1"]) / 2.0 <= bx1 + 2
                        and by0 - 2 <= (w["top"] + w["bottom"]) / 2.0 <= by1 + 2
                        for bx0, by0, bx1, by1 in table_bboxes
                    )
                ]
                events: list[tuple[float, str, object]] = []
                for yc, txt in _words_into_y_lines(non_table_words):
                    txt = re.sub(r"\s+([,.;:?!%)])", r"\1", txt)
                    txt = re.sub(r"\(\s+", "(", txt)
                    txt = normalize_vi_text(txt)
                    if not txt or re.fullmatch(r"\d{1,3}", txt):
                        continue
                    if re.match(r"^(TRƯỜNG ĐẠI HỌC Y DƯỢC HUẾ|BỘ MÔN RĂNG HÀM MẶT|Giáo trình Răng Hàm Mặt|Chương\s+\d+|Chương\s+I+)$", txt, re.I):
                        continue
                    if txt.lower() == ch_title.lower():
                        continue
                    events.append((yc, "line", txt))
                for (bx0, by0, bx1, by1), grid in real_tables:
                    events.append((by0, "table", grid))
                events.sort(key=lambda e: e[0])

                page_blocks: list[str] = []
                idx = 0
                while idx < len(events):
                    _, kind, payload = events[idx]
                    if kind == "line":
                        line = str(payload)
                        if re.match(r"^(CÂU HỎI TỰ LƯỢNG GIÁ|TÀI LIỆU THAM KHẢO)\b", line, re.I):
                            _flush_paragraph_buf(buf, page_blocks)
                            skip_rest = True
                            break
                        if re.match(r"^Mục\s+tiêu(\s+học\s+tập)?\s*:?$", line, re.I):
                            _flush_paragraph_buf(buf, page_blocks)
                            in_objectives = True
                            idx += 1
                            continue
                        if STANDALONE_FIG_RE.match(line):
                            idx += 1
                            continue
                        if re.match(r"^Bảng\s+\d+(?:\.\d+)?\s*:", line, re.I):
                            pending_caption = line
                            idx += 1
                            continue

                        h_info = _classify_heading(line, "YHUE")
                        if h_info is not None:
                            in_objectives = False
                            _flush_paragraph_buf(buf, page_blocks)
                            lvl, htxt = h_info
                            # Consume wrapped second line of uppercase heading if present
                            if (
                                lvl == 2
                                and idx + 1 < len(events)
                                and events[idx + 1][1] == "line"
                            ):
                                nxt = str(events[idx + 1][2]).strip()
                                nletters = [c for c in nxt if c.isalpha()]
                                if (
                                    nxt
                                    and len(nxt) <= 65
                                    and nletters
                                    and sum(1 for c in nletters if c.isupper()) / len(nletters) >= 0.75
                                    and not _classify_heading(nxt, "YHUE")
                                    and not re.match(r"^(CÂU HỎI|TÀI LIỆU)", nxt, re.I)
                                ):
                                    htxt = f"{htxt} {nxt}"
                                    idx += 1
                            page_blocks.append(f"{'#' * lvl} {htxt}")
                            idx += 1
                            continue

                        if in_objectives:
                            idx += 1
                            continue

                        buf.append(line)
                        idx += 1
                    else:
                        in_objectives = False
                        _flush_paragraph_buf(buf, page_blocks)
                        grid = payload  # type: ignore[assignment]
                        if pno == 18 and len(grid) >= 4 and grid[0][0].lower() == "lứa":
                            headers = ["Lứa tuổi", "Tỉ lệ chung (1)", "Hà Nội (1)", "Huế (2)", "TP HCM (1)", "Cao Bằng (1)", "Đà Lạt - Lâm Đồng (3)"]
                            rows = [r for r in grid[3:] if any(r)]
                        else:
                            headers = grid[0]
                            rows = grid[1:] if len(grid) > 1 else []
                        md_tbl = _table_to_markdown(pending_caption, headers, rows)
                        pending_caption = None
                        if md_tbl:
                            page_blocks.append(md_tbl)
                        idx += 1

                _flush_paragraph_buf(buf, page_blocks)
                if page_blocks:
                    used_pages.append(pno)
                    out_blocks.append(f"<!-- PDF_PAGE: {pno} -->\n" + "\n\n".join(page_blocks))

            full_md = re.sub(r"\n{3,}", "\n\n", "\n\n".join(out_blocks)).strip() + "\n"
            out_file = out_dir / f"{ch_id}.md"
            out_file.write_text(full_md, encoding="utf-8")
            records.append(
                {
                    "chapter_id": ch_id,
                    "title": f"Chương {ch_num}: {ch_title}",
                    "pages": used_pages,
                    "page_count": len(used_pages),
                    "chars": len(full_md),
                    "tail_cut": skip_rest,
                    "objectives_removed": 1,
                    "file": str(out_file),
                }
            )
    return records


def extract_hvqy() -> list[dict]:
    pdf_path = RAW_INTERNAL / "Benh_Hoc_Rang_Mieng_HVQY.pdf"
    lessons: list[tuple[int, str, int, int]] = [
        (1, "Khám răng - hàm - mặt", 11, 15),
        (2, "Đại cương răng - hàm - mặt và mối liên quan toàn thân", 16, 28),
        (3, "Mô phôi răng - miệng đại cương", 29, 47),
        (4, "Ứng dụng mô phôi răng - miệng trong lâm sàng", 48, 62),
        (5, "Bệnh sâu răng", 63, 83),
        (7, "Bệnh vùng cuống răng", 95, 104),
        (8, "Bệnh viêm quanh răng", 105, 111),
        (9, "Chấn thương răng", 112, 116),
        (10, "Bệnh về thần kinh vùng răng - hàm - mặt", 117, 127),
        (11, "Bệnh lý tổ chức cứng của răng không phải do sâu răng", 128, 132),
        (12, "Bệnh niêm mạc miệng", 133, 142),
        (13, "Chỉ định và chống chỉ định nhổ răng", 143, 144),
        (14, "Các phương pháp gây tê dùng trong phẫu thuật răng - miệng", 145, 151),
        (15, "Phương pháp nhổ răng", 152, 159),
        (16, "Đại cương về chỉnh hình răng - miệng", 160, 167),
        (17, "Hàm khung", 168, 175),
        (18, "Vật liệu nha khoa", 176, 185),
    ]

    out_dir = OUT_ROOT / "HVQY"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.md"):
        old.unlink()

    records = []
    with pdfplumber.open(pdf_path) as doc:
        for num, title, p_start, p_end in lessons:
            ch_id = f"HVQY_B{num:02d}"
            out_blocks: list[str] = [f"# Bài {num}: {title}"]
            buf: list[str] = []
            stop_lesson = False
            used_pages: list[int] = []

            for pno in range(p_start, p_end + 1):
                if stop_lesson:
                    break
                page = doc.pages[pno - 1]
                table_entries: list[tuple[tuple, list[list[str]]]] = []
                if pno in {27, 28, 56, 173, 174}:
                    words = page.extract_words(extra_attrs=["fontname"], keep_blank_chars=False, use_text_flow=False)
                    for t in page.find_tables():
                        grid = extract_pdf_table_rows(page, t, words_list=words, decode_fn=_hvqy_word_decode)
                        if len(grid) >= 2:
                            table_entries.append((t.bbox, grid))

                lines = _hvqy_decoded_lines(page)
                events: list[tuple[float, str, object]] = []
                p11_started = pno != 11
                for x0, y0, x1, y1, txt in lines:
                    if not p11_started:
                        if "khám răng - hàm - mặt" in txt.lower():
                            p11_started = True
                            continue
                        else:
                            continue
                    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                    if any(bx0 - 3 <= cx <= bx1 + 3 and by0 - 3 <= cy <= by1 + 3 for (bx0, by0, bx1, by1), _ in table_entries):
                        continue
                    if re.fullmatch(r"\d{1,3}", txt) or re.match(r"^giáo trình bệnh học răng\s*-\s*miệng$", txt, re.I):
                        continue
                    if pno == p_start and txt.lower() in {title.lower(), f"bài {num}: {title}".lower(), f"bài {num}".lower()}:
                        continue
                    if txt.startswith("-i") and len(txt) > 3:
                        txt = "- " + txt[2:].lstrip()
                    events.append((y0, "line", txt))
                for (bx0, by0, bx1, by1), grid in table_entries:
                    events.append((by0, "table", grid))
                events.sort(key=lambda e: e[0])

                page_blocks: list[str] = []
                idx = 0
                while idx < len(events):
                    _, kind, payload = events[idx]
                    if kind == "line":
                        line = str(payload)
                        if re.match(r"^(TÀI LIỆU THAM KHẢO|CÂU HỎI TỰ LƯỢNG GIÁ|CÂU HỎI ÔN TẬP)\b", line, re.I):
                            _flush_paragraph_buf(buf, page_blocks)
                            stop_lesson = True
                            break
                        if STANDALONE_FIG_RE.match(line):
                            idx += 1
                            continue
                        h_info = _classify_heading(line, "HVQY")
                        if h_info is not None:
                            _flush_paragraph_buf(buf, page_blocks)
                            lvl, htxt = h_info
                            page_blocks.append(f"{'#' * lvl} {htxt}")
                            idx += 1
                            continue
                        buf.append(line)
                        idx += 1
                    else:
                        _flush_paragraph_buf(buf, page_blocks)
                        grid = payload  # type: ignore[assignment]
                        if pno in {27, 28}:
                            headers = ["Tên răng", "Tuổi mọc răng sữa (tháng)", "Tuổi mọc răng vĩnh viễn (năm)"]
                            rows = grid
                            cap = "Bảng tuổi mọc răng sữa và răng vĩnh viễn"
                        elif pno == 56:
                            headers = ["Tình trạng", "Tiêu xương", "Độ sâu thăm dò", "Biểu mô kết nối", "Chảy máu"]
                            rows = [
                                ["Lợi bình thường", "Không có", "0,5 – 2mm", "Chưa qua biểu mô kết nối", "Không chảy máu"],
                                ["Lợi viêm (chưa có VQR)", "Không có", "1 – 2mm", "Chưa qua biểu mô kết nối; Có mô liên kết viêm", "Chảy máu nhẹ"],
                                ["Viêm quanh răng (Sớm)", "1,5mm", "2 – 3mm", "Qua biểu mô kết nối, mô liên kết viêm", "Chảy máu vừa"],
                                ["Viêm quanh răng (Vừa)", "Túi trong xương", "5 – 6mm", "Qua biểu mô kết nối vào mô liên kết, chạm vào đáy xương tiêu", "Chỉ chảy máu nhiều khi có viêm lợi loét hoại tử cấp"],
                            ]
                            cap = "Bảng phân loại độ sâu thăm dò trong viêm lợi và viêm quanh răng"
                        elif pno == 173:
                            headers = ["Lần hẹn", "Công việc lâm sàng", "Công việc labo"]
                            rows = [
                                ["Lần 1", "Khám bệnh nhân; Làm bệnh án: khám và cho làm các xét nghiệm cần thiết (XQ, huyết học...); Lấy mẫu 2 hàm để nghiên cứu; Điều trị tiền phục hình", "Đổ mẫu"],
                                ["Lần 2", "Nghiên cứu mẫu trên song song kế, phác hoạ sơ khởi khung hàm giả; Mài ổ tựa mặt nhai; Lấy mẫu 2 hàm để đúc khung; Phác hoạ khung hàm giả lần cuối", "Đổ mẫu làm việc, đắp vùng lẹm, lấy lại mẫu bằng agar, đổ mẫu làm việc bằng bột bao đúc, thiết kế khung, móc và đúc trên mẫu"],
                                ["Lần 3", "Thử khung sườn; Xác định khớp cắn trung tâm trên miệng", "Làm gối sáp trên yên khung; Lên răng trên càng nhai"],
                                ["Lần 4", "Thử răng", "Vào múp, ép nhựa, làm nguội, thử lại răng trên càng nhai"],
                                ["Lần 5", "Lắp hàm, chỉnh khớp, sửa chữa các chỗ gây đau, dặn dò bệnh nhân", "-"],
                            ]
                            cap = "Bảng các bước thực hiện hàm khung"
                        elif pno == 174:
                            idx += 1
                            continue
                        else:
                            headers = grid[0]
                            rows = grid[1:] if len(grid) > 1 else []
                            cap = None
                        md_tbl = _table_to_markdown(cap, headers, rows)
                        if md_tbl:
                            page_blocks.append(md_tbl)
                        idx += 1

                _flush_paragraph_buf(buf, page_blocks)
                if page_blocks:
                    used_pages.append(pno)
                    out_blocks.append(f"<!-- PDF_PAGE: {pno} -->\n" + "\n\n".join(page_blocks))

            full_md = re.sub(r"\n{3,}", "\n\n", "\n\n".join(out_blocks)).strip() + "\n"
            out_file = out_dir / f"{ch_id}.md"
            out_file.write_text(full_md, encoding="utf-8")
            records.append(
                {
                    "chapter_id": ch_id,
                    "title": f"Bài {num}: {title}",
                    "pages": used_pages,
                    "page_count": len(used_pages),
                    "chars": len(full_md),
                    "tail_cut": stop_lesson,
                    "objectives_removed": 0,
                    "file": str(out_file),
                }
            )
    return records


def main() -> None:
    yhue_recs = extract_yhue()
    hvqy_recs = extract_hvqy()
    print(f"YHUE: {len(yhue_recs)} chapters, {sum(r['chars'] for r in yhue_recs):,} chars")
    print(f"HVQY: {len(hvqy_recs)} lessons, {sum(r['chars'] for r in hvqy_recs):,} chars")

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.exists() else {}
    manifest["YHUE"] = yhue_recs
    manifest["HVQY"] = hvqy_recs
    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Updated {MANIFEST_PATH} -> total books={len(manifest)}, total chapters={sum(len(v) for v in manifest.values())}")


if __name__ == "__main__":
    main()
