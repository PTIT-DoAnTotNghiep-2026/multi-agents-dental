"""Dedicated, hand-crafted Parent-Unit Builder for TAP2 (Chữa răng Nội nha Tập 2 — NXB Y học).

Design tailored specifically to TAP2's 8 clinical endodontics & restorative lessons:
  - Strips empty wrapper H1 headers (`Bài 2`, `Bài 3`, ...) & cleans ALL 26 inline LaTeX formulas
    (`$3\\text{CaO}.\\text{SiO}_2$`, `$27^\\circ\\text{C}$`, `$\\alpha$`, `$\\beta$`, `$\\xleftarrow...$`, etc.)
    to clean readable Unicode, and unescapes `\\+` / `\\*` prefixes.
  - Tracks multi-section Roman scopes explicitly in TAP2_B01 (`sI`, `sII`, `sIII`, `sIV`, `sV`) so
    repeating section numbers `1.`, `2.`, `3.` never collide.
  - Converts ALL 2 Markdown tables (Guttapercha phase β vs α comparison; 16-step VITA shade guide)
    into natural Vietnamese bullet prose.
  - Sub-splits the 4 oversized single blocks (>1,050 E5 tokens) at verbatim natural transitions:
      * TAP2_B01 sIV:6.2 -> Xác định & tạo hình 2/3 trên (S1, S2) | Xác định, tạo hình 1/3 dưới & hoàn tất (F1–F3)
      * TAP2_B02 7       -> Đại cương & trở ngại lâm sàng bơm Guttapercha nóng chảy | Obtura, Thermafil & Successfil
      * TAP2_B06 2.3.1   -> Yêu cầu vật liệu trám ngược & Amalgam, IRM, Super EBA | Biodentine & MTA
      * TAP2_B08 2.2.2   -> Đổi màu nội sinh do fluor, chấn thương & tetracycline | Đổi màu nội sinh do bệnh toàn thân, tủy, sâu răng, vật liệu, tuổi già
  - Applies shared Gold-Standard text hygiene (mid-sentence page-break join + footnote cleaning).
  - Enforces strict contiguity, monotonic order, ZERO dropped blocks, ZERO pipe tables.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from src.rag.local_embeddings import LocalE5Embeddings
from parent_builder_utils import extract_and_clean_footnotes, finalize_parent_body, join_across_page_breaks

TAP2_DIR = REPO / "data/processed/internal_books_clean_md/TAP2"
OUT_DIR = REPO / "data/processed/internal_v4_staging/TAP2"

TABLE_PROSE_MAP: dict[str, list[tuple[str, str]]] = {
    "TAP2_B02": [
        (
            r"(?m)^\| Pha β không dùng nhiệt \| Pha α \|\n\| --- \| --- \|\n\| – Rắn không chảy được\.[^\n]+\|",
            (
                "So sánh đặc tính giữa Guttapercha pha β (không dùng nhiệt) và pha α:\n"
                "- Pha β (không dùng nhiệt): rắn và không chảy được; có thể lèn chặt được; sự lèn chặt thực hiện nhờ dùng lực lèn ngang giữa guttapercha và thành ống tủy; lực lèn quá mạnh có thể gây vỡ chân răng.\n"
                "- Pha α: mềm dẻo, dễ uốn và hơi dính; khi dùng lực sẽ chảy, cho phép trám bít được những ống tủy có hình thái bất thường; khi kết tinh thành pha β sẽ bị co lại; chảy ra khi làm nóng trên 65°C; ít co hơn khi pha α được làm nóng rồi để nguội và kết tinh ổn định hơn khi được làm nguội rất chậm."
            ),
        ),
    ],
    "TAP2_B08": [
        (
            r"(?m)^\| B1 \| A1 \| B2 \|[^\n]+\|\n\|[\s:| -]+\|\n\| 1 \| 2 \| 3 \|[^\n]+\|",
            (
                "Thứ tự 16 bậc độ sáng đến tối của bảng phân độ màu răng VITA:\n"
                "1: B1; 2: A1; 3: B2; 4: D2; 5: A2; 6: C1; 7: C2; 8: D4; 9: A3; 10: D3; 11: B3; 12: A3.5; 13: B4; 14: C3; 15: A4; 16: C4 (sáng nhất là B1 ở bậc 1, tối nhất là C4 ở bậc 16)."
            ),
        ),
    ],
}

SUBSPLIT_RULES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("TAP2_B01", "sIV:6.2"): (r"^– Xác định 1/3 phần dưới ống tuỷ:", "sIV:6.2a", "sIV:6.2b"),
    ("TAP2_B02", "s0:7"): (r"^- Hệ thống Obtura:", "s0:7a", "s0:7b"),
    ("TAP2_B06", "s0:2.3.1"): (r"^\*Biodentine:\*", "s0:2.3.1a", "s0:2.3.1b"),
    ("TAP2_B08", "s0:2.2.2"): (r"^- \*Tình trạng toàn thân:\*", "s0:2.2.2a", "s0:2.2.2b"),
}


def clean_tap2_text(text: str) -> str:
    repls = [
        (r"$\xleftarrow{\hspace{8cm}}\xrightarrow{\hspace{1.5cm}}$", "←→"),
        (r"$4\text{CaO}.\text{Al}_2\text{O}_3.\text{Fe}_2\text{O}_3$", "4CaO.Al2O3.Fe2O3"),
        (r"$3\text{CaO}.\text{Al}_2\text{O}_3$", "3CaO.Al2O3"),
        (r"$3\text{CaO}.\text{ SiO}_2$", "3CaO.SiO2"),
        (r"$3\text{CaO}.\text{SiO}_2$", "3CaO.SiO2"),
        (r"$2\text{CaO}.\text{ SiO}_2$", "2CaO.SiO2"),
        (r"$\text{CaSO}_4.2\text{H}_2\text{O}$", "CaSO4.2H2O"),
        (r"$\text{CaCl}_2.2\text{H}_2\text{O}$", "CaCl2.2H2O"),
        (r"$\text{CaCO}_3$", "CaCO3"),
        (r"$\text{ZrO}_2$", "ZrO2"),
        (r"$\text{Bi}_2\text{O}_3$", "Bi2O3"),
        (r"$\text{Fe}^{2+}$", "Fe2+"),
        (r"$27^\circ\text{C}$", "27°C"),
        (r"$90 - 180^0$", "90–180°"),
        (r"$120^0$", "120°"),
        (r"$\beta \rightarrow$", "β →"),
        (r"$\longrightarrow$", "→"),
        (r"$\rightarrow$", "→"),
        (r"$\approx$", "≈"),
        (r"$\alpha$", "α"),
        (r"$\beta$", "β"),
        (r"$\text{N}_1$", "N1"),
        (r"$\text{N}_2$", "N2"),
        (r"$N_1$", "N1"),
        (r"$_2$", "2"),
        (r"$_3$", "3"),
    ]
    for a, b in repls:
        text = text.replace(a, b)
    # Unescape markdown escaped bullets (\+ -> +, \* -> -)
    text = re.sub(r"(?m)^\\\+\s*", "+ ", text)
    text = re.sub(r"(?m)^\\\*\s*", "- ", text)
    text = re.sub(r"(?m)^\*\\\*\s*", "- *", text)
    return text


def detect_section_scope(lesson_id: str, clean_title: str) -> str | None:
    if lesson_id == "TAP2_B01":
        for rom, sc in [("I. ", "sI"), ("II. ", "sII"), ("III. ", "sIII"), ("IV. ", "sIV"), ("V. ", "sV")]:
            if clean_title.startswith(rom):
                return sc
    return None


def normalize_key(clean_title: str) -> str:
    t = re.sub(r"^[*_]+", "", clean_title).strip()
    m = re.match(r"^(\d+(?:\.\d+)*)\.?\*?\s+", t)
    if m:
        return m.group(1)
    m2 = re.match(r"^([a-z])\)\s+", t)
    if m2:
        return m2.group(1)
    return t[:28]


def parse_tap2_blocks(lesson_id: str, md_text: str) -> list[dict[str, Any]]:
    raw_blocks: list[dict[str, Any]] = []
    cur_page = None
    cur_sec = "s0"
    cur: dict[str, Any] | None = None
    seen_keys: dict[str, int] = {}

    for ln in md_text.splitlines():
        s = ln.strip()
        pm = re.match(r"^<!-- PDF_PAGE: (\d+) -->$", s)
        if pm:
            cur_page = int(pm.group(1))
            if cur is not None:
                cur["lines"].append(ln)
            continue
        hm = re.match(r"^(#{1,5})\s+(.+)$", s)
        if hm:
            lvl = len(hm.group(1))
            title = hm.group(2).strip()
            clean_title = re.sub(r"^[*_]+(.*?)[*_]+$", r"\1", title).strip()
            if lvl == 1 or re.match(r"^Bài \d+$", clean_title):
                cur = {"key": f"{cur_sec}:ROOT#{len(raw_blocks)}", "lvl": 1, "heading": clean_title, "lines": [], "pages": {cur_page} if cur_page else set()}
                raw_blocks.append(cur)
                continue
            new_sec = detect_section_scope(lesson_id, clean_title)
            if new_sec:
                cur_sec = new_sec
                cur = {"key": f"{cur_sec}:HEAD", "lvl": lvl, "heading": clean_title, "lines": [], "pages": {cur_page} if cur_page else set()}
                raw_blocks.append(cur)
                continue
            k = normalize_key(clean_title)
            full_k = f"{cur_sec}:{k}"
            cnt = seen_keys.get(full_k, 0) + 1
            seen_keys[full_k] = cnt
            if cnt > 1:
                full_k = f"{full_k}#{cnt}"
            cur = {"key": full_k, "lvl": lvl, "heading": clean_title, "lines": [], "pages": {cur_page} if cur_page else set()}
            raw_blocks.append(cur)
        else:
            if cur is not None:
                if s and cur_page:
                    cur["pages"].add(cur_page)
                cur["lines"].append(ln)

    blocks: list[dict[str, Any]] = []
    for blk in raw_blocks:
        rule = SUBSPLIT_RULES.get((lesson_id, blk["key"]))
        if rule:
            marker_rx, key_a, key_b = rule
            split_idx = None
            for idx, ln in enumerate(blk["lines"]):
                if re.match(marker_rx, ln.strip()):
                    split_idx = idx
                    break
            if split_idx is None:
                raise ValueError(f"{lesson_id} {blk['key']}: sub-split marker not found: {marker_rx}")
            init_p = min(blk["pages"]) if blk["pages"] else None
            raw_a, notes_a = extract_and_clean_footnotes("\n".join(blk["lines"][:split_idx]))
            raw_b, notes_b = extract_and_clean_footnotes("\n".join(blk["lines"][split_idx:]))
            lines_a, pages_a = join_across_page_breaks(raw_a.splitlines())
            lines_b, pages_b = join_across_page_breaks(raw_b.splitlines())
            if init_p and not pages_a:
                pages_a.add(init_p)
            if not pages_b and pages_a:
                pages_b.add(max(pages_a))
            elif init_p and not pages_b:
                pages_b.add(init_p)
            blocks.append({"key": key_a, "lvl": blk["lvl"], "heading": blk["heading"], "lines": lines_a, "pages": pages_a, "notes": notes_a})
            blocks.append({"key": key_b, "lvl": blk["lvl"], "heading": "", "lines": lines_b, "pages": pages_b, "notes": notes_b})
        else:
            cleaned_raw, notes = extract_and_clean_footnotes("\n".join(blk["lines"]))
            joined_lines, extra_pages = join_across_page_breaks(cleaned_raw.splitlines())
            blk["lines"] = joined_lines
            blk["pages"].update(extra_pages)
            blk["notes"] = notes
            blocks.append(blk)
    return blocks


# Hand-crafted Parent Plan for ALL 8 lessons of TAP2 (Chữa răng Nội nha Tập 2)
TAP2_PARENT_PLAN: dict[str, list[tuple[str, list[str]]]] = {
    "TAP2_B01": [
        ("Bài 1: Mở đầu điều trị tủy và các phương pháp điều trị bảo tồn tủy gồm chụp tủy và lấy tủy buồng", ["s0:MỞ ĐẦU", "sI:HEAD", "sI:1", "sI:2"]),
        ("Bài 1: Chỉ định và nguyên tắc cơ học, sinh học trong phương pháp lấy tủy toàn bộ", ["sII:HEAD", "sII:1", "sII:2_own", "sII:2.1", "sII:2.2"]),
        ("Bài 1: Nguyên tắc trám bít kín khít hệ thống ống tủy theo ba chiều không gian", ["sII:2.3"]),
        ("Bài 1: Đại cương xác định chiều dài làm việc và lựa chọn giới hạn phía cuống theo giải phẫu", ["sIII:HEAD", "sIII:1_own", "sIII:1.1"]),
        ("Bài 1: Cơ sở tế bào học, sinh lý, bệnh lý vùng chóp và loại phim Xquang xác định chiều dài làm việc ống tủy", ["sIII:1.2", "sIII:1.3", "sIII:2_own", "sIII:2.1"]),
        ("Bài 1: Cách tiến hành và kỹ thuật xác định chiều dài làm việc ống tủy bằng phim Xquang", ["sIII:2.2", "sIII:a", "sIII:b", "sIII:c"]),
        ("Bài 1: Nguyên lý hoạt động và các trường hợp không sử dụng được máy định vị chóp", ["sIII:3"]),
        ("Bài 1: Xác định chiều dài làm việc của ống tủy bằng xúc giác hay cảm giác tay và bằng côn giấy", ["sIII:4", "sIII:a#2", "sIII:b#2", "sIII:5"]),
        ("Bài 1: Tạo hình ống tủy bằng phương pháp cổ điển và phương pháp bước lùi (Step-back)", ["sIV:HEAD", "sIV:1", "sIV:2", "sIV:a", "sIV:b"]),
        ("Bài 1: Tạo hình ống tủy bằng phương pháp bước xuống (Crown-down) và phương pháp lai", ["sIV:3", "sIV:4"]),
        ("Bài 1: Kỹ thuật cân bằng lực và đặc tính kỹ thuật của hệ thống trâm xoay Protaper", ["sIV:5", "sIV:6_own", "sIV:6.1"]),
        ("Bài 1: Kỹ thuật xác định và tạo hình 2/3 trên ống tủy bằng trâm xoay Protaper S1 và S2", ["sIV:6.2a"]),
        ("Bài 1: Kỹ thuật tạo hình 1/3 dưới ống tủy, hoàn tất bằng trâm Protaper F1 đến F3 và ưu nhược điểm", ["sIV:6.2b", "sIV:6.3"]),
        ("Bài 1: Mục đích và chức năng của dung dịch bơm rửa ống tủy trong điều trị nội nha", ["sV:HEAD", "sV:1", "sV:2"]),
        ("Bài 1: Đặc điểm các dung dịch bơm rửa ống tủy gồm Natri hypochloride NaOCl, chất tạo chelat EDTA và Chlorhexidine", ["sV:3_own", "sV:3.1", "sV:a", "sV:b", "sV:3.2", "sV:3.3"]),
        ("Bài 1: Oxy già, chất làm trơn, bơm rửa bằng sóng siêu âm và kỹ thuật bơm rửa ống tủy", ["sV:3.4", "sV:3.5", "sV:3.6", "sV:3.7"]),
    ],
    "TAP2_B02": [
        ("Bài 2: Mở đầu, điều kiện trám bít ống tủy, tiêu chuẩn và phân loại vật liệu trám bít dạng paste và bán đặc", ["s0:MỞ ĐẦU", "s0:1", "s0:2_own", "s0:2.1", "s0:2.2_own", "s0:2.2.1", "s0:2.2.2"]),
        ("Bài 2: Vật liệu trám bít ống tủy loại đặc và các loại xi măng trám bít sealer", ["s0:2.2.3", "s0:2.2.4", "s0:a"]),
        ("Bài 2: Đặc tính vật lý, pha alpha, pha beta và ưu nhược điểm của vật liệu Guttapercha", ["s0:3"]),
        ("Bài 2: Các phương pháp trám bít ống tủy bằng Guttapercha với sealer, trám 1/3 chóp, Lentulo và mở đầu lèn ngang nguội", ["s0:4", "s0:5_own", "s0:5.1", "s0:5.2"]),
        ("Bài 2: Các bước sửa soạn, thử côn chính, chụp phim thử côn, thấm khô và đưa xi măng trong kỹ thuật lèn ngang nguội", ["s0:5.3", "s0:5.4", "s0:5.5", "s0:5.6", "s0:5.7", "s0:5.8"]),
        ("Bài 2: Đặt cây côn chính và kỹ thuật đặt các cây côn phụ trong phương pháp lèn ngang với Guttapercha nguội", ["s0:5.9", "s0:5.10"]),
        ("Bài 2: Dụng cụ, thử côn và các bước thực hiện trám bít ống tủy bằng phương pháp lèn dọc nóng Guttapercha", ["s0:6_own", "s0:6.1", "s0:6.2", "s0:6.3", "s0:6.4", "s0:6.5"]),
        ("Bài 2: Kỹ thuật Endotec II cải tiến từ lèn dọc nóng", ["s0:6.6_own", "s0:6.6.1"]),
        ("Bài 2: Kỹ thuật trám bít ống tủy bằng sóng liên tục (Continuous Wave)", ["s0:6.6.2"]),
        ("Bài 2: Đại cương, trở ngại lâm sàng và hạn chế của phương pháp bơm Guttapercha nóng chảy", ["s0:7a"]),
        ("Bài 2: Các hệ thống bơm Guttapercha nóng chảy gồm Obtura, Thermafil và Successfil", ["s0:7b"]),
        ("Bài 2: Phương pháp trám bít ống tủy nhiệt cơ học và phương pháp Chloropercha", ["s0:8", "s0:9"]),
    ],
    "TAP2_B03": [
        ("Bài 3: Mối liên quan giữa nội nha và nha chu cùng các con đường xâm nhập của vi khuẩn qua lỗ chóp và ống tủy phụ", ["s0:1", "s0:2_own", "s0:2.1_own", "s0:2.1.1", "s0:2.1.2"]),
        ("Bài 3: Xâm nhập vi khuẩn qua ống ngà, lỗ hở nhân tạo và ảnh hưởng của tổn thương nha chu lên tủy răng", ["s0:2.1.3", "s0:2.2", "s0:3"]),
        ("Bài 3: Ảnh hưởng của điều trị nha chu lên tủy răng và ảnh hưởng của tổn thương, điều trị nội nha lên mô nha chu", ["s0:4", "s0:5", "s0:6"]),
        ("Bài 3: Phân loại 5 nhóm tổn thương phối hợp nội nha và nha chu", ["s0:7"]),
        ("Bài 3: Chẩn đoán các tổn thương phối hợp nội nha và nha chu", ["s0:8"]),
        ("Bài 3: Phác đồ điều trị nội nha và điều trị nha chu các tổn thương phối hợp", ["s0:9"]),
    ],
    "TAP2_B04": [
        ("Bài 4: Mở đầu chăm sóc răng người cao tuổi và biến đổi sinh lý của tủy răng theo tuổi tác", ["s0:MỞ ĐẦU", "s0:1_own", "s0:1.1"]),
        ("Bài 4: Các biến đổi bệnh lý răng miệng ở người cao tuổi gồm sâu răng, mòn răng, tăng cement, đổi màu và biến đổi mô nâng đỡ", ["s0:1.2"]),
        ("Bài 4: Mối liên hệ giữa bệnh toàn thân, bệnh răng miệng và vấn đề tâm lý ở bệnh nhân cao tuổi", ["s0:2", "s0:3", "s0:4"]),
        ("Bài 4: Hỏi bệnh, thăm khám, thử nghiệm tủy và chẩn đoán phân biệt bệnh lý răng ở người cao tuổi", ["s0:5", "s0:a"]),
        ("Bài 4: Lập kế hoạch điều trị, tiên lượng, số lần hẹn và nguyên tắc điều trị tủy cho người cao tuổi", ["s0:6_own", "s0:6.1", "s0:6.2", "s0:6.3"]),
        ("Bài 4: Phương pháp điều trị nội nha cho người cao tuổi", ["s0:6.4"]),
        ("Bài 4: Ảnh hưởng của phục hình, điều trị tủy lại và phẫu thuật nội nha ở người cao tuổi", ["s0:6.5", "s0:6.6", "s0:6.7"]),
    ],
    "TAP2_B05": [
        ("Bài 5: Mở đầu, nguyên nhân chủ quan và khách quan gây thất bại điều trị tủy, bệnh cảnh lâm sàng và Xquang", ["s0:MỞ ĐẦU", "s0:1", "s0:2"]),
        ("Bài 5: Nguyên tắc, thiết bị và dụng cụ thực hiện điều trị tủy lại", ["s0:3_own", "s0:3.1", "s0:3.2", "s0:3.3"]),
        ("Bài 5: Kỹ thuật tháo bỏ chụp, cùi, chất trám thân răng và mở lại ống tủy trong điều trị tủy lại", ["s0:3.5_own", "s0:3.5.1", "s0:3.5.2"]),
        ("Bài 5: Kỹ thuật lấy bỏ chất trám paste dẻo và Guttapercha trong ống tủy khi điều trị tủy lại", ["s0:3.5.3"]),
        ("Bài 5: Kỹ thuật tháo bỏ chốt nhựa và lấy bỏ vật liệu cứng đặc ra khỏi ống tủy chân răng", ["s0:3.5.4", "s0:3.5.5"]),
        ("Bài 5: Làm sạch, tạo hình, theo dõi và phục hình răng sau điều trị tủy lại", ["s0:3.5.6"]),
    ],
    "TAP2_B06": [
        ("Bài 6: Chỉ định và kỹ thuật tạo xoang trám ngược ống tủy theo phương pháp truyền thống", ["s0:1", "s0:2_own", "s0:2.1_own", "s0:2.1.1"]),
        ("Bài 6: Chỉ định, ưu điểm và kỹ thuật tạo xoang trám ngược bằng dụng cụ siêu âm cùng quy trình bơm rửa, làm khô xoang trám", ["s0:2.1.2", "s0:a", "s0:b", "s0:2.2"]),
        ("Bài 6: Yêu cầu của vật liệu trám ngược ống tủy và đặc điểm Amalgam, IRM, Super EBA", ["s0:2.3_own", "s0:2.3.1a"]),
        ("Bài 6: Thành phần, ưu nhược điểm và lưu ý của Biodentine và MTA trong trám ngược ống tủy", ["s0:2.3.1b"]),
        ("Bài 6: Thao tác kỹ thuật trám ngược ống tủy và chụp phim Xquang kiểm tra", ["s0:2.3.2", "s0:2.4"]),
    ],
    "TAP2_B07": [
        ("Bài 7: Mở đầu, đặc điểm mô cứng răng sau điều trị tủy, yếu tố nguy cơ thất bại và mục đích tái tạo răng", ["s0:MỞ ĐẦU", "s0:1", "s0:2", "s0:3"]),
        ("Bài 7: Các yếu tố nguy cơ ảnh hưởng phục hồi và cùi đắp amalgam, composite, glass ionomer sau điều trị tủy", ["s0:4_own", "s0:4.1", "s0:4.2_own", "s0:4.2.1", "s0:4.2.2", "s0:4.2.3"]),
        ("Bài 7: Tái tạo cùi thân và chân răng, cùi đúc và nguyên tắc sử dụng chốt sau điều trị tủy", ["s0:4.2.4", "s0:4.3", "s0:4.4"]),
        ("Bài 7: Đặc điểm, phân loại, module đàn hồi và kỹ thuật gắn chốt sợi trong tái tạo răng sau điều trị tủy", ["s0:Chốt sợi:"]),
    ],
    "TAP2_B08": [
        ("Bài 8: Mở đầu và lịch sử phát triển của phương pháp tẩy trắng răng", ["s0:MỞ ĐẦU", "s0:1"]),
        ("Bài 8: Màu sắc tự nhiên của răng và nguyên nhân đổi màu răng ngoại sinh", ["s0:2_own", "s0:2.1", "s0:2.2_own", "s0:2.2.1"]),
        ("Bài 8: Đổi màu răng nội sinh do nhiễm fluor, chấn thương và nhiễm tetracycline theo phân độ Boksman và Jordan", ["s0:2.2.2a"]),
        ("Bài 8: Đổi màu răng nội sinh do bệnh toàn thân, biến đổi tủy, sâu răng, vật liệu trám, tuổi già và chức năng", ["s0:2.2.2b"]),
        ("Bài 8: Cơ chế hóa học của sự nhiễm sắc răng ngoại sinh loại N1, N2 và N3", ["s0:3_own", "s0:3.1"]),
        ("Bài 8: Cơ chế nhiễm sắc răng do nguyên nhân nội sinh", ["s0:3.2"]),
        ("Bài 8: Các vật liệu tẩy trắng răng gồm muối dioxide, chlorine, Hydrogen peroxide và muối perborate", ["s0:4_own", "s0:4.1", "s0:4.2", "s0:4.3", "s0:4.4"]),
        ("Bài 8: Thành phần và các tá dược gồm Carbopol, Urea, Glycerine và chất bảo quản trong thuốc tẩy trắng Carbamide peroxide", ["s0:4.5"]),
        ("Bài 8: Cơ chế làm trắng răng của thuốc tẩy trắng và tiêu chuẩn an toàn, hiệu quả của vật liệu tẩy trắng", ["s0:4.6", "s0:4.7"]),
        ("Bài 8: Chẩn đoán đổi màu răng và các phương pháp xác định màu răng theo thang bậc VITA", ["s0:5", "s0:Bảng 8.1. Bảng phân độ màu t"]),
        ("Bài 8: Chỉ định, chống chỉ định, phản ứng phụ khi tẩy trắng răng và phương pháp loại bỏ nhiễm sắc cơ học", ["s0:6", "s0:7_own", "s0:7.1"]),
        ("Bài 8: Quy trình và kỹ thuật tẩy trắng răng tại nhà", ["s0:7.2"]),
        ("Bài 8: Quy trình và kỹ thuật tẩy trắng răng tại phòng khám", ["s0:7.3"]),
        ("Bài 8: Tẩy trắng răng kết hợp tại phòng khám với tại nhà và quy trình chuẩn bị trước khi tẩy trắng răng chết tủy", ["s0:7.4", "s0:7.5_own"]),
        ("Bài 8: Kỹ thuật tẩy trắng răng chết tủy tại nhà và tại phòng khám", ["s0:7.5.1", "s0:7.5.2"]),
    ],
}


def matches_spec(block_key: str, spec: str) -> bool:
    if spec.endswith("_own"):
        return block_key == spec[:-4]
    if block_key == spec:
        return True
    sub_s, key_s = spec.split(":", 1)
    sub_b, key_b = block_key.split(":", 1)
    if sub_s != sub_b:
        return False
    if not re.match(r"^\d+(?:\.\d+)*$", key_s):
        return False
    return key_b.startswith(key_s + ".")


def format_block_text(block: dict[str, Any], include_heading: bool = True) -> str:
    body = "\n".join(block["lines"]).strip()
    if ":ROOT#" in block["key"]:
        return body
    h = block["heading"].strip()
    if not include_heading or not h:
        return body
    if body:
        return f"{h}\n{body}"
    return h


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    encoder = LocalE5Embeddings(batch_size=32, threads=6, device="cpu")
    all_parents: list[dict[str, Any]] = []

    for lesson_id, plan in TAP2_PARENT_PLAN.items():
        md_path = TAP2_DIR / f"{lesson_id}.md"
        txt = clean_tap2_text(md_path.read_text(encoding="utf-8"))

        for rx, repl in TABLE_PROSE_MAP.get(lesson_id, []):
            txt, n = re.subn(rx, repl, txt)
            if n == 0:
                raise ValueError(f"{lesson_id}: table regex did not match: {rx[:70]}")
        if re.search(r"(?m)^\|.+\|$", txt):
            leftover = re.findall(r"(?m)^\|.+\|$", txt)[:3]
            raise ValueError(f"{lesson_id}: leftover pipe table rows: {leftover}")

        blocks = parse_tap2_blocks(lesson_id, txt)
        claimed = [False] * len(blocks)
        prev_end = -1

        for p_idx, (natural_title, specs) in enumerate(plan, 1):
            matched_indices = []
            for bi, blk in enumerate(blocks):
                if claimed[bi]:
                    continue
                if any(matches_spec(blk["key"], sp) for sp in specs):
                    matched_indices.append(bi)
                    claimed[bi] = True

            if not matched_indices:
                avail = [(i, b["key"], b["heading"][:35]) for i, b in enumerate(blocks) if not claimed[i]]
                raise ValueError(f"{lesson_id} parent #{p_idx} ({natural_title}) matched 0 blocks! specs={specs} avail={avail[:10]}")

            non_empty_between = [
                k for k in range(matched_indices[0], matched_indices[-1] + 1)
                if k not in matched_indices and any(l.strip() for l in blocks[k]["lines"])
            ]
            if non_empty_between:
                raise ValueError(
                    f"{lesson_id} parent #{p_idx} ({natural_title}) NON-CONTIGUOUS: matched={matched_indices}, gap={[(k, blocks[k]['key']) for k in non_empty_between]}"
                )
            if matched_indices[0] <= prev_end:
                raise ValueError(
                    f"{lesson_id} parent #{p_idx} ({natural_title}) OUT OF ORDER: starts at {matched_indices[0]} <= {prev_end}"
                )
            prev_end = matched_indices[-1]

            parts: list[str] = []
            notes_all: list[str] = []
            pages: set[int] = set()
            keys_included: list[str] = []
            for bi in matched_indices:
                blk = blocks[bi]
                pages.update(blk["pages"])
                keys_included.append(blk["key"])
                notes_all.extend(blk.get("notes") or [])
                if blk["key"].endswith(":HEAD") and not any(l.strip() for l in blk["lines"]):
                    continue
                frag = format_block_text(blk, include_heading=True).strip()
                if frag:
                    parts.append(frag)

            body = finalize_parent_body("\n\n".join(parts), notes_all)
            full_text = f"{natural_title}\n{body}"
            tok_len = encoder.token_lengths(["passage: " + full_text])[0]

            all_parents.append(
                {
                    "parent_id": f"{lesson_id}:p{p_idx:02d}",
                    "book": "TAP2",
                    "book_title": "Chữa răng và Nội nha Tập 2 (NXB Y học)",
                    "chapter_id": lesson_id,
                    "title": natural_title,
                    "source_keys": keys_included,
                    "pages": sorted(pages),
                    "chars": len(full_text),
                    "e5_tokens": int(tok_len),
                    "content": full_text,
                }
            )

        unclaimed = []
        for bi, blk in enumerate(blocks):
            if not claimed[bi]:
                body = "\n".join(blk["lines"]).strip()
                if body and body not in {"---", "***"} and not (":ROOT#" in blk["key"] and len(body) < 80 and body.isupper()):
                    unclaimed.append((blk["key"], blk["heading"], len(body)))
        if unclaimed:
            raise ValueError(f"{lesson_id}: UNCLAIMED non-empty blocks: {unclaimed}")

    out_jsonl = OUT_DIR / "parents.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in all_parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    toks = sorted(p["e5_tokens"] for p in all_parents)
    n = len(toks)
    print(f"TAP2 Parents built: {n} parents | ZERO dropped blocks | ZERO pipe tables remaining")
    print(
        f"E5 token stats: min={toks[0]} | p25={toks[n//4]} | med={toks[n//2]} | "
        f"p75={toks[int(n*0.75)]} | p90={toks[int(n*0.9)]} | max={toks[-1]}"
    )
    over_1050 = [p for p in all_parents if p["e5_tokens"] > 1050]
    under_120 = [p for p in all_parents if p["e5_tokens"] < 120]
    print(f"Parents > 1050 E5 tokens: {len(over_1050)}")
    for p in over_1050:
        print(f"  [>1050] {p['parent_id']} ({p['e5_tokens']} tok): {p['title']}")
    print(f"Parents < 120 E5 tokens: {len(under_120)}")
    for p in under_120:
        print(f"  [<120]  {p['parent_id']} ({p['e5_tokens']} tok): {p['title']}")


if __name__ == "__main__":
    main()
