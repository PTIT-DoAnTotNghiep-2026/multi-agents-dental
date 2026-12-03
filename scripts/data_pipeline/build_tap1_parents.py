"""Dedicated, hand-crafted Parent-Unit Builder for TAP1 (Chữa răng Nội nha Tập 1 — ĐH Y Hà Nội / NXB Y học).

Design tailored specifically to TAP1's 8 lessons across Chapters I & II:
  - Strips empty wrapper H1/H2 headers (`Chương I`, `Bài 1`, `BỆNH LÝ RĂNG`) & standalone `[Sơ đồ ...]` lines.
  - Cleans all inline LaTeX math (`$\\rightarrow$`, `$\\le$`, `$\\text{Ca}_{10}...$`, etc.) to clean Unicode,
    and unescapes Markdown `\\+` / `\\*` prefixes cleanly.
  - Tracks multi-section Roman/letter scopes explicitly in TAP1_B02 (`sI`, `sIIA`, `sIIB`, `sIII`) and
    TAP1_B06 (`sI`, `sII`) so repeating section numbers never collide.
  - Converts ALL 4 Markdown tables (Black Site/Size matrix, restorative materials comparison x2,
    acute pulpitis vs apical periodontitis differential diagnosis) into natural Vietnamese bullet prose.
  - Sub-splits the 5 oversized single blocks (>1,050 E5 tokens) at verbatim natural transitions:
      * TAP1_B01 6.1.1 -> Khám bằng mắt | Các phương tiện hỗ trợ chẩn đoán sâu răng sớm
      * TAP1_B06 3.2.2 -> Nhìn, khám, sờ, gõ | Lung lay răng & nguyên tắc thử nghiệm tủy
      * TAP1_B06 d)    -> Laser Doppler flowmetry, quang phổ, oxy mạch | Phát hiện vết nứt dọc & Xquang nội nha
      * TAP1_B08 1.4.1 -> Mài chỉnh điểm chạm sớm & chạm quá mức | Mài chỉnh cản trở sang bên & lưu ý
      * TAP1_B08 a)    -> Quy trình đóng chóp bằng calci hydroxide | Cơ chế hình thành mô calci hóa vùng cuống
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

TAP1_DIR = REPO / "data/processed/internal_books_clean_md/TAP1"
OUT_DIR = REPO / "data/processed/internal_v4_staging/TAP1"

TABLE_PROSE_MAP: dict[str, list[tuple[str, str]]] = {
    "TAP1_B01": [
        (
            r"(?m)^\| BLACK \| Vị trí \| Kích thước \| \| \| \|\n\|[\s:| -]+\|\n[\s\S]*?\| Classe V \|[^\n]+\|",
            (
                "Phân loại lỗ sâu theo vị trí và kích thước (đối chiếu với phân loại Black, với 4 mức kích thước: 1 – Nhỏ, 2 – Trung bình, 3 – Rộng, 4 – Rất rộng):\n"
                "- Vị trí 1 (Hố, rãnh mặt nhẵn — tương ứng Black loại I): gồm các mã 1.1 (nhỏ), 1.2 (trung bình), 1.3 (rộng), 1.4 (rất rộng).\n"
                "- Vị trí 2 (Mặt tiếp giáp — tương ứng Black loại II, III, IV): gồm các mã 2.1 (nhỏ), 2.2 (trung bình), 2.3 (rộng), 2.4 (rất rộng).\n"
                "- Vị trí 3 (Cổ răng, chân răng — tương ứng Black loại V): gồm các mã 3.1 (nhỏ), 3.2 (trung bình), 3.3 (rộng), 3.4 (rất rộng)."
            ),
        ),
        (
            r"(?m)^\| \| Ưu điểm \| Nhược điểm \|\n\|[\s:| -]+\|\n[\s\S]*?\| GIC cải tiến<br>Compomere \|[^\n]+\|",
            (
                "So sánh ưu điểm và nhược điểm các vật liệu trám phục hồi sâu răng:\n"
                "- Amalgam:\n"
                "  + Ưu điểm: đơn giản, nhanh, rẻ, không gây nhạy cảm, bền.\n"
                "  + Nhược điểm: không dính, đòi hỏi lưu giữ cơ học lỗ trám, gây hại cho môi trường và nghề nghiệp, gây lo lắng cho cộng đồng.\n"
                "- Composite:\n"
                "  + Ưu điểm: dính, thẩm mỹ, đặc tính mòn có thể chấp nhận được, yêu cầu nhiều trang thiết bị.\n"
                "  + Nhược điểm: gây nhạy cảm, đòi hỏi đặt đam cao su, sâu răng thứ phát, giá thành cao.\n"
                "- Glass-ionomer Cement (GIC):\n"
                "  + Ưu điểm: dính, thẩm mỹ, giải phóng fluor.\n"
                "  + Nhược điểm: thời gian đông cứng dài, giòn và dễ vỡ, xu hướng xói mòn và mòn, không cản quang.\n"
                "- GIC cải tiến và Compomere:\n"
                "  + Ưu điểm: dính, thẩm mỹ, yêu cầu nhiều trang thiết bị, thao tác đơn giản.\n"
                "  + Nhược điểm: độ bền chưa được biết, hấp thu nước, một số loại cản quang."
            ),
        ),
    ],
    "TAP1_B05": [
        (
            r"(?m)^\| Viêm tuỷ cấp \| Viêm quanh cuống \|\n\|---\|---\|\n[\s\S]*?\| Xquang: bình thường \|[^\n]+\|",
            (
                "So sánh chẩn đoán phân biệt giữa viêm tủy cấp và viêm quanh cuống:\n"
                "- Dấu hiệu toàn thân: viêm tủy cấp không có dấu hiệu toàn thân; viêm quanh cuống có mệt mỏi, sốt cao, có phản ứng hạch vùng.\n"
                "- Tính chất đau và răng: viêm tủy cấp đau tự nhiên, thành cơn, kéo dài, khoảng cách giữa các cơn đau ngắn, đau nhiều về đêm và đau tăng khi ăn nhai; viêm quanh cuống đau tự nhiên, âm ỉ, liên tục, răng lung lay và chồi cao.\n"
                "- Thử tủy: viêm tủy cấp thử tủy dương tính (+); viêm quanh cuống thử tủy âm tính (–).\n"
                "- Hình ảnh Xquang: viêm tủy cấp có Xquang bình thường; viêm quanh cuống có hình ảnh giãn rộng dây chằng nha chu."
            ),
        ),
    ],
    "TAP1_B07": [
        (
            r"(?m)^\| \| Ưu điểm \| Nhược điểm \|\n\|[\s:| -]+\|\n[\s\S]*?\| GIC cải tiến<br>Compomere \|[^\n]+\|",
            (
                "So sánh ưu điểm và nhược điểm của các vật liệu trám thông thường:\n"
                "- Amalgam:\n"
                "  + Ưu điểm: đơn giản, nhanh, rẻ, không gây nhạy cảm, bền.\n"
                "  + Nhược điểm: không dính, đòi hỏi lưu giữ cơ học lỗ trám, gây hại cho môi trường và nghề nghiệp, gây lo lắng cho cộng đồng.\n"
                "- Composite:\n"
                "  + Ưu điểm: dính, thẩm mỹ, đặc tính mòn có thể chấp nhận được, yêu cầu nhiều trang thiết bị.\n"
                "  + Nhược điểm: gây nhạy cảm, đòi hỏi đặt đê cao su, sâu răng thứ phát, giá thành cao.\n"
                "- Xi măng thủy tinh (GIC):\n"
                "  + Ưu điểm: dính, thẩm mỹ, giải phóng fluor.\n"
                "  + Nhược điểm: thời gian đông cứng dài, giòn và dễ vỡ, xu hướng xói mòn và mòn, không cản quang.\n"
                "- GIC cải tiến và Compomere:\n"
                "  + Ưu điểm: dính, thẩm mỹ, yêu cầu nhiều trang thiết bị, thao tác đơn giản.\n"
                "  + Nhược điểm: độ bền chưa được biết, hấp thu nước, một số loại cản quang."
            ),
        ),
    ],
}

SUBSPLIT_RULES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("TAP1_B01", "s0:6.1.1"): (r"^\*b\) Các phương tiện hỗ trợ chẩn đoán các tổn thương sớm:\*", "s0:6.1.1a", "s0:6.1.1b"),
    ("TAP1_B06", "sI:3.2.2"): (r"^\*\*\*Lung lay răng:\*\*\*", "sI:3.2.2a", "sI:3.2.2b"),
    ("TAP1_B06", "sI:d"): (r"^\*\*Cách phát hiện vết nứt dọc trên thân và chân răng:\*\*", "sI:da", "sI:db"),
    ("TAP1_B08", "s0:1.4.1"): (r"^\*c\) Mài chỉnh các điểm cản trở cắn:\*", "s0:1.4.1a", "s0:1.4.1b"),
    ("TAP1_B08", "s0:a#2"): (r"^- Cơ chế hình thành mô calci hoá vùng cuống", "s0:a#2a", "s0:a#2b"),
}


def clean_tap1_text(text: str) -> str:
    repls = [
        (r"$\text{Ca}_{10}(\text{PO}_4)_6(\text{OH})_2$", "Ca10(PO4)6(OH)2"),
        (r"$\text{Ca}^{2+}$", "Ca2+"),
        (r"$\text{PO}_4^{3-}$", "PO4^3-"),
        (r"$\rightarrow$", "→"),
        (r"$\alpha$", "α"),
        (r"$\beta$", "β"),
        (r"$\delta$", "δ"),
        (r"$\mu$", "µ"),
        (r"$\ge$", "≥"),
        (r"$\le$", "≤"),
        (r"$^0$", "°"),
    ]
    for a, b in repls:
        text = text.replace(a, b)
    # Unescape markdown escaped bullets (\+ -> +, \* -> -)
    text = re.sub(r"(?m)^\\\+\s*", "+ ", text)
    text = re.sub(r"(?m)^\\\*\s*", "- ", text)
    text = re.sub(r"(?m)^\*\\\*\s*", "- *", text)
    return text


def detect_section_scope(lesson_id: str, clean_title: str, cur_sec: str) -> str | None:
    if lesson_id == "TAP1_B02":
        if clean_title.startswith("I. "):
            return "sI"
        if clean_title.startswith("II. "):
            return "sII"
        if clean_title.startswith("A. CẤU TRÚC"):
            return "sIIA"
        if clean_title.startswith("B. NHIỄM MÀU"):
            return "sIIB"
        if clean_title.startswith("III. "):
            return "sIII"
    if lesson_id == "TAP1_B06":
        if clean_title.startswith("I. "):
            return "sI"
        if clean_title.startswith("II. "):
            return "sII"
    return None


def normalize_key(clean_title: str) -> str:
    t = re.sub(r"^[*_]+", "", clean_title).strip()
    m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", t)
    if m:
        return m.group(1)
    m2 = re.match(r"^([a-z])\)\s+", t)
    if m2:
        return m2.group(1)
    return t[:28]


def parse_tap1_blocks(lesson_id: str, md_text: str) -> list[dict[str, Any]]:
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
            new_sec = detect_section_scope(lesson_id, clean_title, cur_sec)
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


# Hand-crafted Parent Plan for ALL 8 lessons of TAP1 (Chữa răng Nội nha Tập 1)
TAP1_PARENT_PLAN: dict[str, list[tuple[str, list[str]]]] = {
    "TAP1_B01": [
        ("Bài 1: Đại cương về sâu răng và thành phần, đặc tính lý học của men răng trưởng thành", ["s0:ĐẠI CƯƠNG", "s0:1_own", "s0:1.1"]),
        ("Bài 1: Thành phần và đặc tính lý học của ngà răng trưởng thành", ["s0:1.2"]),
        ("Bài 1: Vai trò của vi khuẩn và mảng bám răng trong bệnh căn sâu răng", ["s0:2_own", "s0:2.1"]),
        ("Bài 1: Vai trò của carbohydrate, men răng, hình thể và vị trí răng trong bệnh căn sâu răng", ["s0:2.2", "s0:2.3"]),
        ("Bài 1: Vai trò của nước bọt, chế độ ăn và miễn dịch đối với bệnh sâu răng", ["s0:2.4"]),
        ("Bài 1: Các học thuyết cơ chế bệnh sinh của bệnh sâu răng gồm thuyết Miller, Davies, Gottlieb và phức vòng càng", ["s0:3_own", "s0:3.1", "s0:3.2", "s0:3.3", "s0:3.4"]),
        ("Bài 1: Thuyết động học sâu răng về quá trình hủy khoáng và tái khoáng", ["s0:3.5", "s0:Sự huỷ khoáng:", "s0:Sự tái khoáng:"]),
        ("Bài 1: Mô bệnh học sâu men mặt nhẵn, sâu men hố rãnh, sâu ngà răng và sâu chân răng", ["s0:4"]),
        ("Bài 1: Các phương pháp phân loại bệnh sâu răng theo vị trí, tiến triển, Black, độ sâu, bệnh sinh và theo vị trí kết hợp kích thước", ["s0:5_own", "s0:5.1", "s0:5.2", "s0:5.3", "s0:5.4", "s0:5.5", "s0:5.6", "s0:Bảng 1.1. Phân loại lỗ sâu t", "s0:Vị trí", "s0:Kích thước", "s0:5.7", "s0:5.8"]),
        ("Bài 1: Đại cương triệu chứng lâm sàng tổn thương sâu răng sớm và thăm khám bằng mắt", ["s0:6_own", "s0:6.1_own", "s0:6.1.1a"]),
        ("Bài 1: Các phương tiện hỗ trợ chẩn đoán sâu răng sớm gồm phim cánh cắn, ERM, laser huỳnh quang và DIFOTI", ["s0:6.1.1b"]),
        ("Bài 1: Chẩn đoán sâu răng giai đoạn hình thành lỗ sâu, thử nghiệm và các trường hợp khó chẩn đoán", ["s0:6.1.2", "s0:d", "s0:e", "s0:6.1.3"]),
        ("Bài 1: Chẩn đoán xác định và chẩn đoán phân biệt sâu răng sớm và sâu ngà", ["s0:6.2", "s0:6.3"]),
        ("Bài 1: Điều trị dự phòng và điều trị sâu răng sớm bằng liệu pháp fluor, tái khoáng và trám bít hố rãnh", ["s0:7_own", "s0:7.1", "s0:7.2"]),
        ("Bài 1: Điều trị trám phục hồi vĩnh viễn, so sánh vật liệu trám và trám kiểm soát sâu răng", ["s0:7.3", "s0:Bảng 1.2. So sánh ưu, nhược "]),
        ("Bài 1: Các biến chứng trong và sau điều trị sâu răng", ["s0:8"]),
    ],
    "TAP1_B02": [
        ("Bài 2: Mở đầu tổn thương mô cứng không do sâu răng và bệnh mòn răng do tiếp xúc răng (attrition)", ["sI:HEAD", "sI:1"]),
        ("Bài 2: Định nghĩa, nguyên nhân, đặc điểm, chẩn đoán, điều trị mài mòn răng và mòn răng do bàn chải", ["sI:2"]),
        ("Bài 2: Định nghĩa, cơ chế, nguyên nhân, đặc điểm, chẩn đoán và điều trị mài mòn hóa học răng", ["sI:3"]),
        ("Bài 2: Định nghĩa, nguyên nhân, đặc điểm, chẩn đoán và điều trị tiêu cổ răng", ["sI:4"]),
        ("Bài 2: Nguyên nhân tại chỗ, toàn thân và di truyền của tạo men răng không hoàn chỉnh", ["sII:HEAD", "sIIA:HEAD", "sIIA:1_own", "sIIA:1.1", "sIIA:b"]),
        ("Bài 2: Phân loại và hướng điều trị các thể thiểu sản men, kém khoáng hóa và men chưa trưởng thành của tạo men không hoàn chỉnh", ["sIIA:1.2", "sIIA:1.3"]),
        ("Bài 2: Đặc điểm và hướng điều trị các bệnh lý tạo ngà bất thường gồm sinh ngà bất toàn và loạn sản ngà", ["sIIA:2"]),
        ("Bài 2: Bệnh lý tạo cement bất thường gồm quá sản cement và thiểu sản cement", ["sIIA:3"]),
        ("Bài 2: Nhiễm màu răng do bilirubin, porphyrin và tetracyclin trong thời kỳ hình thành và phát triển răng", ["sIIB:HEAD", "sIIB:1"]),
        ("Bài 2: Đổi màu răng sau khi mọc do nguyên nhân nội sinh và nguyên nhân ngoại sinh", ["sIIB:2"]),
        ("Bài 2: Cơ chế bệnh sinh, phân loại tiêu chân răng và ngoại tiêu do kích thích ngắn hạn, dài hạn", ["sIII:HEAD", "sIII:1", "sIII:2", "sIII:3_own", "sIII:3.1_own", "sIII:3.1.1", "sIII:3.1.2"]),
        ("Bài 2: Đặc điểm tiêu cổ răng thâm nhập, nội tiêu chân răng và dự phòng, hướng điều trị tiêu chân răng", ["sIII:3.1.3", "sIII:3.2", "sIII:4"]),
    ],
    "TAP1_B03": [
        ("Bài 3: Bất thường về số lượng răng gồm thiếu răng và thừa răng", ["s0:1", "s0:a", "s0:b"]),
        ("Bài 3: Bất thường về hình dạng răng gồm răng lộn ra ngoài, răng trong răng, răng dính sinh đôi và bất thường chân răng", ["s0:2"]),
        ("Bài 3: Bất thường về vị trí và bất thường về thể tích răng gồm răng nhỏ, răng to và bất thường thể tích chân răng", ["s0:3", "s0:4"]),
        ("Bài 3: Bất thường về cấu trúc men răng, ngà răng và xương răng cement", ["s0:5_own", "s0:a#2", "s0:b#2", "s0:c", "s0:d", "s0:5.1", "s0:5.2", "s0:5.3"]),
    ],
    "TAP1_B04": [
        ("Bài 4: Đặt vấn đề và mô học các thành phần tế bào, sợi và chất căn bản của mô tủy răng", ["s0:ĐẶT VẤN ĐỀ", "s0:1_own", "s0:1.1"]),
        ("Bài 4: Cấu trúc thần kinh và các chức năng sinh lý của tủy răng", ["s0:1.2", "s0:1.3"]),
        ("Bài 4: Nguyên nhân gây bệnh tủy răng do vi khuẩn và các kích thích cơ học, hóa học", ["s0:2_own", "s0:2.1"]),
        ("Bài 4: Ba đặc tính mô học quan trọng, hai giai đoạn viêm tủy và khả năng sửa chữa của tủy răng", ["s0:2.2", "s0:2.3"]),
        ("Bài 4: Phân loại bệnh tủy răng theo Ingle và theo L.J. Baume", ["s0:3_own", "s0:3.1", "s0:3.2"]),
        ("Bài 4: Phân loại bệnh tủy răng theo triệu chứng gồm viêm tủy có hồi phục, viêm tủy không hồi phục và viêm tủy phì đại", ["s0:3.3_own", "s0:3.3.1", "s0:3.3.2", "s0:3.3.3"]),
        ("Bài 4: Tủy hoại tử, thoái hóa tủy, nội tiêu và hướng điều trị, dự phòng bệnh lý tủy răng", ["s0:3.3.4", "s0:3.3.5", "s0:3.3.6", "s0:4", "s0:5"]),
    ],
    "TAP1_B05": [
        ("Bài 5: Mở đầu và giải phẫu xương răng cement cùng lỗ cuống răng ở vùng cuống răng", ["s0:MỞ ĐẦU", "s0:1"]),
        ("Bài 5: Các nguyên nhân gây bệnh lý cuống răng do nhiễm khuẩn, sang chấn và sai sót trong điều trị tủy", ["s0:2"]),
        ("Bài 5: Các hệ thống phân loại bệnh lý cuống răng theo lâm sàng, giải phẫu bệnh và phân loại của Hess", ["s0:4"]),
        ("Bài 5: Mô bệnh học viêm quanh cuống cấp tính và áp xe quanh cuống cấp tính", ["s0:5_own", "s0:5.1"]),
        ("Bài 5: Mô bệnh học thể không đau vùng cuống răng gồm viêm xương đặc, viêm mạn tính, u hạt, áp xe mạn và nang quanh cuống", ["s0:5.2"]),
        ("Bài 5: Đáp ứng miễn dịch dịch thể và miễn dịch qua trung gian tế bào vùng quanh cuống răng", ["s0:6"]),
        ("Bài 5: Triệu chứng lâm sàng viêm quanh cuống bán cấp, viêm quanh cuống cấp tính và chẩn đoán phân biệt với viêm tủy cấp", ["s0:7_own", "s0:7.1", "s0:7.2"]),
        ("Bài 5: Triệu chứng lâm sàng viêm quanh cuống mạn tính và các phương pháp điều trị viêm quanh cuống", ["s0:7.3", "s0:8"]),
    ],
    "TAP1_B06": [
        ("Bài 6: Đặt vấn đề, dụng cụ khám, hỏi bệnh sử, tiền sử và khám toàn thân, khám ngoài mặt", ["s0:ĐẶT VẤN ĐỀ", "sI:HEAD", "sI:1", "sI:2", "sI:3_own", "sI:3.1", "sI:3.2_own", "sI:3.2.1"]),
        ("Bài 6: Khám trong miệng bằng nhìn, khám cung răng, sờ và thử nghiệm gõ răng", ["sI:3.2.2a"]),
        ("Bài 6: Đánh giá độ lung lay răng và các nguyên tắc chung khi thử nghiệm tủy răng", ["sI:3.2.2b"]),
        ("Bài 6: Thử nghiệm nhiệt nóng và lạnh để đánh giá sức sống tủy răng", ["sI:a"]),
        ("Bài 6: Thử điện và thử cơ học bằng thử ngà hoặc cắn để đánh giá sức sống tủy răng", ["sI:b", "sI:c"]),
        ("Bài 6: Thử tủy bằng Laser Doppler flowmetry (LDF) và các phương pháp quang học không xâm lấn", ["sI:da"]),
        ("Bài 6: Phát hiện vết nứt dọc thân và chân răng bằng ánh sáng sợi hoặc nhuộm màu và cách đọc phim Xquang nội nha", ["sI:db"]),
        ("Bài 6: Chỉ định, chống chỉ định, đánh giá trước điều trị tủy răng và lập kế hoạch điều trị", ["sII:HEAD", "sII:1", "sII:2", "sII:3", "sII:4"]),
    ],
    "TAP1_B07": [
        ("Bài 7: Đại cương trám kiểm soát sâu răng, trám phục hồi vĩnh viễn và so sánh các vật liệu trám", ["s0:ĐẠI CƯƠNG", "s0:1", "s0:Chỉ định:", "s0:Vật liệu:", "s0:2", "s0:So sánh ưu, nhược điểm các v"]),
        ("Bài 7: Đặc điểm lý học, hóa học, giai đoạn đông cứng, sinh học và thẩm mỹ của xi măng thủy tinh (GIC)", ["s0:3_own", "s0:3.1_own", "s0:3.1.1", "s0:3.1.2", "s0:c", "s0:3.1.3", "s0:3.1.4"]),
        ("Bài 7: Chỉ định, cách sử dụng và kỹ thuật trám răng bằng xi măng thủy tinh (GIC)", ["s0:3.2", "s0:3.3", "s0:3.4"]),
        ("Bài 7: Các lưu ý khi trám GIC về mài mòn bề mặt, bọng khí, điểm tiếp xúc và lưu giữ kém", ["s0:3.5"]),
        ("Bài 7: Giới thiệu, phân loại và các đặc điểm lý học, hóa học, sinh học của composite nha khoa", ["s0:4_own", "s0:4.1"]),
        ("Bài 7: Cơ chế kết dính men ngà, chỉ định và kỹ thuật trám răng bằng composite", ["s0:4.2_own", "s0:4.2.1", "s0:a", "s0:b", "s0:4.2.2", "s0:4.2.3"]),
        ("Bài 7: Một số lưu ý về kích thích tủy và sự co do trùng hợp khi trám composite", ["s0:4.2.4"]),
        ("Bài 7: Xử trí hở rìa miếng trám, mài mòn bề mặt, bọng khí, điểm tiếp xúc và lưu giữ kém khi trám composite", ["s0:c#2", "s0:d", "s0:e", "s0:g", "s0:h"]),
        ("Bài 7: Đại cương và các bước kỹ thuật trám răng bằng amalgam", ["s0:5_own", "s0:5.1"]),
        ("Bài 7: Một số lưu ý và biến chứng khi trám amalgam gồm vỡ mối trám, gãy rìa, vỡ răng, điểm tiếp xúc kém và nhạy cảm sau trám", ["s0:5.2"]),
        ("Bài 7: Dụng cụ và kỹ thuật tạo hình, hoàn thiện mối trám amalgam và composite", ["s0:6"]),
    ],
    "TAP1_B08": [
        ("Bài 8: Điều trị nguyên nhân, triệu chứng mòn răng do tiếp xúc răng (attrition) và phương pháp điều trị nhạy cảm ngà tại nhà", ["s0:ROOT#1", "s0:1_own", "s0:1.1_own", "s0:1.1.1", "s0:1.1.2", "s0:Các phương pháp điều trị nhạ", "s0:a"]),
        ("Bài 8: Điều trị tích cực nhạy cảm ngà tại phòng khám và điều trị phục hồi mòn răng do tiếp xúc răng và mài mòn răng", ["s0:b", "s0:1.1.3", "s0:1.2"]),
        ("Bài 8: Phương pháp điều trị và phục hồi mòn hóa học răng", ["s0:1.3"]),
        ("Bài 8: Điều trị nguyên nhân tiêu cổ răng và kỹ thuật mài chỉnh điểm chạm sớm, điểm chạm quá mức", ["s0:1.4_own", "s0:1.4.1a"]),
        ("Bài 8: Mài chỉnh điểm cản trở cắn sang bên, lưu ý khi mài chỉnh khớp cắn và phục hồi tiêu cổ răng", ["s0:1.4.1b", "s0:1.4.2"]),
        ("Bài 8: Điều trị tạo men không hoàn chỉnh bằng trám thẩm mỹ composite và phục hình mặt dán sứ veneer", ["s0:2_own", "s0:2.1"]),
        ("Bài 8: Điều trị tạo ngà bất thường và nhiễm màu răng sinh lý, bệnh lý", ["s0:2.2", "s0:2.3"]),
        ("Bài 8: Điều trị ngoại tiêu cổ răng thâm nhập, ngoại tiêu do chấn thương và do nhiễm trùng tủy răng", ["s0:3_own", "s0:3.1_own", "s0:3.1.1", "s0:3.1.2", "s0:3.1.3"]),
        ("Bài 8: Kỹ thuật điều trị đóng chóp ngoại tiêu chóp răng bằng calci hydroxide", ["s0:a#2a"]),
        ("Bài 8: Cơ chế hình thành mô calci hóa vùng cuống của calci hydroxide", ["s0:a#2b"]),
        ("Bài 8: Điều trị ngoại tiêu chóp răng bằng cách tạo nút chặn chóp với MTA hoặc Biodentine và điều trị nội tiêu", ["s0:b#2", "s0:MTA:", "s0:Biodentine:", "s0:3.2"]),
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
    # Only expand numeric hierarchy (e.g. `2` -> `2.1`, `2.1.1`), not single letters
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

    for lesson_id, plan in TAP1_PARENT_PLAN.items():
        md_path = TAP1_DIR / f"{lesson_id}.md"
        txt = clean_tap1_text(md_path.read_text(encoding="utf-8"))

        for rx, repl in TABLE_PROSE_MAP.get(lesson_id, []):
            txt, n = re.subn(rx, repl, txt)
            if n == 0:
                raise ValueError(f"{lesson_id}: table regex did not match: {rx[:70]}")
        if re.search(r"(?m)^\|.+\|$", txt):
            leftover = re.findall(r"(?m)^\|.+\|$", txt)[:3]
            raise ValueError(f"{lesson_id}: leftover pipe table rows: {leftover}")

        blocks = parse_tap1_blocks(lesson_id, txt)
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
                    "book": "TAP1",
                    "book_title": "Chữa răng và Nội nha Tập 1 (NXB Y học)",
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
    print(f"TAP1 Parents built: {n} parents | ZERO dropped blocks | ZERO pipe tables remaining")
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
