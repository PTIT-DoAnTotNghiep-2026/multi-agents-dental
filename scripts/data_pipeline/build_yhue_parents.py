"""Dedicated, hand-crafted Parent-Unit Builder for YHUE (Giáo trình Răng Hàm Mặt - ĐH Y Dược Huế).

Design tailored specifically to YHUE's 13 chapters:
  - Converts all 8 Markdown tables into natural Vietnamese bullet prose (100% number fidelity).
  - Groups/splits strictly by clinical topic & disease boundary (never mixing separate diseases:
    e.g., CH05 splits 6.1 Gingivitis / 6.2 Periodontitis / 6.3 Juvenile Periodontosis;
    CH06 splits all 10 abscess/phlegmon types 7.1.1-7.2.3 as standalone Parents;
    CH09 splits each benign tumor separately; CH13 splits systemic diseases cleanly).
  - Places 1 concise, natural Vietnamese title line (with explicit disease/topic) at Line 1 of every Parent.
  - Verifies 100% section coverage (zero dropped clinical sections, zero duplicated text).
  - Measures exact `intfloat/multilingual-e5-small` token counts for every Parent.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main")
sys.path.insert(0, str(REPO))

from src.rag.local_embeddings import LocalE5Embeddings
sys.path.insert(0, str(REPO / "scripts"))
from parent_builder_utils import finalize_parent_body, join_across_page_breaks

YHUE_DIR = REPO / "data/processed/internal_books_clean_md/YHUE"
OUT_DIR = REPO / "data/processed/internal_v4_staging/YHUE"

# Clean prose replacements for all 8 Markdown tables in YHUE (100% exact fidelity to original numbers)
TABLE_PROSE_MAP: dict[str, list[tuple[str, str]]] = {
    "YHUE_CH01": [
        (
            r"(?m)^\| \*Tên răng\* \| \*Ký hiệu\* \|\n\|---\|:---:\|\n\| Răng cửa giữa là răng sữa số \| 1 \|\n\| Răng cửa bên \| 2 \|\n\| Răng nanh \| 3 \|\n\| Răng hàm thứ nhất \(cối 1\) \| 4 \|\n\| Răng hàm thứ hai \(cối 2\) \| 5 \|",
            (
                "Ký hiệu các răng trong bộ răng sữa:\n"
                "- Răng cửa giữa: răng sữa số 1.\n"
                "- Răng cửa bên: răng sữa số 2.\n"
                "- Răng nanh: răng sữa số 3.\n"
                "- Răng hàm thứ nhất (cối 1): răng sữa số 4.\n"
                "- Răng hàm thứ hai (cối 2): răng sữa số 5."
            ),
        ),
        (
            r"(?m)^\| \*Tên răng\* \| \*Ký hiệu\* \|\n\|---\|:---:\|\n\| Răng cửa giữa là răng vĩnh viễn số \| 1 \|[\s\S]*?\| Răng hàm lớn thứ ba \(cối lớn 3: răng khôn\) \| 8 \|",
            (
                "Ký hiệu các răng trong bộ răng vĩnh viễn:\n"
                "- Răng cửa giữa: răng vĩnh viễn số 1.\n"
                "- Răng cửa bên: răng vĩnh viễn số 2.\n"
                "- Răng nanh: răng vĩnh viễn số 3.\n"
                "- Răng hàm nhỏ thứ nhất (cối nhỏ 1): răng vĩnh viễn số 4.\n"
                "- Răng hàm nhỏ thứ hai (cối nhỏ 2): răng vĩnh viễn số 5.\n"
                "- Răng hàm lớn thứ nhất (cối lớn 1, răng sáu tuổi): răng vĩnh viễn số 6.\n"
                "- Răng hàm lớn thứ hai (cối lớn 2, răng mười hai tuổi): răng vĩnh viễn số 7.\n"
                "- Răng hàm lớn thứ ba (cối lớn 3, răng khôn): răng vĩnh viễn số 8."
            ),
        ),
    ],
    "YHUE_CH02": [
        (
            r"(?m)^\*\*Bảng 2\.1: Tuổi mọc và thay răng sữa\*\*\s*\n+\| Tên Răng \| Tuổi Mọc \| Tuổi Thay \|[\s\S]*?\| - Răng hàm \(cối\) sữa 2 \| 24 tháng \| 12 tuổi \|",
            (
                "Bảng 2.1: Tuổi mọc và tuổi thay răng sữa:\n"
                "- Hàm dưới:\n"
                "  + Răng cửa giữa: mọc lúc 6 tháng, thay lúc 6–7 tuổi.\n"
                "  + Răng cửa bên: mọc lúc 7 tháng, thay lúc 7–8 tuổi.\n"
                "  + Răng hàm (cối) sữa 1: mọc lúc 12 tháng, thay lúc 9–10 tuổi.\n"
                "  + Răng nanh: mọc lúc 16 tháng, thay lúc 10–11 tuổi.\n"
                "  + Răng hàm (cối) sữa 2: mọc lúc 24 tháng, thay lúc 11 tuổi.\n"
                "- Hàm trên:\n"
                "  + Răng cửa giữa: mọc lúc 7 tháng, thay lúc 7 tuổi.\n"
                "  + Răng cửa bên: mọc lúc 9 tháng, thay lúc 8 tuổi.\n"
                "  + Răng hàm (cối) sữa 1: mọc lúc 14 tháng, thay lúc 11–12 tuổi.\n"
                "  + Răng nanh: mọc lúc 18 tháng, thay lúc 11–12 tuổi.\n"
                "  + Răng hàm (cối) sữa 2: mọc lúc 24 tháng, thay lúc 12 tuổi."
            ),
        ),
        (
            r"(?m)^\*\*Bảng 2\.2: Tuổi mọc răng vĩnh viễn\*\*\s*\n+\| Tên Răng \| Hàm dưới \| Hàm trên \|[\s\S]*?\| - Răng hàm \(cối\) lớn 3[^\n]*\| 17-21 tuổi \| 17-21 tuổi \|",
            (
                "Bảng 2.2: Tuổi mọc răng vĩnh viễn:\n"
                "- Răng cửa giữa: hàm dưới 6–7 tuổi, hàm trên 7 tuổi.\n"
                "- Răng cửa bên: hàm dưới 7–8 tuổi, hàm trên 8 tuổi.\n"
                "- Răng hàm (cối) nhỏ 1: hàm dưới 9–10 tuổi, hàm trên 9–10 tuổi.\n"
                "- Răng nanh: hàm dưới 10–11 tuổi, hàm trên 11 tuổi.\n"
                "- Răng hàm (cối) nhỏ 2: hàm dưới 11–12 tuổi, hàm trên 12 tuổi.\n"
                "- Răng hàm (cối) lớn 1: hàm dưới 6–7 tuổi, hàm trên 6–7 tuổi.\n"
                "- Răng hàm (cối) lớn 2: hàm dưới 11–13 tuổi, hàm trên 12–13 tuổi.\n"
                "- Răng hàm (cối) lớn 3 (răng khôn): hàm dưới 17–21 tuổi, hàm trên 17–21 tuổi."
            ),
        ),
    ],
    "YHUE_CH03": [
        (
            r"(?m)^\*\*Bảng 3\.1: Tỷ lệ bệnh sâu răng theo tuổi và vùng địa lý\*\*\s*\n+\| Lứa tuổi \|[\s\S]*?\| 35-44 \|[^\n]+\|",
            (
                "Bảng 3.1: Tỷ lệ bệnh sâu răng theo tuổi và vùng địa lý:\n"
                "- Lứa tuổi 12: tỉ lệ chung 57% (Hà Nội 36%, Huế 41,2%, TP HCM 83,9%, Cao Bằng 60%, Đà Lạt - Lâm Đồng 82,25%).\n"
                "- Lứa tuổi 15: tỉ lệ chung 60% (Hà Nội 44%, Huế 43,7%, TP HCM 96%, Cao Bằng 62%).\n"
                "- Lứa tuổi 35–44: tỉ lệ chung 72% (Hà Nội 76%, Huế 64,2%, TP HCM 92%, Cao Bằng 68%)."
            ),
        ),
    ],
    "YHUE_CH05": [
        (
            r"(?m)^\| Tuổi \| Cả nước \| T\.P Hà Nội \| T\.P HCM \| Cao Bằng \|\n\|[\s:| -]+\|\n\| 12 \|[^\n]+\|\n\| 15 \|[^\n]+\|\n\| 35-44 \|[^\n]+\|",
            (
                "Tỷ lệ bệnh nha chu theo lứa tuổi và địa phương:\n"
                "- Tuổi 12: cả nước 95% (Hà Nội 84%, TP HCM 100%, Cao Bằng 88%).\n"
                "- Tuổi 15: cả nước 95,6% (Hà Nội 96%, TP HCM 96%, Cao Bằng 92%).\n"
                "- Tuổi 35–44: cả nước 99,26% (Hà Nội 92%, TP HCM 100%, Cao Bằng 100%)."
            ),
        ),
    ],
    "YHUE_CH12": [
        (
            r"(?m)^\*\*Bảng 12\.1: Điều tra cơ bản sức khỏe răng miệng quốc gia năm 1990-2000\*\*\s*\n+\| TUỔI \| SÂU RĂNG \| VIÊM NƯỚU \(LỢI\) \|\n\|[\s:| -]+\|\n\| 12 \| 57% \| 95% \|\n\| 15 \| 60% \| 95,6% \|\n\| 35-44 \| 72% \| 99,26% \|",
            (
                "Bảng 12.1: Điều tra cơ bản sức khỏe răng miệng quốc gia năm 1990–2000:\n"
                "- Tuổi 12: sâu răng 57%, viêm nướu (lợi) 95%.\n"
                "- Tuổi 15: sâu răng 60%, viêm nướu (lợi) 95,6%.\n"
                "- Tuổi 35–44: sâu răng 72%, viêm nướu (lợi) 99,26%."
            ),
        ),
        (
            r"(?m)^\| 0 - 2 Tuổi \| : 0,25 mg/ngày \|\n\| :--- \| :--- \|\n\| 3 Tuổi \| : 0,5 mg/ngày \|\n\| 4 Tuổi \| : 0,75 mg/ngày \|\n\| 5 - 6 Tuổi \| : 1 mg/ngày \|",
            (
                "- Trẻ 0–2 tuổi: 0,25 mg/ngày.\n"
                "- Trẻ 3 tuổi: 0,5 mg/ngày.\n"
                "- Trẻ 4 tuổi: 0,75 mg/ngày.\n"
                "- Trẻ 5–6 tuổi: 1 mg/ngày."
            ),
        ),
    ],
}


def parse_flat_blocks(md_text: str) -> list[dict[str, Any]]:
    """Parse Markdown into ordered atomic heading-blocks (joining mid-sentence PDF page breaks)."""
    blocks: list[dict[str, Any]] = []
    cur_page = None
    cur: dict[str, Any] | None = None

    for ln in md_text.splitlines():
        s = ln.strip()
        pm = re.match(r"^<!-- PDF_PAGE: (\d+) -->$", s)
        if pm:
            cur_page = int(pm.group(1))
            if cur is not None:
                cur["lines"].append(ln)
            continue
        hm = re.match(r"^(#{1,4})\s+(.+)$", s)
        if hm:
            lvl = len(hm.group(1))
            title = hm.group(2).strip()
            if lvl == 1:
                cur = {"key": "ROOT", "lvl": 1, "heading": title, "lines": [], "pages": {cur_page} if cur_page else set()}
                blocks.append(cur)
                continue
            num_m = re.match(r"^([IVX]+|\d+(?:\.\d+)*)\.?\s+", title)
            key = num_m.group(1) if num_m else title[:24]
            cur = {"key": key, "lvl": lvl, "heading": title, "lines": [], "pages": {cur_page} if cur_page else set()}
            blocks.append(cur)
        else:
            if cur is not None:
                if s and cur_page:
                    cur["pages"].add(cur_page)
                cur["lines"].append(ln)

    for blk in blocks:
        joined_lines, extra_pages = join_across_page_breaks(blk["lines"])
        blk["lines"] = joined_lines
        blk["pages"].update(extra_pages)
    return blocks


# Hand-crafted Parent grouping per YHUE chapter.
# Each tuple: (natural_parent_title, list_of_key_prefixes_or_exact_keys)
# Key matching rule: a block matches a spec item `p` if block["key"] == p or block["key"].startswith(p + ".")
# Order in the list determines priority (more specific specs placed before/separately so each block is claimed ONCE).
YHUE_PARENT_PLAN: dict[str, list[tuple[str, list[str]]]] = {
    "YHUE_CH01": [
        ("Chương 1: Các bộ răng gồm bộ răng sữa, bộ răng vĩnh viễn và bộ răng hỗn hợp", ["1"]),
        ("Chương 1: Cách gọi tên răng theo Liên đoàn Nha khoa Quốc tế (FDI)", ["2"]),
        ("Chương 1: Các phần của răng gồm thân răng và chân răng", ["3"]),
        ("Chương 1: Cấu trúc của răng gồm men răng, ngà răng và tủy răng", ["4"]),
        ("Chương 1: Phân biệt răng sữa và răng vĩnh viễn", ["5"]),
    ],
    "YHUE_CH02": [
        ("Chương 2: Các giai đoạn phát triển răng về phương diện hình thể", ["1_own", "1.1"]),
        ("Chương 2: Các giai đoạn phát triển răng về phương diện mô sinh học gồm khởi đầu, tăng sinh và biệt hóa mô học", ["1.2_own", "1.2.1", "1.2.2", "1.2.3"]),
        ("Chương 2: Các giai đoạn phát triển răng về phương diện mô sinh học gồm biệt hóa hình thể và lắng đọng chất căn bản", ["1.2.4", "1.2.5"]),
        ("Chương 2: Sự khác nhau về hình thể răng sữa và răng vĩnh viễn", ["2"]),
        ("Chương 2: Đại cương sự mọc răng và thời kỳ mọc, thay răng sữa", ["3_own", "3.1"]),
        ("Chương 2: Thời kỳ mọc và đặc điểm của răng vĩnh viễn", ["3.2"]),
        ("Chương 2: Các yếu tố ảnh hưởng đến sự mọc răng và biến chứng mọc răng", ["3.3", "3.4"]),
        ("Chương 2: Hình thái lâm sàng lệch lạc răng và hướng điều trị", ["4"]),
    ],
    "YHUE_CH03": [
        ("Chương 3: Định nghĩa và tổng quan dịch tễ học bệnh sâu răng", ["1", "2_own"]),
        ("Chương 3: Tỉ lệ bệnh sâu răng, chỉ số SMT và đặc điểm dịch tễ học", ["2.1", "2.2"]),
        ("Chương 3: Nguyên nhân tại chỗ gây sâu răng do tính nhạy cảm của răng và vai trò của vi khuẩn", ["3_own", "3.1_own", "3.1.1", "3.1.2"]),
        ("Chương 3: Nguyên nhân tại chỗ gây sâu răng do thực phẩm, thời gian và vai trò của nước bọt", ["3.1.3", "3.1.4", "3.1.5"]),
        ("Chương 3: Nguyên nhân tổng quát gây bệnh sâu răng", ["3.2"]),
        ("Chương 3: Sinh bệnh học bệnh sâu răng theo thuyết acid Miller và sơ đồ Keyes, White", ["4"]),
        ("Chương 3: Giải phẫu bệnh đại thể và vi thể của sâu men và sâu ngà", ["5"]),
        ("Chương 3: Hình thể lâm sàng, triệu chứng và chẩn đoán bệnh sâu răng", ["6", "7"]),
        ("Chương 3: Điều trị, tiến triển và biến chứng của bệnh sâu răng", ["8", "9"]),
        ("Chương 3: Các cấp dự phòng bệnh sâu răng", ["10"]),
    ],
    "YHUE_CH04": [
        ("Chương 4: Đại cương và nguyên nhân gây bệnh lý tủy răng", ["1_own", "1.1", "1.2"]),
        ("Chương 4: Hình thể lâm sàng và triệu chứng của viêm tủy hồi phục, viêm tủy không hồi phục và hoại tử tủy", ["1.3"]),
        ("Chương 4: Chẩn đoán, điều trị và tiến triển của bệnh lý tủy răng", ["1.4", "1.5", "1.6"]),
        ("Chương 4: Nguyên nhân và triệu chứng lâm sàng của bệnh lý viêm quanh chóp răng", ["2_own", "2.1", "2.2"]),
        ("Chương 4: Chẩn đoán, điều trị và tiến triển của bệnh lý viêm quanh chóp răng", ["2.3", "2.4", "2.5"]),
    ],
    "YHUE_CH05": [
        ("Chương 5: Định nghĩa và dịch tễ học bệnh nha chu", ["1", "2"]),
        ("Chương 5: Giải phẫu và chức năng của nướu răng trong mô nha chu", ["3_own", "3.1"]),
        ("Chương 5: Giải phẫu và chức năng của dây chằng nha chu", ["3.2"]),
        ("Chương 5: Giải phẫu và chức năng của ximăng gốc răng và xương ổ răng", ["3.3", "3.4"]),
        ("Chương 5: Nguyên nhân tại chỗ gây bệnh nha chu do mảng bám, cao răng và sang chấn khớp cắn", ["4_own", "4.1"]),
        ("Chương 5: Nguyên nhân toàn thân và các yếu tố nguy cơ gây bệnh nha chu", ["4.2"]),
        ("Chương 5: Sinh bệnh học của bệnh nha chu", ["5"]),
        ("Chương 5: Đặc điểm, triệu chứng lâm sàng và chẩn đoán của viêm nướu (Gingivitis)", ["6_own", "6.1"]),
        ("Chương 5: Đặc điểm, triệu chứng, túi nha chu, biến chứng và chẩn đoán của viêm nha chu phá hủy (Periodontitis)", ["6.2"]),
        ("Chương 5: Đặc điểm, triệu chứng và chẩn đoán của viêm nha chu ở lứa tuổi thanh niên hay suy nha chu (Periodontosis)", ["6.3"]),
        ("Chương 5: Kế hoạch điều trị và dự phòng bệnh nha chu", ["7", "8"]),
    ],
    "YHUE_CH06": [
        ("Chương 6: Đại cương về viêm nhiễm vùng miệng hàm mặt", ["1"]),
        ("Chương 6: Giải phẫu các vùng dễ bị viêm nhiễm miệng hàm mặt gồm vùng má, sàn miệng, vùng cắn và vùng mang tai", ["2"]),
        ("Chương 6: Nguyên nhân gây viêm nhiễm vùng miệng hàm mặt do răng, do điều trị và các nguyên nhân khác", ["3"]),
        ("Chương 6: Triệu chứng lâm sàng thể cấp tính và thể mạn tính của viêm nhiễm vùng miệng hàm mặt", ["4"]),
        ("Chương 6: Tiến triển và biến chứng của viêm nhiễm vùng miệng hàm mặt", ["5", "6"]),
        ("Chương 6: Lâm sàng và xử trí áp xe quanh chóp hay cuống răng", ["7_own", "7.1_own", "7.1.1"]),
        ("Chương 6: Lâm sàng và xử trí áp xe quanh thân răng khôn", ["7.1.2"]),
        ("Chương 6: Lâm sàng và xử trí áp xe tổ chức quanh răng", ["7.1.3"]),
        ("Chương 6: Lâm sàng, tiến triển và xử trí áp xe má do răng", ["7.1.4"]),
        ("Chương 6: Lâm sàng và xử trí áp xe môi trên, môi dưới và vùng cằm", ["7.1.5"]),
        ("Chương 6: Lâm sàng và xử trí áp xe vòm miệng", ["7.1.6"]),
        ("Chương 6: Bệnh sinh, lâm sàng và xử trí áp xe vùng sàn miệng hay viêm tấy sàn miệng Ludwig", ["7.1.7"]),
        ("Chương 6: Bệnh sinh, lâm sàng và xử trí áp xe vùng cơ cắn", ["7.2_own", "7.2.1"]),
        ("Chương 6: Bệnh sinh, lâm sàng và chẩn đoán phân biệt áp xe vùng mang tai", ["7.2.2"]),
        ("Chương 6: Khái niệm và đặc điểm của viêm mô tế bào tỏa lan hay phlegmon tỏa lan", ["7.2.3"]),
        ("Chương 6: Chẩn đoán và nguyên tắc khám, điều trị viêm mô tế bào do răng", ["8", "9_own", "9.1", "9.2"]),
        ("Chương 6: Nguyên tắc điều trị chung, xử trí nhổ răng và bảo tồn răng trong viêm nhiễm vùng miệng hàm mặt", ["9.3", "9.4", "9.5"]),
        ("Chương 6: Điều trị theo giai đoạn lâm sàng và dự phòng viêm mô tế bào hàm mặt", ["10", "11"]),
    ],
    "YHUE_CH07": [
        ("Chương 7: Đại cương chấn thương hàm mặt", ["1"]),
        ("Chương 7: Đặc điểm, phân loại và yếu tố tiên lượng của chấn thương phần mềm vùng hàm mặt", ["2_own", "2.1", "2.2", "2.3"]),
        ("Chương 7: Nguyên tắc điều trị, sơ cứu và đóng vết thương thì đầu trong chấn thương phần mềm vùng hàm mặt", ["2.4", "2.5", "2.6"]),
        ("Chương 7: Đặc điểm và phân loại gãy dọc và gãy ngang Le Fort của xương hàm trên", ["3_own", "3.1", "3.2"]),
        ("Chương 7: Lâm sàng và chẩn đoán gãy xương hàm trên theo phân loại Le Fort I, II và III", ["3.3", "3.4"]),
        ("Chương 7: Điều trị gãy xương hàm trên", ["3.5"]),
        ("Chương 7: Đặc điểm và phân loại gãy xương hàm dưới", ["4_own", "4.1", "4.2"]),
        ("Chương 7: Lâm sàng gãy xương hàm dưới vùng cằm, cành ngang và góc hàm", ["4.3_own", "4.3.1", "4.3.2", "4.3.3"]),
        ("Chương 7: Lâm sàng gãy xương hàm dưới vùng cành lên, lồi cầu và chẩn đoán", ["4.3.4", "4.3.5", "4.4"]),
        ("Chương 7: Điều trị gãy xương hàm dưới", ["4.5"]),
    ],
    "YHUE_CH08": [
        ("Chương 8: Dịch tễ học và bào thai học dị tật bẩm sinh hàm mặt", ["I", "2_own", "2.1"]),
        ("Chương 8: Cơ chế bệnh sinh dị tật khe hở môi và vòm miệng", ["2.2"]),
        ("Chương 8: Nguyên nhân ngoại lai và nội tại gây dị tật bẩm sinh hàm mặt", ["2.3"]),
        ("Chương 8: Lâm sàng, phân loại và chẩn đoán các loại khe hở bẩm sinh vùng hàm mặt", ["3"]),
        ("Chương 8: Điều trị khe hở môi và vòm miệng", ["4"]),
        ("Chương 8: Các cấp dự phòng dị tật bẩm sinh hàm mặt", ["5"]),
    ],
    "YHUE_CH09": [
        ("Chương 9: Đại cương khối u lành tính vùng miệng hàm mặt và u máu", ["1", "2_own", "2.1"]),
        ("Chương 9: U bạch mạch và u xương vùng miệng hàm mặt", ["2.2", "2.3"]),
        ("Chương 9: Lâm sàng, chẩn đoán và điều trị u lợi răng (Epulis)", ["2.4"]),
        ("Chương 9: Lâm sàng, giải phẫu bệnh và điều trị u liên bào men vùng hàm mặt", ["2.5"]),
        ("Chương 9: Lâm sàng và điều trị u hỗn hợp tuyến nước bọt", ["2.6"]),
    ],
    "YHUE_CH10": [
        ("Chương 10: Đại cương, dịch tễ học và nguyên nhân gây ung thư niêm mạc miệng", ["1", "2", "3"]),
        ("Chương 10: Triệu chứng lâm sàng giai đoạn sớm, giai đoạn muộn và di căn hạch của ung thư niêm mạc miệng", ["4_own", "4.1", "4.2"]),
        ("Chương 10: Triệu chứng cận lâm sàng và chẩn đoán ung thư niêm mạc miệng", ["4.3", "5"]),
        ("Chương 10: Các phương pháp điều trị và tiên lượng ung thư niêm mạc miệng", ["6", "7"]),
    ],
    "YHUE_CH11": [
        ("Chương 11: Đại cương và định nghĩa chăm sóc răng miệng ban đầu", ["ROOT", "1"]),
        ("Chương 11: Nguyên tắc của chăm sóc răng miệng ban đầu", ["2"]),
        ("Chương 11: Nội dung chăm sóc răng miệng ban đầu và triển khai tại Việt Nam", ["3"]),
        ("Chương 11: Các hình thức tổ chức chương trình chăm sóc răng miệng ban đầu về nha học đường, nha chu và ung thư miệng", ["4"]),
        ("Chương 11: Điều hành chương trình chăm sóc răng miệng ban đầu", ["5"]),
    ],
    "YHUE_CH12": [
        ("Chương 12: Đặt vấn đề và tình hình dịch tễ bệnh răng miệng tại Việt Nam", ["1"]),
        ("Chương 12: Định nghĩa và mục tiêu của giáo dục sức khỏe răng miệng", ["2_own", "2.1_own", "2.1.1", "2.1.2"]),
        ("Chương 12: Nội dung giáo dục sức khỏe răng miệng về kiến thức cơ bản và vệ sinh răng miệng đúng cách", ["2.1.3_own"]),
        ("Chương 12: Giáo dục dinh dưỡng và phòng tránh thói quen xấu gây bệnh răng miệng", ["2.1.3.3", "2.1.3.4"]),
        ("Chương 12: Sử dụng Fluor để tăng sức đề kháng của răng", ["2.2_own", "2.2.1"]),
        ("Chương 12: Trám bít hố rãnh, kiểm soát mảng bám và khám răng định kỳ", ["2.2.2", "2.3", "2.4"]),
    ],
    "YHUE_CH13": [
        ("Chương 13: Mối liên quan giữa răng miệng với các bệnh nhiễm trùng và nhiễm độc", ["1", "2_own", "2.1", "2.2"]),
        ("Chương 13: Mối liên quan giữa răng miệng với tình trạng thiếu hoặc thừa các vitamin C, A, D, B, K cùng canxi và fluor", ["2.3", "2.4"]),
        ("Chương 13: Mối liên quan giữa răng miệng và các bệnh nội tiết tuyến giáp, cận giáp, tuyến yên, sinh dục, tụy và thượng thận", ["2.5"]),
        ("Chương 13: Mối liên quan giữa răng miệng với bệnh về máu, bệnh tim, tai mũi họng, tiêu hóa và mắt", ["2.6", "2.7", "2.8", "2.9", "2.10"]),
    ],
}


def matches_spec(block_key: str, spec: str) -> bool:
    if spec.endswith("_own"):
        return block_key == spec[:-4]
    if spec == "ROOT":
        return block_key == "ROOT"
    return block_key == spec or block_key.startswith(spec + ".")


def format_block_text(block: dict[str, Any], include_heading: bool = True) -> str:
    body = "\n".join(block["lines"]).strip()
    if block["key"] == "ROOT":
        return body
    if not include_heading:
        return body
    h = block["heading"].strip()
    if body:
        return f"{h}\n{body}"
    return h


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    encoder = LocalE5Embeddings(batch_size=32, threads=6, device="cpu")
    all_parents: list[dict[str, Any]] = []

    for ch_id, plan in YHUE_PARENT_PLAN.items():
        md_path = YHUE_DIR / f"{ch_id}.md"
        txt = md_path.read_text(encoding="utf-8")

        # 1. Convert Markdown tables to natural Vietnamese prose
        for rx, repl in TABLE_PROSE_MAP.get(ch_id, []):
            txt, n = re.subn(rx, repl, txt)
            if n == 0:
                raise ValueError(f"{ch_id}: table regex did not match: {rx[:60]}")
        # Assert zero pipe tables remain
        if re.search(r"(?m)^\|.+\|$", txt):
            leftover = re.findall(r"(?m)^\|.+\|$", txt)[:3]
            raise ValueError(f"{ch_id}: leftover pipe table rows: {leftover}")

        blocks = parse_flat_blocks(txt)
        claimed = [False] * len(blocks)

        for p_idx, (natural_title, specs) in enumerate(plan, 1):
            matched_indices = []
            for bi, blk in enumerate(blocks):
                if claimed[bi]:
                    continue
                if any(matches_spec(blk["key"], sp) for sp in specs):
                    matched_indices.append(bi)
                    claimed[bi] = True

            if not matched_indices:
                raise ValueError(f"{ch_id} parent #{p_idx} ({natural_title}) matched 0 blocks!")
            # Enforce strict contiguity (no jumping across intervening blocks)
            expected_span = list(range(matched_indices[0], matched_indices[-1] + 1))
            if matched_indices != expected_span:
                raise ValueError(
                    f"{ch_id} parent #{p_idx} ({natural_title}) is NON-CONTIGUOUS: {matched_indices} vs {expected_span}"
                )

            # Render clean parent body (preserve sub-headings naturally inside the parent, drop redundant top heading if single block)
            parts: list[str] = []
            pages: set[int] = set()
            keys_included: list[str] = []
            single_block = len(matched_indices) == 1
            for bi in matched_indices:
                blk = blocks[bi]
                pages.update(blk["pages"])
                keys_included.append(blk["key"])
                # Include sub-heading unless it's ROOT or it's the sole block whose body already stands clearly under Line 1 title
                inc_h = not (blk["key"] == "ROOT" or (single_block and blk["lvl"] == 2 and any(l.strip() for l in blk["lines"])))
                frag = format_block_text(blk, include_heading=inc_h).strip()
                if frag:
                    parts.append(frag)

            body = finalize_parent_body("\n\n".join(parts))
            full_text = f"{natural_title}\n{body}"
            tok_len = encoder.token_lengths(["passage: " + full_text])[0]

            all_parents.append(
                {
                    "parent_id": f"{ch_id}:p{p_idx:02d}",
                    "book": "YHUE",
                    "book_title": "Giáo trình Răng Hàm Mặt (ĐH Y Dược Huế)",
                    "chapter_id": ch_id,
                    "title": natural_title,
                    "source_keys": keys_included,
                    "pages": sorted(pages),
                    "chars": len(full_text),
                    "e5_tokens": int(tok_len),
                    "content": full_text,
                }
            )

        # Verify ZERO unclaimed non-empty blocks in this chapter!
        unclaimed = []
        for bi, blk in enumerate(blocks):
            if not claimed[bi]:
                body = "\n".join(blk["lines"]).strip()
                if blk["key"] != "ROOT" or body:
                    unclaimed.append((blk["key"], blk["heading"], len(body)))
        if unclaimed:
            raise ValueError(f"{ch_id}: UNCLAIMED blocks: {unclaimed}")

    out_jsonl = OUT_DIR / "parents.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in all_parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    toks = sorted(p["e5_tokens"] for p in all_parents)
    n = len(toks)
    print(f"YHUE Parents built: {n} parents | ZERO dropped blocks | ZERO pipe tables remaining")
    print(
        f"E5 token stats: min={toks[0]} | p25={toks[n//4]} | med={toks[n//2]} | "
        f"p75={toks[int(n*0.75)]} | p90={toks[int(n*0.9)]} | max={toks[-1]}"
    )
    over_1000 = [p for p in all_parents if p["e5_tokens"] > 1000]
    under_120 = [p for p in all_parents if p["e5_tokens"] < 120]
    print(f"Parents > 1000 E5 tokens: {len(over_1000)}")
    for p in over_1000:
        print(f"  [>1000] {p['parent_id']} ({p['e5_tokens']} tok): {p['title']}")
    print(f"Parents < 120 E5 tokens: {len(under_120)}")
    for p in under_120:
        print(f"  [<120]  {p['parent_id']} ({p['e5_tokens']} tok): {p['title']}")


if __name__ == "__main__":
    main()
