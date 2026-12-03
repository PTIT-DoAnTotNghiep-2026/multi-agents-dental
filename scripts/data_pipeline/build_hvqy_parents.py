"""Dedicated, hand-crafted Parent-Unit Builder for HVQY (Giáo trình Răng Hàm Mặt - Học viện Quân Y).

Design tailored specifically to HVQY's 17 clinical lessons (B01..B05, B07..B18):
  - Converts all 3 Markdown tables (B02 tooth eruption schedule, B04 probing depth table,
    B17 5-visit RPD schedule) into natural Vietnamese bullet prose with 100% fidelity.
  - Cleanly sub-splits the 3 oversized single-heading blocks (>1,000 E5 tokens) at verbatim
    natural sub-topics without inventing fake section numbers:
      * HVQY_B02 3.1.5 -> Lợi & nối lợi-răng | Dây chằng quanh răng & xương ổ răng
      * HVQY_B05 8.2   -> Mở rộng lỗ sâu & nạo ngà mủn | Phân loại lỗ hàn Black & tạo lỗ hàn
      * HVQY_B07 2.1.1 -> U hạt vùng cuống răng (granuloma) | Nang cuống răng (apical cyst)
  - Isolates distinct diseases/procedures cleanly (e.g., B07 periapical diseases, B12 6 infectious
    mucosal diseases, B09 avulsion vs primary tooth trauma, B16 fixed/removable prosthodontics).
  - Uses natural Vietnamese Line-1 titles (`Bài X: <khía cạnh> của <tên bệnh/chủ đề>`, no `X - Y`).
  - Enforces strict contiguity, ZERO dropped clinical blocks, ZERO leftover pipe tables.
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

HVQY_DIR = REPO / "data/processed/internal_books_clean_md/HVQY"
OUT_DIR = REPO / "data/processed/internal_v4_staging/HVQY"

# Natural prose replacements for all 3 Markdown tables in HVQY (100% fidelity to original numbers)
TABLE_PROSE_MAP: dict[str, list[tuple[str, str]]] = {
    "HVQY_B02": [
        (
            r"(?m)^## THỜI GIAN MỌC RĂNG:\s*\n+(?:<!-- PDF_PAGE: \d+ -->\s*\n+)*\| \| \| \|\n\|[\s:| -]+\|\n[\s\S]*?\| RĂNG SỐ 8 HÀM DƯỚI \| KHÔNG CÓ Ở TRẺ \| 17 – 21 \|",
            (
                "Bảng thời gian mọc răng sữa (tính theo tháng) và răng vĩnh viễn (tính theo tuổi):\n"
                "- Răng cửa giữa hàm trên: răng sữa mọc lúc 7 tháng, răng vĩnh viễn mọc lúc 7–8 tuổi.\n"
                "- Răng cửa giữa hàm dưới: răng sữa mọc lúc 6 tháng, răng vĩnh viễn mọc lúc 6–7 tuổi.\n"
                "- Răng cửa bên hàm dưới: răng sữa mọc lúc 8 tháng, răng vĩnh viễn mọc lúc 8–9 tuổi.\n"
                "- Răng cửa bên hàm trên: răng sữa mọc lúc 7 tháng, răng vĩnh viễn mọc lúc 7–8 tuổi.\n"
                "- Răng nanh hàm trên: răng sữa mọc lúc 16–20 tháng, răng vĩnh viễn mọc lúc 11–12 tuổi.\n"
                "- Răng nanh hàm dưới: răng sữa mọc lúc 16–20 tháng, răng vĩnh viễn mọc lúc 9–10 tuổi.\n"
                "- Răng hàm thứ nhất hàm trên: răng sữa mọc lúc 12–16 tháng, răng vĩnh viễn mọc lúc 10–11 tuổi.\n"
                "- Răng hàm thứ nhất hàm dưới: răng sữa mọc lúc 12–16 tháng, răng vĩnh viễn mọc lúc 10–12 tuổi.\n"
                "- Răng hàm thứ hai hàm trên: răng sữa mọc lúc 20–30 tháng, răng vĩnh viễn mọc lúc 10–12 tuổi.\n"
                "- Răng hàm thứ hai hàm dưới: răng sữa mọc lúc 20–30 tháng, răng vĩnh viễn mọc lúc 10–12 tuổi.\n"
                "- Răng số 6 hàm trên: không có ở trẻ (không có răng sữa), răng vĩnh viễn mọc lúc 6–7 tuổi.\n"
                "- Răng số 6 hàm dưới: không có ở trẻ (không có răng sữa), răng vĩnh viễn mọc lúc 6–7 tuổi.\n"
                "- Răng số 7 hàm trên: không có ở trẻ (không có răng sữa), răng vĩnh viễn mọc lúc 12–13 tuổi.\n"
                "- Răng số 7 hàm dưới: không có ở trẻ (không có răng sữa), răng vĩnh viễn mọc lúc 11–13 tuổi.\n"
                "- Răng số 8 hàm trên: không có ở trẻ (không có răng sữa), răng vĩnh viễn mọc lúc 17–21 tuổi.\n"
                "- Răng số 8 hàm dưới: không có ở trẻ (không có răng sữa), răng vĩnh viễn mọc lúc 17–21 tuổi."
            ),
        ),
    ],
    "HVQY_B04": [
        (
            r"(?m)^\| Tình trạng \| Tiêu xương \| Độ sâu thăm dò \| Biểu mô kết nối \| Chảy máu \|\n\|[\s:| -]+\|\n[\s\S]*?\| Viêm quanh răng \| Vừa \|[^\n]+\|",
            (
                "Phân loại độ sâu thăm dò trong viêm lợi và viêm quanh răng:\n"
                "- Lợi bình thường: không tiêu xương; độ sâu thăm dò 0,5–2 mm; chưa qua biểu mô kết nối; không chảy máu.\n"
                "- Lợi viêm (chưa có viêm quanh răng): không tiêu xương; độ sâu thăm dò 1–2 mm; chưa qua biểu mô kết nối, có mô liên kết viêm; chảy máu nhẹ.\n"
                "- Viêm quanh răng giai đoạn sớm: tiêu xương 1,5 mm; độ sâu thăm dò 2–3 mm; qua biểu mô kết nối và vào mô liên kết viêm; chảy máu vừa.\n"
                "- Viêm quanh răng mức độ vừa: có túi trong xương; độ sâu thăm dò 5–6 mm; qua biểu mô kết nối vào mô liên kết, chạm vào đáy xương tiêu; chỉ chảy máu nhiều khi có viêm lợi loét hoại tử cấp."
            ),
        ),
    ],
    "HVQY_B17": [
        (
            r"(?m)^\| Lần hẹn \| Công việc lâm sàng \| Công việc labo \|\n\|[\s:| -]+\|\n[\s\S]*?\| Lần 5 \|[^\n]+\|",
            (
                "Quy trình các lần hẹn lâm sàng và labo khi làm hàm khung:\n"
                "- Lần 1: Lâm sàng gồm khám bệnh nhân, làm bệnh án, cho làm các xét nghiệm cần thiết (X-quang, huyết học...), lấy mẫu 2 hàm để nghiên cứu, điều trị tiền phục hình. Labo thực hiện đổ mẫu.\n"
                "- Lần 2: Lâm sàng gồm nghiên cứu mẫu trên song song kế, phác họa sơ khởi khung hàm giả, mài ổ tựa mặt nhai, lấy mẫu 2 hàm để đúc khung, phác họa khung hàm giả lần cuối. Labo thực hiện đổ mẫu làm việc, đắp vùng lẹm, lấy lại mẫu bằng agar, đổ mẫu làm việc bằng bột bao đúc, thiết kế khung, móc và đúc trên mẫu.\n"
                "- Lần 3: Lâm sàng gồm thử khung sườn và xác định khớp cắn trung tâm trên miệng. Labo thực hiện làm gối sáp trên yên khung và lên răng trên càng nhai.\n"
                "- Lần 4: Lâm sàng thực hiện thử răng. Labo thực hiện vào múp, ép nhựa, làm nguội và thử lại răng trên càng nhai.\n"
                "- Lần 5: Lâm sàng gồm lắp hàm, chỉnh khớp, sửa chữa các chỗ gây đau và dặn dò bệnh nhân."
            ),
        ),
    ],
}

# Verbatim sub-splits for the 3 oversized (>1,000 E5 tokens) single blocks.
# Each entry maps (lesson_id, block_key) -> (split_marker_regex, key_a, key_b).
# The split marker line stays intact as the first line of part B (zero altered book text).
SUBSPLIT_RULES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("HVQY_B02", "3.1.5"): (r"^\+ Dây chằng quanh răng:", "3.1.5a", "3.1.5b"),
    ("HVQY_B05", "8.2"): (r"^\+ Tạo lỗ hàn:", "8.2a", "8.2b"),
    ("HVQY_B07", "2.1.1"): (r"^\+ Nang cuống răng \(apical cyst\):", "2.1.1a", "2.1.1b"),
}


def parse_flat_blocks(lesson_id: str, md_text: str) -> list[dict[str, Any]]:
    """Parse Markdown into ordered atomic heading-blocks (with optional verbatim sub-splits)."""
    raw_blocks: list[dict[str, Any]] = []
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
                raw_blocks.append(cur)
                continue
            num_m = re.match(r"^(\d+(?:\.\d+)*)\.?\s+", title)
            key = num_m.group(1) if num_m else title[:24]
            cur = {"key": key, "lvl": lvl, "heading": title, "lines": [], "pages": {cur_page} if cur_page else set()}
            raw_blocks.append(cur)
        else:
            if cur is not None:
                if s and cur_page:
                    cur["pages"].add(cur_page)
                cur["lines"].append(ln)

    # Apply verbatim sub-splits and strip page comments from lines while tracking exact pages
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
            lines_a, pages_a = join_across_page_breaks(blk["lines"][:split_idx])
            lines_b, pages_b = join_across_page_breaks(blk["lines"][split_idx:])
            if init_p and not pages_a:
                pages_a.add(init_p)
            if not pages_b and pages_a:
                pages_b.add(max(pages_a))
            elif init_p and not pages_b:
                pages_b.add(init_p)
            blocks.append({"key": key_a, "lvl": blk["lvl"], "heading": blk["heading"], "lines": lines_a, "pages": pages_a})
            blocks.append({"key": key_b, "lvl": blk["lvl"], "heading": "", "lines": lines_b, "pages": pages_b})
        else:
            joined_lines, extra_pages = join_across_page_breaks(blk["lines"])
            blk["lines"] = joined_lines
            blk["pages"].update(extra_pages)
            blocks.append(blk)

    return blocks


# Hand-crafted Parent Plan per HVQY lesson (100% natural Vietnamese Line-1 titles, strictly contiguous)
HVQY_PARENT_PLAN: dict[str, list[tuple[str, list[str]]]] = {
    "HVQY_B01": [
        ("Bài 1: Giới thiệu ghế chữa răng trong khám và điều trị răng hàm mặt", ["ROOT", "1_own", "1.1"]),
        ("Bài 1: Giới thiệu máy chữa răng đơn giản và máy chữa răng tổng hợp", ["1.2"]),
        ("Bài 1: Dụng cụ khám và dụng cụ điều trị bệnh răng miệng", ["1.3"]),
        ("Bài 1: Thuốc điều trị răng và các loại dụng cụ mài, khoan răng", ["1.4", "1.5"]),
        ("Bài 1: Vị trí vùng răng hàm mặt và khai thác bệnh sử khi khám", ["2_own", "2.1", "2.2_own", "2.2.1"]),
        ("Bài 1: Quy trình khám xét khách quan vùng răng hàm mặt và kết luận", ["2.2.2", "3"]),
    ],
    "HVQY_B02": [
        ("Bài 2: Lịch sử phát triển của chuyên ngành răng hàm mặt", ["1"]),
        ("Bài 2: Ảnh hưởng gần do bệnh răng miệng gồm viêm mô bào vùng mặt và viêm xoang hàm do răng", ["2_own", "2.1"]),
        ("Bài 2: Ảnh hưởng xa do bệnh răng miệng gồm nuốt phải mủ, nhiễm trùng huyết và nhiễm trùng ổ", ["2.2"]),
        ("Bài 2: Ảnh hưởng của bệnh viêm nhiễm, thiếu vitamin và bệnh máu ác tính đến vùng răng hàm mặt", ["2.3_own", "2.3.1", "2.3.2", "2.3.3"]),
        ("Bài 2: Ảnh hưởng của bệnh do nấm, bệnh ngoài da và bệnh nội tiết đến vùng răng hàm mặt", ["2.3.4", "2.3.5", "2.3.6"]),
        ("Bài 2: Cấu tạo giải phẫu của men răng, xương răng và ngà răng", ["3_own", "3.1_own", "3.1.1", "3.1.2", "3.1.3"]),
        ("Bài 2: Cấu tạo giải phẫu và tổ chức học của tủy răng", ["3.1.4"]),
        ("Bài 2: Cấu tạo của lợi và tổ chức nối lợi răng trong mô quanh răng", ["3.1.5a"]),
        ("Bài 2: Cấu tạo của dây chằng quanh răng và xương ổ răng", ["3.1.5b"]),
        ("Bài 2: Thời gian mọc, thay răng sữa, răng vĩnh viễn và các yếu tố cần thiết khi thay răng", ["3.2"]),
    ],
    "HVQY_B03": [
        ("Bài 3: Đại cương sự hình thành, phát triển mầm răng và nguyên mầm răng", ["ROOT", "1_own", "1.1"]),
        ("Bài 3: Các giai đoạn nụ, chỏm và chuông trong quá trình hình thành mầm răng", ["1.2_own", "1.2.1"]),
        ("Bài 3: Cấu tạo của mầm răng từ giai đoạn chuông", ["1.2.2"]),
        ("Bài 3: Số phận của lá răng và ứng dụng lâm sàng trong mô phôi răng miệng", ["1.3", "1.4"]),
        ("Bài 3: Vai trò cảm ứng qua lại của nhú răng và cơ quan men răng trong xác định hình thái răng", ["2_own", "2.1"]),
        ("Bài 3: Sự hình thành nguyên bào men, nguyên bào ngà và giai đoạn chế tiết ngà men đầu tiên", ["2.2"]),
        ("Bài 3: Sự thành lập bao biểu mô chân răng Hertwig và vai trò hướng dẫn hình thành chân răng", ["2.3"]),
        ("Bài 3: Sự thành lập tủy răng và những chú ý lâm sàng về hình thành mô răng", ["2.4", "2.5"]),
        ("Bài 3: Cấu tạo bao răng và sự hình thành xê măng chân răng", ["3_own", "3.1", "3.2"]),
        ("Bài 3: Sự hình thành dây chằng quanh răng và xương ổ răng", ["3.3", "3.4"]),
        ("Bài 3: Định nghĩa, các giai đoạn mọc răng và giai đoạn di chuyển trước mọc", ["4_own", "4.1", "4.2"]),
        ("Bài 3: Diễn biến quá trình mọc răng và những thay đổi mô học ở giai đoạn tiền chức năng", ["4.3_own", "4.3.1", "4.3.2"]),
        ("Bài 3: Các thuyết giải thích cơ chế mọc răng và giai đoạn di chuyển chức năng sau mọc", ["4.3.3", "4.4"]),
        ("Bài 3: Quá trình rụng răng sữa và những chú ý lâm sàng khi mọc, thay răng", ["4.5", "4.6"]),
    ],
    "HVQY_B04": [
        ("Bài 4: Quá trình hình thành răng và các rối loạn phát triển mô răng trong lâm sàng", ["1_own", "1.1"]),
        ("Bài 4: Những thay đổi ở men răng và ngà răng theo tuổi", ["1.2"]),
        ("Bài 4: Nguyên nhân và phân loại đổi màu răng trong quá trình hình thành và sau khi mọc", ["1.3"]),
        ("Bài 4: Những thay đổi hóa học ở bề mặt men răng và ứng dụng trong phòng sâu răng, kỹ thuật dán", ["1.4"]),
        ("Bài 4: Nguyên tắc sửa soạn men ngà răng và vấn đề kích thích tủy khi mài răng", ["1.5", "1.6"]),
        ("Bài 4: Các ứng dụng lâm sàng khác của mô răng liên quan đến xê măng, cứng khớp, gãy chân răng và pháp y", ["1.7"]),
        ("Bài 4: Ứng dụng lâm sàng về dịch chuyển răng trong viêm quanh răng, mất răng và chỉnh hình", ["2_own", "2.1"]),
        ("Bài 4: Nguyên tắc và điều kiện thành công của tái cấy ghép và cấy chuyển răng", ["2.2"]),
        ("Bài 4: Ảnh hưởng của điều trị nội nha đến mô quanh răng vùng chóp và kỹ thuật đóng chóp răng", ["2.3"]),
        ("Bài 4: Phân loại độ sâu thăm dò túi lợi trong viêm lợi, viêm quanh răng và các yếu tố ảnh hưởng", ["2.4"]),
        ("Bài 4: Ứng dụng lâm sàng khi đánh bóng thổi hơi, gây tê dây chằng và đặt vị trí bờ cổ răng miếng hàn, chụp răng", ["2.5"]),
        ("Bài 4: Cơ sở sinh học của sự di chuyển răng, hiện tượng di gần và trồi mặt nhai", ["3_own", "3.1", "3.2"]),
        ("Bài 4: Các kiểu di chuyển răng và hiện tượng tiêu chân răng trong chỉnh hình", ["3.3"]),
    ],
    "HVQY_B05": [
        ("Bài 5: Đại cương về bệnh sâu răng", ["ROOT"]),
        ("Bài 5: Đặc điểm tổ chức học của men răng, ngà răng và xương răng", ["1"]),
        ("Bài 5: Giải phẫu bệnh của sâu men, sâu ngà cấp, sâu ngà mãn tính và sâu xương răng", ["2"]),
        ("Bài 5: Cấu tạo và vai trò của mảng bám răng trong bệnh sâu răng", ["3"]),
        ("Bài 5: Phân loại lỗ sâu S1, S2, S3 và các chỉ số đánh giá sâu răng DMF và SHN", ["4"]),
        ("Bài 5: Bệnh căn và các nguyên nhân tại chỗ, toàn thân gây bệnh sâu răng", ["5_own"]),
        ("Bài 5: Các thuyết sinh bệnh học sâu răng của Miller, Gottlieb, thuyết phức vòng càng và Rheinwald", ["5.1", "5.2", "5.3", "5.4"]),
        ("Bài 5: Vai trò của yếu tố pH và tổng kết bệnh sinh sâu răng", ["5.5"]),
        ("Bài 5: Triệu chứng lâm sàng của sâu men, sâu ngà và sâu xương răng", ["6"]),
        ("Bài 5: Chẩn đoán xác định và chẩn đoán phân biệt bệnh sâu răng", ["7"]),
        ("Bài 5: Nguyên tắc điều trị bệnh sâu răng và điều trị sâu men", ["8_own", "8.1"]),
        ("Bài 5: Kỹ thuật mở rộng lỗ sâu và nạo ngà mủn trong điều trị sâu ngà", ["8.2a"]),
        ("Bài 5: Phân loại lỗ hàn Black và nguyên tắc tạo lỗ hàn trong điều trị sâu ngà", ["8.2b"]),
        ("Bài 5: Yêu cầu, vật liệu hàn bịt tạm thời và sát khuẩn lỗ hàn trong điều trị sâu răng", ["9", "10"]),
        ("Bài 5: Nguyên nhân, cơ chế và biện pháp chống buốt khi mài răng", ["11"]),
        ("Bài 5: Các biến chứng sau khi điều trị sâu răng gồm hở tủy, hoại tử tủy, ê buốt, viêm lợi và viêm quanh cuống", ["12"]),
        ("Bài 5: Biện pháp dự phòng bệnh sâu răng về ăn uống, vệ sinh răng miệng và khám định kỳ", ["13"]),
    ],
    "HVQY_B07": [
        ("Bài 7: Đại cương và phân loại các thể lâm sàng của bệnh vùng cuống răng", ["1", "2_own"]),
        ("Bài 7: Đặc điểm, hình ảnh X-quang và tiến triển của u hạt vùng cuống răng (granuloma)", ["2.1_own", "2.1.1a"]),
        ("Bài 7: Cấu tạo, tiến triển, lâm sàng và hình ảnh X-quang của nang cuống răng (apical cyst)", ["2.1.1b"]),
        ("Bài 7: Triệu chứng lâm sàng, hình ảnh X-quang và biểu hiện toàn thân của viêm quanh cuống răng mãn tính", ["2.1.2"]),
        ("Bài 7: Nguyên nhân, triệu chứng lâm sàng và dấu hiệu X-quang của viêm quanh cuống răng cấp tính", ["2.1.3"]),
        ("Bài 7: Chẩn đoán xác định và chẩn đoán phân biệt bệnh lý quanh cuống răng", ["2.1.4", "2.1.5"]),
        ("Bài 7: Nguyên tắc và các phương pháp điều trị bệnh viêm quanh cuống răng", ["2.1.6"]),
    ],
    "HVQY_B08": [
        ("Bài 8: Giải phẫu và sinh lý các thành phần vùng quanh răng gồm lợi, dây chằng quanh răng, xương răng và xương ổ răng", ["1"]),
        ("Bài 8: Bệnh căn, bệnh sinh và các hệ thống phân loại cũ và AAP 1986 của bệnh viêm quanh răng", ["2", "3"]),
        ("Bài 8: Triệu chứng lâm sàng và cận lâm sàng trên X-quang và xét nghiệm vi trùng học của bệnh viêm quanh răng", ["4", "5"]),
        ("Bài 8: Nguyên tắc điều trị và điều trị bảo tồn bệnh viêm quanh răng", ["6_own", "6.1"]),
        ("Bài 8: Điều trị bằng phẫu thuật, điều trị bổ sung và duy trì trong bệnh viêm quanh răng", ["6.2"]),
    ],
    "HVQY_B09": [
        ("Bài 9: Đại cương, nguyên nhân và nguyên tắc thăm khám chấn thương răng", ["1"]),
        ("Bài 9: Nguyên nhân, chẩn đoán và xử trí chấn thương răng còn nguyên vẹn thân và chân răng", ["2"]),
        ("Bài 9: Xử trí gãy thân răng không hở tủy, gãy thân răng có hở tủy và gãy cổ răng", ["3", "4"]),
        ("Bài 9: Đặc điểm và xử trí các dạng gãy ngang, gãy dọc và gãy chéo chân răng", ["5"]),
        ("Bài 9: Các thể lâm sàng và nguyên tắc xử trí chấn thương di lệch răng", ["6"]),
        ("Bài 9: Xử trí chấn thương bật răng ra ngoài ổ răng", ["7"]),
        ("Bài 9: Xử trí chấn thương răng sữa", ["8"]),
    ],
    "HVQY_B10": [
        ("Bài 10: Đại cương bệnh thần kinh vùng răng hàm mặt và giải phẫu dây thần kinh V", ["ROOT", "1", "2_own", "2.1"]),
        ("Bài 10: Triệu chứng và biểu hiện tổn thương dây thần kinh V", ["2.2"]),
        ("Bài 10: Giải phẫu và triệu chứng liệt mặt do tổn thương dây thần kinh VII", ["3"]),
        ("Bài 10: Giải phẫu và triệu chứng tổn thương dây thần kinh lưỡi hầu IX", ["4"]),
        ("Bài 10: Giải phẫu và triệu chứng tổn thương dây thần kinh phế vị X và dây thần kinh hạ thiệt XII", ["5", "6"]),
        ("Bài 10: Lâm sàng và điều trị đau vô căn vùng hàm mặt gồm đau dây thần kinh V Trousseau và dây IX", ["7_own", "7.1"]),
        ("Bài 10: Nguyên nhân và điều trị đau triệu chứng vùng hàm mặt do răng, không do răng và tổn thương thần kinh", ["7.2"]),
        ("Bài 10: Lâm sàng, nguyên nhân và điều trị đau dây thần kinh giao cảm và đau ám ảnh vùng hàm mặt", ["7.3", "7.4"]),
    ],
    "HVQY_B11": [
        ("Bài 11: Bệnh căn, giải phẫu bệnh, lâm sàng và điều trị tiêu thân răng", ["1"]),
        ("Bài 11: Răng bị ăn mòn do nghề nghiệp, thuốc, thức ăn và cách điều trị, dự phòng", ["2"]),
        ("Bài 11: Giải phẫu bệnh, lâm sàng, chẩn đoán và điều trị sún răng", ["3"]),
        ("Bài 11: Giải phẫu bệnh, lâm sàng và dự phòng tổn thương ở răng do điều trị bằng tia xạ", ["4"]),
        ("Bài 11: Nguyên nhân, đặc điểm và điều trị răng bị đổi màu không do sâu răng", ["5"]),
        ("Bài 11: Đặc điểm và xử trí núm phụ trên mặt nhai của răng", ["6"]),
    ],
    "HVQY_B12": [
        ("Bài 12: Phân loại và cấu trúc giải phẫu của niêm mạc miệng", ["1_own", "1.1", "1.2"]),
        ("Bài 12: Vai trò của dịch nước bọt, khả năng tự bảo vệ, thẩm thấu và phản ánh bệnh toàn thân của niêm mạc miệng", ["1.3", "1.4", "1.5", "1.6"]),
        ("Bài 12: Nguyên nhân, triệu chứng và điều trị viêm miệng loét có màng cấp", ["2_own", "2.1_own", "2.1.1"]),
        ("Bài 12: Triệu chứng và điều trị viêm nhú lợi hay viêm lợi kẽ răng", ["2.1.2"]),
        ("Bài 12: Triệu chứng và điều trị viêm lợi miệng Herpes", ["2.1.3"]),
        ("Bài 12: Triệu chứng và điều trị loét miệng aptơ", ["2.1.4"]),
        ("Bài 12: Triệu chứng và điều trị tưa niêm mạc miệng hay nấm miệng", ["2.1.5"]),
        ("Bài 12: Triệu chứng và xử trí bệnh cam tẩu mã hay viêm miệng hoại thư", ["2.1.6"]),
        ("Bài 12: Tổn thương niêm mạc miệng do thiếu vitamin B1, B2, PP và vitamin C", ["2.2"]),
        ("Bài 12: Tổn thương niêm mạc miệng trong các bệnh về máu", ["2.3"]),
        ("Bài 12: Tổn thương niêm mạc miệng trong các bệnh ngoài da như Liken phẳng, Pemphigus, ban đỏ đa dạng và Lupus ban đỏ", ["2.4"]),
        ("Bài 12: Tổn thương niêm mạc miệng do hóa chất", ["2.5"]),
        ("Bài 12: Một số bệnh niêm mạc lưỡi gồm lưỡi nứt kẽ và lưỡi bản đồ", ["2.6"]),
        ("Bài 12: Tổn thương niêm mạc miệng trong bệnh phóng xạ", ["2.7"]),
    ],
    "HVQY_B13": [
        ("Bài 13: Các chỉ định nhổ răng tại chỗ và tổng quát", ["1"]),
        ("Bài 13: Các chống chỉ định nhổ răng tại chỗ, tạm thời và tuyệt đối", ["2"]),
    ],
    "HVQY_B14": [
        ("Bài 14: Đại cương các phương pháp gây tê và kỹ thuật gây tê bề mặt", ["1", "2_own", "2.1"]),
        ("Bài 14: Kỹ thuật gây tê tại chỗ bằng tiêm trong phẫu thuật răng miệng", ["2.2"]),
        ("Bài 14: Kỹ thuật gây tê vùng ở hàm trên đối với dây răng trên sau, khẩu cái trước và mũi khẩu cái", ["3_own", "3.1"]),
        ("Bài 14: Kỹ thuật gây tê dây thần kinh răng dưới tại gai Spix", ["3.2_own", "3.2.1"]),
        ("Bài 14: Kỹ thuật gây tê dây thần kinh cằm, dây thần kinh lưỡi và dây thần kinh miệng", ["3.2.2", "3.2.3", "3.2.4"]),
    ],
    "HVQY_B15": [
        ("Bài 15: Cấu tạo và phân loại kìm, bẩy nhổ răng và dụng cụ tách bóc lợi", ["1"]),
        ("Bài 15: Tư thế bệnh nhân và tư thế người điều trị khi nhổ răng", ["2"]),
        ("Bài 15: Chỉ định, kỹ thuật và ưu điểm của phương pháp nhổ răng bằng kìm", ["3_own", "3.1"]),
        ("Bài 15: Chỉ định và kỹ thuật tiến hành nhổ răng bằng cái bẩy", ["3.2"]),
        ("Bài 15: Hướng dẫn săn sóc và theo dõi bệnh nhân sau nhổ răng", ["3.4"]),
    ],
    "HVQY_B16": [
        ("Bài 16: Lịch sử chỉnh hình răng miệng và đại cương răng giả gắn chặt", ["1", "2_own", "2.1_own"]),
        ("Bài 16: Phân loại, chỉ định và đặc điểm của chụp răng", ["2.1.1"]),
        ("Bài 16: Đặc điểm của cầu răng và các loại hàm giả nhỏ gắn chặt", ["2.1.2", "2.1.3"]),
        ("Bài 16: Đại cương, chỉ định, ưu nhược điểm và vật liệu của hàm giả tháo lắp từng phần", ["2.2_own", "2.2.1", "2.2.2"]),
        ("Bài 16: Đặc điểm và chỉ định của hàm khung và hàm giả toàn bộ", ["2.2.3", "2.2.4"]),
        ("Bài 16: Nguyên nhân chỉ định và các loại khí cụ, dụng cụ trong hàm giả hàm mặt", ["2.3"]),
        ("Bài 16: Đại cương chỉnh hình răng miệng trẻ em, khớp cắn, biến dạng hàm răng và phân loại lực điều trị", ["2.4"]),
    ],
    "HVQY_B17": [
        ("Bài 17: Định nghĩa, chỉ định và chống chỉ định của hàm khung", ["1", "2"]),
        ("Bài 17: Các thành phần cấu tạo của hàm khung gồm khung, yên, thanh gót răng, thanh thân răng, tựa mặt nhai và thanh nối", ["3_own", "3.1", "3.2", "3.3", "3.4", "3.5", "3.6"]),
        ("Bài 17: Cấu tạo và phân loại các loại móc của khung hàm", ["3.7"]),
        ("Bài 17: Nguyên lý lưu giữ và ổn định của hàm khung", ["3.8"]),
        ("Bài 17: Nghiên cứu mẫu trên song song kế Ney và quy trình 5 lần hẹn thực hiện hàm khung", ["4_own", "4.1"]),
        ("Bài 17: Chức năng và kỹ thuật mài ổ tựa mặt nhai trên răng trụ khi làm hàm khung", ["4.2"]),
        ("Bài 17: Phác họa khung sườn và đặt móc hàm khung theo phân loại mất răng Kennedy I, II, III và IV", ["4.3"]),
    ],
    "HVQY_B18": [
        ("Bài 18: Lịch sử và đại cương về vật liệu nha khoa", ["ROOT"]),
        ("Bài 18: Đặc điểm và ứng dụng của xi măng kẽm phosphat và xi măng silicat trong hàn răng", ["1_own", "1.1_own", "1.1.1", "1.1.2"]),
        ("Bài 18: Đặc điểm và ứng dụng của amalgam, gutta percha, glass ionomer và composite trong hàn răng", ["1.1.3", "1.1.4"]),
        ("Bài 18: Các loại thạch cao nha khoa gồm bột bó khuôn, thạch cao đá, đá khuôn cốt và bột bao", ["2_own", "2.1"]),
        ("Bài 18: Đặc điểm của chất nhiệt dẻo và bột dẻo kẽm oxit eugenol trong lấy khuôn răng", ["2.2", "2.3"]),
        ("Bài 18: Các vật liệu lấy khuôn đàn hồi hydrocolloid, alginat và silicon elastomere tổng hợp", ["2.4"]),
        ("Bài 18: Vật liệu làm răng giả bằng nhựa acrylic và sứ nha khoa", ["2.5"]),
        ("Bài 18: Các loại kim loại và hợp kim dùng trong kỹ thuật nha khoa", ["2.6"]),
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

    for lesson_id, plan in HVQY_PARENT_PLAN.items():
        md_path = HVQY_DIR / f"{lesson_id}.md"
        txt = md_path.read_text(encoding="utf-8")

        # 1. Convert Markdown tables to natural Vietnamese prose
        for rx, repl in TABLE_PROSE_MAP.get(lesson_id, []):
            txt, n = re.subn(rx, repl, txt)
            if n == 0:
                raise ValueError(f"{lesson_id}: table regex did not match: {rx[:60]}")
        if re.search(r"(?m)^\|.+\|$", txt):
            leftover = re.findall(r"(?m)^\|.+\|$", txt)[:3]
            raise ValueError(f"{lesson_id}: leftover pipe table rows: {leftover}")

        blocks = parse_flat_blocks(lesson_id, txt)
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
                raise ValueError(f"{lesson_id} parent #{p_idx} ({natural_title}) matched 0 blocks!")

            # Enforce strict contiguity and monotonic book order
            expected_span = list(range(matched_indices[0], matched_indices[-1] + 1))
            if matched_indices != expected_span:
                raise ValueError(
                    f"{lesson_id} parent #{p_idx} ({natural_title}) NON-CONTIGUOUS: {matched_indices} vs {expected_span}"
                )
            if matched_indices[0] <= prev_end:
                raise ValueError(
                    f"{lesson_id} parent #{p_idx} ({natural_title}) OUT OF ORDER: starts at {matched_indices[0]} <= {prev_end}"
                )
            prev_end = matched_indices[-1]

            parts: list[str] = []
            pages: set[int] = set()
            keys_included: list[str] = []
            single_block = len(matched_indices) == 1
            for bi in matched_indices:
                blk = blocks[bi]
                pages.update(blk["pages"])
                keys_included.append(blk["key"])
                inc_h = not (blk["key"] == "ROOT" or (single_block and blk["lvl"] == 2 and any(l.strip() for l in blk["lines"])))
                frag = format_block_text(blk, include_heading=inc_h).strip()
                if frag:
                    parts.append(frag)

            body = finalize_parent_body("\n\n".join(parts))
            full_text = f"{natural_title}\n{body}"
            tok_len = encoder.token_lengths(["passage: " + full_text])[0]

            all_parents.append(
                {
                    "parent_id": f"{lesson_id}:p{p_idx:02d}",
                    "book": "HVQY",
                    "book_title": "Giáo trình Răng Hàm Mặt (Học viện Quân Y)",
                    "chapter_id": lesson_id,
                    "title": natural_title,
                    "source_keys": keys_included,
                    "pages": sorted(pages),
                    "chars": len(full_text),
                    "e5_tokens": int(tok_len),
                    "content": full_text,
                }
            )

        # Verify ZERO unclaimed non-empty blocks
        unclaimed = []
        for bi, blk in enumerate(blocks):
            if not claimed[bi]:
                body = "\n".join(blk["lines"]).strip()
                if blk["key"] != "ROOT" or body:
                    unclaimed.append((blk["key"], blk["heading"], len(body)))
        if unclaimed:
            raise ValueError(f"{lesson_id}: UNCLAIMED blocks: {unclaimed}")

    out_jsonl = OUT_DIR / "parents.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in all_parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    toks = sorted(p["e5_tokens"] for p in all_parents)
    n = len(toks)
    print(f"HVQY Parents built: {n} parents | ZERO dropped blocks | ZERO pipe tables remaining")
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
