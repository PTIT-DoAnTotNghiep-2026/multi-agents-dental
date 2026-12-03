"""Dedicated, hand-crafted Parent-Unit Builder for RHM1 (Răng Hàm Mặt Tập 1 — Cắn khớp học).

Design tailored specifically to RHM1's 13 chapters & 43 sub-lessons (41 § + Hanau H2 + Quick-Master):
  - Tracks every § sub-lesson explicitly (`s1`, `s2`, ...) so repeating section numbers
    (`1.`, `2.`, `MỞ ĐẦU`, `TÓM TẮT`) never collide and every Line-1 title carries the
    explicit sub-lesson & clinical topic in natural Vietnamese (no `X - Y` dashes).
  - Converts all 4 Markdown tables (CH03 Spee curve measurements, CH07 Ash 15-item
    questionnaire, CH10 Arcon vs Non-Arcon comparison, CH10 Quick-Master settings) into
    clean natural Vietnamese bullet prose with 100% fidelity.
  - Cleanly sub-splits the 5 oversized single-heading blocks (>1,200 E5 tokens) at verbatim
    natural paragraph transitions without inventing fake section numbers:
      * CH01 s1:2      -> Định nghĩa cắn khớp học | Ba mối quan hệ chức năng/cận/loạn chức năng
      * CH02 s3:2.3.2  -> Phức hợp lồi cầu đĩa khớp | Mô sau đĩa & phối hợp cơ chân bướm ngoài
      * CH03 s3:4.2    -> Lịch sử thế kỷ XIX (Bonwill..Angle) | Thế kỷ XX (Gysi..Hanau)
      * CH04 s2:1      -> Vận động bản lề tận cùng (S-B) | Tương quan trung tâm & há tối đa (B-H)
      * CH04 s3:1.1    -> Đồ hình cung Gothic của Gysi | Vận động Bennett & góc Bennett
  - Normalizes LaTeX math noise (Hanau formula, $\pm$, \text{mm}) into clean Vietnamese prose.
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

from src.rag.local_embeddings import LocalE5Embeddings
sys.path.insert(0, str(REPO / "scripts"))
from parent_builder_utils import extract_and_clean_footnotes, finalize_parent_body, join_across_page_breaks

RHM1_DIR = REPO / "data/processed/internal_books_clean_md/RHM1"
OUT_DIR = REPO / "data/processed/internal_v4_staging/RHM1"

# Natural Vietnamese prose replacements for all 4 Markdown tables + 1 LaTeX formula block in RHM1
PROSE_REPLACEMENTS: dict[str, list[tuple[str, str]]] = {
    "RHM1_CH03": [
        (
            r"(?m)^\| \| 3 tuổi \| 5 tuổi \|\n\|---\|---\|---\|\n\| Độ sâu \| 1,105 mm \| 0,920 mm \|\n\| Bán kính \| 55,924 mm \| 63,055 mm \|",
            (
                "Thông số đường cong mặt nhai bộ răng sữa theo độ tuổi:\n"
                "- Trẻ 3 tuổi: độ sâu 1,105 mm, bán kính 55,924 mm.\n"
                "- Trẻ 5 tuổi: độ sâu 0,920 mm, bán kính 63,055 mm."
            ),
        ),
        (
            r"\$\$\\text\{Khớp cắn thăng bằng\}[\s\S]*?\$\$",
            "Khớp cắn thăng bằng = (Độ dốc lồi cầu × Độ dốc răng cửa) / (Độ nghiêng mặt phẳng cắn × Độ dài tên trương cung đường cong Spee × Độ cao của múi)",
        ),
    ],
    "RHM1_CH07": [
        (
            r"(?m)^\| Câu hỏi: Ông \(Bà\)/ Anh \(Chị\) \| Có \| Không \|\n\|---\|:---:\|:---:\|\n[\s\S]*?\| 15\. Có hài lòng với những điều trị răng miệng trước đây\? \| \| \|",
            (
                "Bảng 15 câu hỏi tham khảo (theo Ash) dùng để hỏi bệnh nhân khám cắn khớp (trả lời Có hoặc Không):\n"
                "1. Có bị đau răng nào hay không?\n"
                "2. Có bị đau ở nướu? Có vấn đề gì khi phát âm /f/, /s/, /t/?\n"
                "3. Có cảm giác răng bị “cộm” hay “lỏng lẻo”?\n"
                "4. Có thường xuyên bị cắn lưỡi hay cắn má?\n"
                "5. Có cảm giác nóng bỏng ở miệng hoặc đau ở lưỡi?\n"
                "6. Có đang phải đến khám bác sĩ vì một vấn đề gì?\n"
                "7. Có đang bị stress về kinh tế, luật pháp hay một lý do riêng tư nào ảnh hưởng đến đời sống hay không?\n"
                "8. Có bị đau đầu hoặc đau cổ?\n"
                "9. Có cảm thấy khó há miệng lớn khi ăn, khi ngáp hoặc hát không?\n"
                "10. Có nghe tiếng lục cục hay lạo xạo ở khớp hàm?\n"
                "11. Có bao giờ phải đẩy hàm hoặc phải dùng tay giữ để đặt hàm đúng vị trí sau khi há lớn hoặc khi ngậm các răng lại với nhau?\n"
                "12. Gần đây hay trước đây có bị tai nạn gì do chơi thể thao, xe cộ... làm chấn thương hay gây khó chịu vùng hàm mặt?\n"
                "13. Có bị đau, hay có cảm giác mỏi, cứng cơ khi thức dậy?\n"
                "14. Đã điều trị về khớp thái dương hàm hay răng nứt gãy chưa?\n"
                "15. Có hài lòng với những điều trị răng miệng trước đây?"
            ),
        ),
    ],
    "RHM1_CH10": [
        (
            r"(?m)^\| ARCON \| NON-ARCON \|\n\| :--- \| :--- \|\n[\s\S]*?\| 1\. Hướng dẫn lồi cầu gắn ở cành trên\.[\s\S]*?Dentatus\)\. \|",
            (
                "So sánh model thông dụng và cấu trúc cơ bản giữa giá khớp ARCON và NON-ARCON:\n"
                "- Model thông dụng:\n"
                "  + Giá khớp ARCON: Quick-Master, Denar, Whip-Mix, Hanau 158-4, SAM.\n"
                "  + Giá khớp NON-ARCON: Hanau H2, Hanau H2-PR, Dentatus.\n"
                "- Cấu trúc cơ bản của giá khớp ARCON:\n"
                "  1. Hướng dẫn lồi cầu gắn ở cành trên.\n"
                "  2. Bi lồi cầu ở trụ dọc cành dưới.\n"
                "  3. Khoảng cách hai lồi cầu có thể thay đổi được (loại Whip-Mix).\n"
                "  4. Độ dốc của lồi cầu và của góc Bennett điều chỉnh được nhờ việc ghi lại vận động ra trước - bên của hàm dưới trên sáp.\n"
                "- Cấu trúc cơ bản của giá khớp NON-ARCON:\n"
                "  1. Hướng dẫn lồi cầu gắn ở trụ dọc cành dưới.\n"
                "  2. Bi lồi cầu ở trục lồi cầu thuộc cành trên.\n"
                "  3. Khoảng cách hai lồi cầu được xác định theo giá trị trung bình.\n"
                "  4. Góc Bennett được tính theo công thức (Hanau H2) hoặc có thể điều chỉnh tới 40° (Dentatus)."
            ),
        ),
        (
            r"(?m)^\| Hoạt động \| \|\n\|---\|---\|\n[\s\S]*?không thay đổi \(Hình 10-15\)\. \|",
            (
                "So sánh hoạt động giữa giá khớp ARCON và NON-ARCON:\n"
                "- Nguyên lý trượt chung:\n"
                "  + ARCON: hướng dẫn lồi cầu xê dịch theo cành trên và trượt trên các bi lồi cầu của cành dưới.\n"
                "  + NON-ARCON: bi lồi cầu xê dịch theo cành trên và trượt trên hướng dẫn lồi cầu của cành dưới.\n"
                "- Trong vận động sang bên:\n"
                "  + ARCON: góc Bennett (góc hướng dẫn lồi cầu theo chiều ngang) thay đổi; góc giữa hướng dẫn lồi cầu và trục ngang cành trên thay đổi.\n"
                "  + NON-ARCON: góc Bennett không thay đổi; góc giữa khe hướng dẫn lồi cầu và cán trục lồi cầu thay đổi.\n"
                "- Trong vận động mở đóng:\n"
                "  + ARCON: góc giữa hướng dẫn lồi cầu và mặt phẳng cành trên không đổi khi thay đổi kích thước dọc; khi mặt phẳng cắn thay đổi thì độ dốc của lồi cầu cũng thay đổi.\n"
                "  + NON-ARCON: góc giữa hướng dẫn lồi cầu và mặt phẳng cành trên thay đổi khi thay đổi kích thước dọc; khi mặt phẳng cắn thay đổi nhưng độ dốc của lồi cầu không thay đổi."
            ),
        ),
        (
            r"(?m)^\| CÔNG VIỆC THỰC HIỆN \| GÓC B \| GÓC H \| HỘP LỒI CẦU \|\n\|---\|---\|---\|---\|\n[\s\S]*?\| B2 hay B3 \|",
            (
                "Hướng dẫn xác định góc B, góc H và hộp lồi cầu đối với giá khớp Quick-Master:\n"
                "- Phục hình cố định: góc B = 10°, góc H = 25°, hộp lồi cầu B2 (hoặc tự ý).\n"
                "- Phục hình tháo lắp toàn hàm hay bán phần: góc B = 15°–20°, góc H = 40°, hộp lồi cầu B2.\n"
                "- Điều chỉnh khớp cắn: góc B = 0°, góc H = 40°, hộp lồi cầu B2.\n"
                "- Khí cụ cố định hay tháo lắp sau khi đánh giá vận động sang bên lập tức: góc B với C1 = 0,5 mm, C2 = 1 mm, C3 = 1,5 mm; góc H từ 0° đến 70° (theo sự ghi nhận trên trục đồ của bộ ghi trục Quick-Axis, cũng có thể sử dụng sáp cắn ra trước); hộp lồi cầu B2 hay B3."
            ),
        ),
    ],
}

# Verbatim sub-splits for the 5 oversized (>1,200 E5 tokens) single blocks in RHM1
SUBSPLIT_RULES: dict[tuple[str, str], tuple[str, str, str]] = {
    ("RHM1_CH01", "s1:2"): (r"^Sự thể hiện các tình trạng về mối liên hệ giữa các thành phần của hệ thống nhai", "s1:2a", "s1:2b"),
    ("RHM1_CH02", "s3:2.3.2"): (r"^Bờ sau của đĩa khớp dính vào một mô liên kết lỏng lẻo", "s3:2.3.2a", "s3:2.3.2b"),
    ("RHM1_CH03", "s3:4.2"): (r"^Đầu thế kỷ XX, A\. Gysi \(1910\)", "s3:4.2a", "s3:4.2b"),
    ("RHM1_CH04", "s2:1"): (r"^Từ vị trí mà lồi cầu thực hiện được vận động bản lề", "s2:1a", "s2:1b"),
    ("RHM1_CH04", "s3:1.1"): (r"^Sự dịch chuyển hàm dưới sang bên gọi là vận động Bennett\.", "s3:1.1a", "s3:1.1b"),
}


def clean_inline_math(text: str) -> str:
    text = text.replace(r"$19,98\text{mm} \pm 2,84$", "19,98 mm ± 2,84")
    text = text.replace(r"$\pm$", "±")
    return text


def is_sublesson_heading(title: str) -> bool:
    t = title.strip()
    return t.startswith("§") or t.startswith("GIỚI THIỆU CHUNG VỀ GIÁ KHỚP ")


def normalize_heading_key(title: str) -> str:
    # Strip italic/bold markers around heading numbers
    t = re.sub(r"^[*_]+|[*_]+$", "", title.strip()).strip()
    m = re.match(r"^(\d+(?:\.\d+)*)\.?\s*", t)
    if m:
        return m.group(1)
    # Parenthesized step like "(1) Pha trong miệng"
    m2 = re.match(r"^\((\d+)\)\s+", t)
    if m2:
        return f"p{m2.group(1)}"
    return t[:28]


def parse_rhm1_blocks(ch_id: str, md_text: str) -> list[dict[str, Any]]:
    """Parse RHM1 Markdown into ordered blocks tagged with sub-lesson prefix `s0:`, `s1:`, `s2:`, ..."""
    raw_blocks: list[dict[str, Any]] = []
    cur_page = None
    sub_idx = 0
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
            clean_title = re.sub(r"^[*_]+(.*?)[*_]+$", r"\1", title).strip()
            if is_sublesson_heading(clean_title):
                sub_idx += 1
                cur = {
                    "key": f"s{sub_idx}:SUB",
                    "lvl": lvl,
                    "heading": clean_title,
                    "lines": [],
                    "pages": {cur_page} if cur_page else set(),
                }
                raw_blocks.append(cur)
                continue
            if lvl == 1 and sub_idx == 0:
                cur = {
                    "key": "s0:ROOT",
                    "lvl": 1,
                    "heading": clean_title,
                    "lines": [],
                    "pages": {cur_page} if cur_page else set(),
                }
                raw_blocks.append(cur)
                continue
            k = normalize_heading_key(clean_title)
            cur = {
                "key": f"s{sub_idx}:{k}",
                "lvl": lvl,
                "heading": clean_title,
                "lines": [],
                "pages": {cur_page} if cur_page else set(),
            }
            raw_blocks.append(cur)
        else:
            if cur is not None:
                if s and cur_page:
                    cur["pages"].add(cur_page)
                cur["lines"].append(ln)

    # Apply verbatim sub-splits
    blocks: list[dict[str, Any]] = []
    for blk in raw_blocks:
        rule = SUBSPLIT_RULES.get((ch_id, blk["key"]))
        if rule:
            marker_rx, key_a, key_b = rule
            split_idx = None
            for idx, ln in enumerate(blk["lines"]):
                if re.match(marker_rx, ln.strip()):
                    split_idx = idx
                    break
            if split_idx is None:
                raise ValueError(f"{ch_id} {blk['key']}: sub-split marker not found: {marker_rx}")

            init_p = min(blk["pages"]) if blk["pages"] else None
            part_a_raw, notes_a = extract_and_clean_footnotes("\n".join(blk["lines"][:split_idx]))
            part_b_raw, notes_b = extract_and_clean_footnotes("\n".join(blk["lines"][split_idx:]))
            lines_a, pages_a = join_across_page_breaks(part_a_raw.splitlines())
            lines_b, pages_b = join_across_page_breaks(part_b_raw.splitlines())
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


# Hand-crafted Parent Plan for all 13 chapters (43 sub-lessons) of RHM1
# Natural Vietnamese Line-1 titles (no `X - Y` dashes), strictly contiguous, zero dropped blocks.
RHM1_PARENT_PLAN: dict[str, list[tuple[str, list[str]]]] = {
    "RHM1_CH01": [
        ("Chương 1: Đặc điểm chức năng và sự tiến hóa của hệ thống nhai, bộ răng người", ["s1:SUB", "s1:1"]),
        ("Chương 1: Định nghĩa cắn khớp học và phân biệt giữa khớp cắn với cắn khớp", ["s1:2a"]),
        ("Chương 1: Quan hệ chức năng, cận chức năng, loạn chức năng và nguyên tắc thực hành cắn khớp", ["s1:2b"]),
        ("Chương 1: Các thành phần cấu tạo và chức năng của hệ thống nhai", ["s1:3"]),
        ("Chương 1: Lịch sử môn cắn khớp học giai đoạn 1850–1930", ["s1:4_own", "s1:4.1"]),
        ("Chương 1: Lịch sử môn cắn khớp học từ năm 1930 đến nay", ["s1:4.2", "s1:4.3"]),
    ],
    "RHM1_CH02": [
        ("Chương 2: Đặc điểm xương sọ và khối xương mặt trong hệ thống nhai", ["s1:SUB", "s1:1"]),
        ("Chương 2: Giải phẫu chức năng của xương hàm dưới", ["s1:2"]),
        ("Chương 2: Khái quát về các cơ hàm và đặc điểm chung của nhóm cơ nâng hàm", ["s2:SUB", "s2:MỞ ĐẦU", "s2:1_own"]),
        ("Chương 2: Giải phẫu chức năng của các cơ nâng hàm gồm cơ cắn, cơ chân bướm trong và cơ thái dương", ["s2:1.1", "s2:1.2", "s2:1.3"]),
        ("Chương 2: Giải phẫu chức năng của các cơ hạ hàm gồm cơ chân bướm ngoài và cơ nhị thân", ["s2:2"]),
        ("Chương 2: Vai trò của các cơ hàm khi đưa hàm lui sau và đưa hàm sang bên", ["s2:3.2", "s2:4", "s2:TÓM TẮT"]),
        ("Chương 2: Nguyên lý về năng lượng và lực đòn bẩy trong hoạt động của hàm dưới", ["s3:SUB", "s3:1"]),
        ("Chương 2: Giải phẫu chức năng lồi cầu xương hàm dưới của khớp thái dương hàm", ["s3:2_own", "s3:2.1"]),
        ("Chương 2: Giải phẫu chức năng lồi khớp và hõm khớp thái dương hàm ở diện khớp sọ", ["s3:2.2"]),
        ("Chương 2: Hình thể và cấu tạo của đĩa khớp thái dương hàm", ["s3:2.3_own", "s3:2.3.1"]),
        ("Chương 2: Chức năng của đĩa khớp và phức hợp lồi cầu đĩa khớp khi hàm dưới vận động", ["s3:2.3.2a"]),
        ("Chương 2: Cấu tạo, chức năng của mô sau đĩa và sự phối hợp với cơ chân bướm ngoài khi đóng mở hàm", ["s3:2.3.2b"]),
        ("Chương 2: Cấu tạo bao khớp, hai buồng khớp và mô hoạt dịch của khớp thái dương hàm", ["s3:2.4_own", "s3:2.4.1", "s3:2.4.2"]),
        ("Chương 2: Dịch khớp, cơ chế bôi trơn và sự vận động của đĩa khớp thái dương hàm", ["s3:2.4.3"]),
        ("Chương 2: Dây chằng bao khớp và đặc trưng chức năng chung của khớp thái dương hàm", ["s3:2.5"]),
    ],
    "RHM1_CH03": [
        ("Chương 3: Trình tự mọc răng và sự phát triển xương hàm trong quá trình hình thành bộ răng sữa", ["s0:ROOT", "s1:SUB", "s1:1_own", "s1:1.1"]),
        ("Chương 3: Sự thành lập khớp cắn của bộ răng sữa", ["s1:1.2"]),
        ("Chương 3: Tương quan giữa các răng của hai cung hàm ở bộ răng sữa", ["s1:2_own", "s1:2.1"]),
        ("Chương 3: Đặc điểm ăn khớp của bộ răng sữa ở tư thế lồng múi", ["s1:2.2"]),
        ("Chương 3: Những thay đổi khớp cắn của bộ răng sữa theo thời gian qua mòn răng, tương quan răng cối sữa II và cận chức năng", ["s1:3"]),
        ("Chương 3: Tổng quan quá trình hình thành khớp cắn bộ răng vĩnh viễn và giai đoạn mọc răng đầu tiên", ["s2:SUB", "s2:MỞ ĐẦU", "s2:1_own", "s2:1.1_own"]),
        ("Chương 3: Quá trình mọc răng cối lớn 1 và cơ chế thay đổi tương quan vùng răng cối lớn", ["s2:1.1.1"]),
        ("Chương 3: Quá trình mọc răng cửa vĩnh viễn, răng nanh, răng cối nhỏ, răng cối lớn 2 và răng khôn", ["s2:1.1.2", "s2:1.2", "s2:1.3"]),
        ("Chương 3: Đặc điểm khớp cắn lý tưởng bộ răng vĩnh viễn và tiếp xúc của ba nhóm múi chịu", ["s2:2"]),
        ("Chương 3: Tổng quan các thay đổi khớp cắn của bộ răng vĩnh viễn theo tuổi", ["s2:3_own"]),
        ("Chương 3: Nguyên nhân và cơ chế gây chen chúc các răng cửa dưới", ["s2:3.1"]),
        ("Chương 3: Hiện tượng mòn răng, trồi mặt nhai và di gần sinh lý ở bộ răng vĩnh viễn", ["s2:3.2", "s2:3.3"]),
        ("Chương 3: Khái quát và phân loại ba nhóm quan niệm về khớp cắn", ["s3:SUB", "s3:MỞ ĐẦU"]),
        ("Chương 3: Định nghĩa khớp cắn lý tưởng, vị trí khớp thái dương hàm tối ưu và khớp cắn trung tâm", ["s3:1_own", "s3:1.1", "s3:1.2_own", "s3:1.2.1", "s3:1.2.2"]),
        ("Chương 3: Nguyên lý khớp cắn bảo vệ lẫn nhau và yêu cầu chức năng tối ưu của khớp cắn lý tưởng", ["s3:1.2.3", "s3:1.2.4"]),
        ("Chương 3: Tiêu chuẩn và sự ổn định của khớp cắn sinh lý chức năng", ["s3:2"]),
        ("Chương 3: Khái niệm và biểu hiện lâm sàng của khớp cắn không sinh lý", ["s3:3"]),
        ("Chương 3: Định nghĩa khớp cắn thăng bằng và lịch sử phát triển thế kỷ XIX theo Bonwill, Walker, Spee và Angle", ["s3:4_own", "s3:4.1", "s3:4.2a"]),
        ("Chương 3: Lịch sử khớp cắn thăng bằng từ thế kỷ XX theo Gysi, Monson, McCollum và công thức bộ năm Hanau", ["s3:4.2b"]),
        ("Chương 3: Vai trò của khớp cắn trong bệnh căn đa yếu tố của rối loạn thái dương hàm", ["s3:TÓM TẮT"]),
    ],
    "RHM1_CH04": [
        ("Chương 4: Phân loại các vận động của hàm dưới", ["s1:SUB", "s1:1"]),
        ("Chương 4: Các vị trí và vận động cơ bản, tham chiếu của hàm dưới", ["s1:2", "s1:3"]),
        ("Chương 4: Sơ đồ Posselt và đoạn S-B của vận động bản lề tận cùng hàm dưới", ["s2:SUB", "s2:MỞ ĐẦU", "s2:1a"]),
        ("Chương 4: Vị trí tương quan trung tâm, tiếp xúc lui sau và đoạn há tối đa B-H trên sơ đồ Posselt", ["s2:1b"]),
        ("Chương 4: Đoạn đóng ra trước và đoạn trượt cắn khớp từ tiếp xúc lui sau đến ra trước tối đa trên sơ đồ Posselt", ["s2:2"]),
        ("Chương 4: Vị trí nghỉ của hàm dưới trên sơ đồ Posselt", ["s2:3"]),
        ("Chương 4: Vận động biên sang bên và đồ hình cung Gothic của Gysi trên mặt phẳng ngang", ["s3:SUB", "s3:1_own", "s3:1.1a"]),
        ("Chương 4: Vận động Bennett, góc Bennett và đặc điểm vận động sang bên của hàm dưới", ["s3:1.1b", "s3:1.2"]),
        ("Chương 4: Vận động biên và vận động tự do của hàm dưới trên mặt phẳng đứng ngang", ["s3:2"]),
    ],
    "RHM1_CH05": [
        ("Chương 5: Hoạt động nhai và động tác cắt thức ăn", ["s1:SUB", "s1:1_own", "s1:1.1"]),
        ("Chương 5: Quá trình nhai nghiền thức ăn", ["s1:1.2_own", "s1:1.2.1"]),
        ("Chương 5: Lực nhai và các thói quen nhai", ["s1:1.2.2", "s1:1.2.3"]),
        ("Chương 5: Đặc điểm động tác nhai ở trẻ em", ["s1:1.2.4"]),
        ("Chương 5: Cơ chế động tác bú ở trẻ sơ sinh", ["s1:2"]),
        ("Chương 5: Động tác nuốt và ba giai đoạn của sự nuốt gồm pha miệng, pha họng và pha thực quản", ["s1:3", "s1:Các giai đoạn của sự nuốt:", "s1:p1", "s1:p2", "s1:p3"]),
        ("Chương 5: Mối liên quan giữa các kiểu nuốt nhũ nhi, nuốt trưởng thành, nuốt trống và khớp cắn", ["s1:4"]),
        ("Chương 5: Định nghĩa và phân loại các hoạt động cận chức năng gồm nghiến răng và cắn chặt răng", ["s2:SUB", "s2:1_own"]),
        ("Chương 5: Nguyên nhân di truyền và nguyên nhân tại chỗ gây nghiến răng, cận chức năng", ["s2:2_own", "s2:2.1", "s2:2.2"]),
        ("Chương 5: Nguyên nhân toàn thân, tâm lý stress, nghề nghiệp và bản năng gây nghiến răng và cận chức năng", ["s2:2.3", "s2:2.4", "s2:2.5", "s2:2.6"]),
        ("Chương 5: Triệu chứng mòn răng, nứt gãy, ê buốt, lung lay răng và tổn thương mô mềm do nghiến răng và cận chức năng", ["s2:3_own", "s2:3.1", "s2:1.3.5"]),
        ("Chương 5: Triệu chứng ở cơ hàm và khớp thái dương hàm do nghiến răng, cận chức năng", ["s2:3.2", "s2:3.3"]),
        ("Chương 5: Các phương pháp mài chỉnh khớp, máng nhai và điều trị triệu chứng trong điều trị nghiến răng và thói quen cận chức năng", ["s2:4"]),
    ],
    "RHM1_CH06": [
        ("Chương 6: Định nghĩa khớp cắn trung tâm, các điểm chịu và phân loại múi chịu", ["s1:SUB", "s1:1_own", "s1:1.1", "s1:1.2_own", "s1:1.2.1", "s1:1.2.2"]),
        ("Chương 6: Đặc điểm khớp cắn trung tâm là vị trí tự nhiên cơ bản của bộ răng", ["s1:1.2.3"]),
        ("Chương 6: Sự thay đổi của khớp cắn trung tâm trong suốt đời sống", ["s1:1.2.4"]),
        ("Chương 6: Những vấn đề về khớp cắn trung tâm khi phục hồi mất răng từng phần và mất răng toàn bộ", ["s1:1.2.5"]),
        ("Chương 6: Định nghĩa tương quan trung tâm, trục bản lề và vị trí sau nhất của hàm dưới", ["s1:2_own", "s1:2.1", "s1:2.2_own", "s1:2.2.1", "s1:2.2.2_own", "s1:2.2.2.1"]),
        ("Chương 6: Vận động từ tương quan trung tâm đến lồng múi tối đa và ứng dụng lâm sàng", ["s1:2.2.2.2", "s1:2.2.3"]),
        ("Chương 6: Khái niệm trường ăn khớp tự do hay độ tự do trung tâm và sự trượt trung tâm", ["s1:3", "s1:Quan niệm về “trường ăn khớp"]),
        ("Chương 6: Khái niệm và vai trò của sự hướng dẫn cắn khớp (guiding)", ["s1:4"]),
        ("Chương 6: Định nghĩa, ý nghĩa của kích thước dọc và mô tả tư thế nghỉ sinh lý của hàm dưới", ["s2:SUB", "s2:1", "s2:2_own", "s2:2.1"]),
        ("Chương 6: Ứng dụng lâm sàng của tư thế nghỉ và tình trạng đóng hàm quá mức (overclosure)", ["s2:2.2", "s2:3"]),
    ],
    "RHM1_CH07": [
        ("Chương 7: Mục đích khám cắn khớp, khai thác thông tin cá nhân và lý do đến khám", ["s0:MỞ ĐẦU", "s1:SUB", "s1:MỞ ĐẦU", "s1:1", "s1:2"]),
        ("Chương 7: Khai thác bệnh sử hiện tại và triệu chứng đau vùng hàm mặt khi khám cắn khớp", ["s1:3_own", "s1:3.1_own"]),
        ("Chương 7: Cách phân loại và đánh giá mức độ đau khi khám cắn khớp", ["s1:3.1.1", "s1:3.1.2"]),
        ("Chương 7: Khai thác thói quen nghiến răng, dấu hiệu loạn năng, tiền sử điều trị và yếu tố stress", ["s1:3.2", "s1:3.3", "s1:3.4", "s1:3.5"]),
        ("Chương 7: Khai thác tiền sử sức khỏe toàn thân, răng hàm mặt và bảng 15 câu hỏi sàng lọc theo Ash", ["s1:4"]),
        ("Chương 7: Kỹ thuật quan sát, sờ vùng khớp và nghe tiếng kêu khớp khi khám khớp thái dương hàm", ["s2:SUB", "s2:MỞ ĐẦU", "s2:1_own", "s2:1.1_own", "s2:1.2", "s2:1.3"]),
        ("Chương 7: Nghiệm pháp ép lực chọn lọc để đánh giá khớp thái dương hàm", ["s2:1.1.4"]),
        ("Chương 7: Kỹ thuật khám vận động há ngậm của hàm dưới", ["s2:2_own", "s2:2.1"]),
        ("Chương 7: Kỹ thuật khám vận động đưa hàm sang bên và đưa hàm ra trước", ["s2:2.2", "s2:2.3"]),
        ("Chương 7: Kỹ thuật sờ nắn khám các cơ hàm và nhóm cơ cổ", ["s3:SUB", "s3:MỞ ĐẦU", "s3:1"]),
        ("Chương 7: Các nghiệm pháp khám cơ hàm gồm test cắn chặt răng, test có lực kháng và test cơ chân bướm ngoài", ["s3:2"]),
    ],
    "RHM1_CH08": [
        ("Chương 8: Khám đánh giá chung ngoài miệng, trong miệng và nha chu trước khi khám cắn khớp", ["s1:SUB", "s1:MỞ ĐẦU", "s1:1", "s1:2"]),
        ("Chương 8: Đặc điểm hình thái, phân loại khớp cắn và nhóm múi chịu ở vị trí lồng múi tối đa", ["s2:SUB", "s2:1_own", "s2:1.1"]),
        ("Chương 8: Tư thế nghỉ sinh lý, đường đóng hàm và khám đường cong Spee, đường cong Wilson", ["s2:1.2", "s2:1.3"]),
        ("Chương 8: Kỹ thuật khám cắn khớp ở lồng múi tối đa và ghi dấu điểm chạm bằng giấy cắn, silicone", ["s2:2"]),
        ("Chương 8: Cơ sở giải phẫu và động học của tư thế lui sau, tương quan trung tâm, vận động bản lề và trượt trung tâm", ["s3:SUB", "s3:1_own", "s3:1.1", "s3:1.2", "s3:1.3"]),
        ("Chương 8: Tiếp xúc sớm ở tương quan trung tâm và cách làm thư dãn cơ trước khi khám tư thế lui sau", ["s3:1.4", "s3:2_own", "s3:2.1"]),
        ("Chương 8: Kỹ thuật đưa hàm về tương quan trung tâm bằng phương pháp hai tay Dawson hoặc một tay và cách ghi dấu trượt trung tâm", ["s3:2.2", "s3:2.3"]),
        ("Chương 8: Các kiểu hướng dẫn khi đưa hàm sang bên gồm chức năng răng nanh, chức năng nhóm và khớp cắn thăng bằng", ["s4:SUB", "s4:1"]),
        ("Chương 8: Phân biệt cản trở bên làm việc và cản trở bên không làm việc khi đưa hàm sang bên", ["s4:2"]),
        ("Chương 8: Kỹ thuật khám hướng dẫn sang bên, phát hiện cản trở và đánh giá các diện mòn răng", ["s4:3"]),
        ("Chương 8: Độ cắn phủ, tiêu chuẩn hướng dẫn răng cửa tốt và các loại cản trở khi đưa hàm ra trước", ["s5:SUB", "s5:1", "s5:2"]),
        ("Chương 8: Kỹ thuật khám và phát hiện cản trở ở vùng răng trước, răng sau khi đưa hàm ra trước", ["s5:3"]),
    ],
    "RHM1_CH09": [
        ("Chương 9: Yêu cầu chung, nguyên tắc tìm nguyên nhân và điều trị triệu chứng trong điều trị cắn khớp ban đầu", ["s1:SUB", "s1:1"]),
        ("Chương 9: Dùng thuốc và điều chỉnh chế độ ăn uống trong điều trị cắn khớp ban đầu", ["s1:2_own", "s1:2.1"]),
        ("Chương 9: Phương pháp vật lý trị liệu bằng chườm nhiệt và bài tập cơ hàm trong điều trị cắn khớp ban đầu", ["s1:2.2"]),
        ("Chương 9: Tư vấn thay đổi thói quen răng miệng, phản hồi sinh học, thư giãn và y học cổ truyền trong điều trị cắn khớp", ["s1:2.3", "s1:2.4", "s1:2.5"]),
        ("Chương 9: Tóm tắt về vị trí trung tâm và các quan niệm cốt lõi trong điều trị cắn khớp", ["s2:SUB", "s2:1", "s2:2"]),
        ("Chương 9: Khái niệm, chỉ định và mục tiêu của mài điều chỉnh khớp cắn", ["s3:SUB", "s3:1", "s3:2", "s3:3"]),
        ("Chương 9: Vật liệu ghi dấu tiếp xúc và dụng cụ mài, đánh bóng răng khi mài chỉnh khớp", ["s3:4"]),
        ("Chương 9: Chuẩn bị bệnh nhân và các nguyên tắc chìa khóa khi mài điều chỉnh khớp cắn", ["s3:5", "s3:6"]),
        ("Chương 9: Kỹ thuật mài điều chỉnh sơ khởi răng trồi và múi chui", ["s4:SUB", "s4:MỞ ĐẦU", "s4:1", "s4:2"]),
        ("Chương 9: Kỹ thuật mài điều chỉnh gờ bên trong mài chỉnh sơ khởi", ["s4:3", "s4:Kỹ thuật mài:"]),
        ("Chương 9: Mài điều chỉnh sơ khởi các bất thường trên cung răng gồm răng nghiêng xoay, cạnh sắc, thẩm mỹ và diện mòn", ["s4:4", "s4:5", "s4:6", "s4:7"]),
        ("Chương 9: Mục tiêu và kỹ thuật mài điều chỉnh khớp cắn ở tương quan trung tâm", ["s5:SUB", "s5:1"]),
        ("Chương 9: Mục tiêu và kỹ thuật mài điều chỉnh khớp cắn ở khớp cắn trung tâm", ["s5:2"]),
        ("Chương 9: Mục tiêu và kỹ thuật mài điều chỉnh khớp cắn khi đưa hàm sang bên", ["s6:SUB", "s6:1"]),
        ("Chương 9: Mục tiêu và kỹ thuật mài điều chỉnh khớp cắn khi đưa hàm ra trước", ["s6:2"]),
    ],
    "RHM1_CH10": [
        ("Chương 10: Định nghĩa, chức năng, phân loại và cấu tạo chung của giá khớp", ["s1:SUB", "s1:1", "s1:2", "s1:3"]),
        ("Chương 10: Giới thiệu và những hạn chế chính của giá khớp đơn giản", ["s2:SUB", "s2:MỞ ĐẦU", "s2:1"]),
        ("Chương 10: Nguyên nhân gây sai lệch tương quan răng trên giá khớp đơn giản và cách khắc phục", ["s2:2", "s2:3"]),
        ("Chương 10: Định nghĩa giá khớp thích ứng và so sánh giá khớp loại Arcon với Non-Arcon", ["s3:SUB", "s3:1", "s3:2"]),
        ("Chương 10: Giới thiệu và các bộ phận cấu tạo của giá khớp Hanau H2", ["s4:SUB", "s4:1"]),
        ("Chương 10: Đặc điểm cấu tạo và tính năng hoạt động của giá khớp Hanau H2", ["s4:2"]),
        ("Chương 10: Thông số kỹ thuật và các bộ phận chính của giá khớp Quick-Master", ["s5:SUB", "s5:1"]),
        ("Chương 10: Tính năng hoạt động và đặc điểm hộp lồi cầu của giá khớp Quick-Master", ["s5:2_own", "s5:2.1"]),
        ("Chương 10: Các đặc điểm khác và bảng chọn góc B, góc H, hộp lồi cầu của giá khớp Quick-Master", ["s5:2.2"]),
        ("Chương 10: Cách kiểm tra và bảo quản giá khớp Hanau và Quick-Master", ["s6:SUB", "s6:1"]),
        ("Chương 10: Các bước chuẩn hóa giá khớp Hanau", ["s6:2_own", "s6:2.1"]),
        ("Chương 10: Các bước chuẩn hóa giá khớp Quick-Master", ["s6:2.2"]),
        ("Chương 10: Chức năng và cấu tạo của bàn hướng dẫn trước trên giá khớp", ["s7:SUB", "s7:1"]),
        ("Chương 10: Cách điều chỉnh hướng dẫn trước trên giá khớp", ["s7:2"]),
    ],
    "RHM1_CH11": [
        ("Chương 11: Định nghĩa, phân loại và cấu tạo của cung mặt đơn giản Hanau và Quick-Master", ["s1:SUB", "s1:1", "s1:2"]),
        ("Chương 11: Nguyên lý dùng cung mặt để xác định vị trí hàm trên và định hướng mặt phẳng cắn", ["s1:3"]),
        ("Chương 11: Cách xác định trục bản lề tự ý và ghi dấu răng hàm trên bằng nĩa cắn", ["s2:SUB", "s2:MỞ ĐẦU", "s2:1", "s2:Phương pháp đo:", "s2:2"]),
        ("Chương 11: Kỹ thuật ghi tương quan hàm trên bằng cung mặt không mũ tai và có mũ tai", ["s2:3"]),
        ("Chương 11: Cách chuyển thông tin từ cung mặt sang giá khớp và lên mẫu hàm trên", ["s2:4_own", "s2:4.1"]),
        ("Chương 11: Cách làm khóa cắn khớp và lên mẫu hàm dưới ở tương quan trung tâm", ["s2:4.2"]),
        ("Chương 11: Làm sáp cắn tới trước và điều chỉnh độ dốc lồi cầu, góc Bennett trên giá khớp", ["s2:5_own", "s2:5.1", "s2:5.2"]),
        ("Chương 11: Cách điều chỉnh độ dốc lồi cầu trên giá khớp khi không dùng sáp cắn tới trước", ["s2:5.3"]),
        ("Chương 11: Tóm tắt quy trình chuẩn bị mẫu hàm, dùng cung mặt và lên giá khớp", ["s2:TÓM TẮT KỸ THUẬT SỬ DỤNG CUN", "s2:CÁC BƯỚC THỰC HIỆN VIỆC LÊN ", "s2:CHUẨN BỊ MẪU HÀM"]),
        ("Chương 11: Kiểm tra kết quả lên giá khớp qua các điểm chặn ở khớp cắn trung tâm", ["s3:SUB", "s3:1"]),
        ("Chương 11: Kiểm tra quan hệ sang bên, ra trước, trượt trung tâm và tiếp xúc sớm sau khi lên giá khớp", ["s3:2", "s3:3", "s3:4"]),
        ("Chương 11: Các sai lầm thường gặp khi lên giá khớp do trục bản lề và điểm tham chiếu thứ ba", ["s4:SUB", "s4:1_own", "s4:1.1", "s4:1.2"]),
        ("Chương 11: Các sai lầm thường gặp khi lên giá khớp do đường đi lồi cầu, độ dốc lồi cầu và góc Bennett", ["s4:1.3"]),
        ("Chương 11: Các sai lầm khi lên giá khớp do ghi tương quan trung tâm và động tác ra trước", ["s4:2"]),
    ],
    "RHM1_CH12": [
        ("Chương 12: Định nghĩa và phân loại các loại máng nhai", ["s1:SUB", "s1:1"]),
        ("Chương 12: Mục tiêu, tác dụng và yếu tố kích thước dọc trong thiết kế máng nhai", ["s1:2_own", "s1:2.1", "s1:2.2", "s1:2.3_own", "s1:2.3.1"]),
        ("Chương 12: Yếu tố hướng dẫn răng nanh và đường viền giới hạn trong thiết kế máng nhai", ["s1:2.3.2", "s1:2.3.3"]),
        ("Chương 12: Tiêu chuẩn thực hành máng nhai về độ phủ răng trên, mặt nhẵn phẳng, tự do trung tâm và hướng dẫn răng nanh", ["s2:SUB", "s2:1", "s2:2", "s2:3", "s2:4"]),
        ("Chương 12: Tiêu chuẩn thực hành máng nhai về không hướng dẫn răng cửa và ổn định cắn khớp", ["s2:5", "s2:6"]),
        ("Chương 12: Tiêu chuẩn thực hành máng nhai về kích thước dọc và vật liệu chế tạo", ["s2:7", "s2:8", "s2:TÓM TẮT"]),
    ],
    "RHM1_CH13": [
        ("Chương 13: Các bước lên giá khớp, chuẩn bị mẫu hàm, vẽ đường viền và đắp lẹm khi làm máng nhai", ["s1:SUB", "s1:1", "s1:2", "s1:3", "s1:4"]),
        ("Chương 13: Kỹ thuật tạo mô hình sáp máng nhai cho mặt nhai, đường viền và hướng dẫn răng nanh", ["s1:5"]),
        ("Chương 13: Các nguyên tắc cần nhớ khi làm máng nhai và giai đoạn hoàn thiện", ["s1:6", "s1:7"]),
        ("Chương 13: Kỹ thuật lắp máng nhai trên miệng bệnh nhân", ["s2:SUB", "s2:1"]),
        ("Chương 13: Cách điều chỉnh máng nhai lần đầu, theo dõi trong quá trình điều trị và thời gian mang máng", ["s2:2", "s2:3"]),
    ],
}


def matches_spec(block_key: str, spec: str) -> bool:
    if spec.endswith("_own"):
        return block_key == spec[:-4]
    if block_key == spec:
        return True
    # Prefix match within the same sub-lesson (`s2:1` matches `s2:1.1`, `s2:1.2.1`)
    sub_s, key_s = spec.split(":", 1)
    sub_b, key_b = block_key.split(":", 1)
    if sub_s != sub_b:
        return False
    return key_b.startswith(key_s + ".")


def format_block_text(block: dict[str, Any], include_heading: bool = True) -> str:
    body = "\n".join(block["lines"]).strip()
    if block["key"].endswith(":ROOT"):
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

    for ch_id, plan in RHM1_PARENT_PLAN.items():
        md_path = RHM1_DIR / f"{ch_id}.md"
        txt = clean_inline_math(md_path.read_text(encoding="utf-8"))

        # 1. Convert Markdown tables & LaTeX formula to natural Vietnamese prose
        for rx, repl in PROSE_REPLACEMENTS.get(ch_id, []):
            txt, n = re.subn(rx, repl, txt)
            if n == 0:
                raise ValueError(f"{ch_id}: replacement regex did not match: {rx[:70]}")
        if re.search(r"(?m)^\|.+\|$", txt):
            leftover = re.findall(r"(?m)^\|.+\|$", txt)[:3]
            raise ValueError(f"{ch_id}: leftover pipe table rows: {leftover}")

        blocks = parse_rhm1_blocks(ch_id, txt)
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
                avail = [(i, b["key"], b["heading"][:30]) for i, b in enumerate(blocks) if not claimed[i]]
                raise ValueError(f"{ch_id} parent #{p_idx} ({natural_title}) matched 0 blocks! specs={specs} avail={avail[:8]}")

            # Enforce strict contiguity & monotonic order (allowing empty chapter H1 banner at index 0 to be skipped)
            non_empty_between = [
                k for k in range(matched_indices[0], matched_indices[-1] + 1)
                if k not in matched_indices and (blocks[k]["key"] != "s0:ROOT" or any(l.strip() for l in blocks[k]["lines"]))
            ]
            if non_empty_between:
                raise ValueError(
                    f"{ch_id} parent #{p_idx} ({natural_title}) NON-CONTIGUOUS: matched={matched_indices}, gap={[(k, blocks[k]['key']) for k in non_empty_between]}"
                )
            if matched_indices[0] <= prev_end:
                raise ValueError(
                    f"{ch_id} parent #{p_idx} ({natural_title}) OUT OF ORDER: starts at {matched_indices[0]} <= {prev_end}"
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
                # Skip empty § sub-lesson heading lines (Line 1 natural title already carries the § topic!)
                if blk["key"].endswith(":SUB") and not any(l.strip() for l in blk["lines"]):
                    continue
                inc_h = not blk["key"].endswith(":ROOT") and not blk["key"].endswith(":SUB")
                frag = format_block_text(blk, include_heading=inc_h).strip()
                if frag:
                    parts.append(frag)

            body = finalize_parent_body("\n\n".join(parts), notes_all)
            full_text = f"{natural_title}\n{body}"
            tok_len = encoder.token_lengths(["passage: " + full_text])[0]

            all_parents.append(
                {
                    "parent_id": f"{ch_id}:p{p_idx:02d}",
                    "book": "RHM1",
                    "book_title": "Răng Hàm Mặt Tập 1 (Cắn khớp học)",
                    "chapter_id": ch_id,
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
                if not blk["key"].endswith(":ROOT") or body:
                    unclaimed.append((blk["key"], blk["heading"], len(body)))
        if unclaimed:
            raise ValueError(f"{ch_id}: UNCLAIMED blocks: {unclaimed}")

    out_jsonl = OUT_DIR / "parents.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for p in all_parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    toks = sorted(p["e5_tokens"] for p in all_parents)
    n = len(toks)
    print(f"RHM1 Parents built: {n} parents | ZERO dropped blocks | ZERO pipe tables remaining")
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
