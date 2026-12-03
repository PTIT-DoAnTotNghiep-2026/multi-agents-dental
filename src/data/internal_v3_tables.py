"""Công cụ trích xuất bảng PDF (theo tọa độ từ) và bảng chuẩn hóa Group B cho kho nội bộ v3."""

from __future__ import annotations

import re
from typing import Callable, Optional

from src.data.public_schema import (
    Block,
    DocumentBuilder,
    Locator,
    TableCell,
    TableData,
    table_text,
)


def join_words_by_gap(words: list[dict], gap_factor: float = 0.14) -> str:
    """Ghép các dict word của pdfplumber theo dòng, khôi phục từ bị tách ký tự nhưng giữ khoảng trắng thật."""
    if not words:
        return ""
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda x: ((x["top"] + x["bottom"]) / 2.0, x["x0"])):
        yc = (w["top"] + w["bottom"]) / 2.0
        h = max(4.0, w["bottom"] - w["top"])
        if not lines or abs(yc - (lines[-1][-1]["top"] + lines[-1][-1]["bottom"]) / 2.0) > h * 0.55:
            lines.append([w])
        else:
            lines[-1].append(w)

    out_lines: list[str] = []
    for line in lines:
        line.sort(key=lambda w: w["x0"])
        parts: list[str] = []
        prev = None
        for w in line:
            txt = w["text"]
            if prev is None:
                parts.append(txt)
            else:
                h = max(4.0, min(prev["bottom"] - prev["top"], w["bottom"] - w["top"]))
                gap = w["x0"] - prev["x1"]
                if gap > max(1.0, gap_factor * h):
                    parts.append(" " + txt)
                else:
                    parts.append(txt)
            prev = w
        out_lines.append(re.sub(r"\s+", " ", "".join(parts)).strip())
    return " ".join(l for l in out_lines if l).strip()


def _words_into_y_lines(words: list[dict], decode_fn: Optional[Callable[[dict], str]] = None) -> list[tuple[float, str]]:
    """Nhóm words thành các (yc, text) từng dòng trong một ô bảng."""
    if not words:
        return []
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda x: ((x["top"] + x["bottom"]) / 2.0, x["x0"])):
        yc = (w["top"] + w["bottom"]) / 2.0
        h = max(4.0, w["bottom"] - w["top"])
        if not lines or abs(yc - (lines[-1][-1]["top"] + lines[-1][-1]["bottom"]) / 2.0) > h * 0.55:
            lines.append([w])
        else:
            lines[-1].append(w)
    out: list[tuple[float, str]] = []
    for line in lines:
        line.sort(key=lambda w: w["x0"])
        parts: list[str] = []
        prev = None
        for w in line:
            txt = decode_fn(w) if decode_fn is not None else w["text"]
            if prev is None:
                parts.append(txt)
            else:
                h = max(4.0, min(prev["bottom"] - prev["top"], w["bottom"] - w["top"]))
                gap = w["x0"] - prev["x1"]
                parts.append((" " + txt) if gap > max(1.0, 0.14 * h) else txt)
            prev = w
        joined = re.sub(r"\s+", " ", "".join(parts)).strip()
        if joined:
            yc_avg = sum((w["top"] + w["bottom"]) / 2.0 for w in line) / len(line)
            out.append((yc_avg, joined))
    return out


def extract_pdf_table_rows(
    page,
    table_obj,
    words_list: Optional[list[dict]] = None,
    decode_fn: Optional[Callable[[dict], str]] = None,
) -> list[list[str]]:
    """Trích xuất lưới ô của pdfplumber Table theo tọa độ word và tự tách hàng con theo Y nếu nhiều dòng trong 1 khung."""
    if words_list is None:
        words_list = page.extract_words(extra_attrs=["fontname"], keep_blank_chars=False, use_text_flow=False)
    grid_rows: list[list[str]] = []
    for row in table_obj.rows:
        col_lines: list[list[tuple[float, str]]] = []
        for bbox in row.cells:
            if bbox is None:
                col_lines.append([])
                continue
            bx0, by0, bx1, by1 = bbox
            cell_words = [
                w for w in words_list
                if (w["x0"] + w["x1"]) / 2.0 >= bx0 - 1.5
                and (w["x0"] + w["x1"]) / 2.0 <= bx1 + 1.5
                and (w["top"] + w["bottom"]) / 2.0 >= by0 - 1.5
                and (w["top"] + w["bottom"]) / 2.0 <= by1 + 1.5
            ]
            col_lines.append(_words_into_y_lines(cell_words, decode_fn=decode_fn))

        # Nếu nhiều cột đều có >= 2 dòng khớp tọa độ Y (vd: Bảng 2.1, 2.2, 12.1 YHue không kẻ ngang từng dòng),
        # tách thành các hàng Y riêng biệt để từng răng gắn đúng tuổi mọc/thay tương ứng.
        multi_cols = sum(1 for cl in col_lines if len(cl) >= 2)
        if multi_cols >= 2 and max(len(cl) for cl in col_lines) >= 3:
            all_y = sorted({y for cl in col_lines for y, _ in cl})
            y_clusters: list[float] = []
            for y in all_y:
                if not y_clusters or abs(y - y_clusters[-1]) > 6.5:
                    y_clusters.append(y)
            cur_group = ""
            for yc in y_clusters:
                row_vals = []
                for cl in col_lines:
                    matched = [t for ly, t in cl if abs(ly - yc) <= 6.5]
                    row_vals.append(re.sub(r"\s+", " ", " ".join(matched)).strip())
                # Nếu chỉ có cột 0 (vd: tiêu đề nhóm "Hàm dưới" / "Hàm trên"), gắn làm tiền tố cho các dòng sau
                if row_vals[0] and all(not v for v in row_vals[1:]) and re.match(r"^(Hàm dưới|Hàm trên)$", row_vals[0], re.I):
                    cur_group = row_vals[0]
                    continue
                if cur_group and row_vals[0]:
                    row_vals[0] = f"{cur_group}: {row_vals[0].lstrip('- ').strip()}"
                if any(row_vals):
                    grid_rows.append(row_vals)
        else:
            row_cells = [re.sub(r"\s+", " ", " ".join(t for _, t in cl)).strip() for cl in col_lines]
            if any(row_cells):
                grid_rows.append(row_cells)
    return grid_rows


def build_table_block(
    builder: DocumentBuilder,
    section,
    label: Optional[str],
    caption: Optional[str],
    headers: list[str],
    rows: list[list[str]],
    locators: list[Locator],
    footnotes: Optional[list[str]] = None,
    quality_flags: Optional[list[str]] = None,
) -> Block:
    """Chuyển bảng thành các Block văn bản có cấu trúc gọn (<= ~1050 ký tự/khối) để chunker giữ nguyên bảng trong 1-2 chunk mạch lạc."""
    clean_headers = [re.sub(r"\s+", " ", (h or "")).strip() or f"Cột {i + 1}" for i, h in enumerate(headers)]
    col_count = len(clean_headers) if clean_headers else max((len(r) for r in rows), default=1)

    prefix_parts = []
    if label and caption:
        prefix_parts.append(f"{label}: {caption}")
    elif label or caption:
        prefix_parts.append(label or caption or "")
    if clean_headers:
        prefix_parts.append("Cột: " + " | ".join(clean_headers))
    prefix_text = "\n".join(p for p in prefix_parts if p)

    row_lines: list[str] = []
    for row in rows:
        padded = list(row) + [""] * max(0, col_count - len(row))
        vals = [re.sub(r"\s+", " ", (padded[i] or "")).strip() for i in range(col_count)]
        if not any(vals):
            continue
        if len(vals) >= 2 and len(clean_headers) >= len(vals):
            lead = vals[0].lstrip("- ").strip() or "-"
            rest = [f"{clean_headers[i]}: {vals[i] or '-'}" for i in range(1, len(vals))]
            row_lines.append(f"- {lead} — " + "; ".join(rest))
        elif len(vals) >= 2:
            row_lines.append("- " + " | ".join(v or "-" for v in vals))
        else:
            row_lines.append(f"- {vals[0]}")

    notes = [re.sub(r"\s+", " ", n).strip() for n in (footnotes or []) if n and n.strip()]
    notes_text = ("\nGhi chú: " + " ".join(notes)) if notes else ""

    groups: list[list[str]] = []
    cur_group: list[str] = []
    cur_len = len(prefix_text)
    for rl in row_lines:
        if cur_group and cur_len + len(rl) + 1 > 1000:
            groups.append(cur_group)
            cur_group = [rl]
            cur_len = len(prefix_text) + len(rl)
        else:
            cur_group.append(rl)
            cur_len += len(rl) + 1
    if cur_group or not groups:
        groups.append(cur_group)

    last_block: Optional[Block] = None
    for idx, grp in enumerate(groups):
        parts = [prefix_text] if prefix_text else []
        parts.extend(grp)
        if idx == len(groups) - 1 and notes_text:
            parts.append(notes_text.lstrip("\n"))
        full_text = "\n".join(p for p in parts if p).strip()
        if not full_text:
            continue
        builder.order += 1
        last_block = Block(
            block_id=f"{builder.document_id}:b{builder.order:04}",
            order=builder.order,
            kind="paragraph",
            text=full_text,
            locators=locators,
            quality_flags=quality_flags or [],
        )
        section.blocks.append(last_block)
    return last_block  # type: ignore[return-value]


# Mỗi mục gồm: (pdf_page, y_min, y_max, label, caption, headers, rows, footnotes)
# Tọa độ y_min..y_max dùng để loại bỏ dòng OCR vỡ cột trên trang đó trước khi ghép văn bản.
GROUP_B_VERIFIED_TABLES: dict[str, list[dict]] = {
    "tap1": [
        {
            "pdf_page": 18,
            "y_min": 3300,
            "y_max": 4735,
            "label": "Bảng 1.1",
            "caption": "Phân loại lỗ sâu theo kích thước và vị trí (Si/Sta so với Black)",
            "headers": [
                "Phân loại Black",
                "Vị trí (Site)",
                "Kích thước 1 (Nhỏ)",
                "Kích thước 2 (Trung bình)",
                "Kích thước 3 (Rộng)",
                "Kích thước 4 (Rất rộng)",
            ],
            "rows": [
                ["Classe I", "1. Hố, rãnh mặt nhẵn", "1,1", "1,2", "1,3", "1,4"],
                ["Classe II / III / IV", "2. Mặt tiếp giáp", "2,1", "2,2", "2,3", "2,4"],
                ["Classe V", "3. Cổ răng, chân răng", "3,1", "3,2", "3,3", "3,4"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 26,
            "y_min": 3350,
            "y_max": 6200,
            "label": "Bảng 1.2",
            "caption": "So sánh ưu, nhược điểm của từng vật liệu hàn vĩnh viễn",
            "headers": ["Vật liệu hàn", "Ưu điểm", "Nhược điểm"],
            "rows": [
                [
                    "Amalgam",
                    "Đơn giản; Nhanh; Rẻ; Không gây nhạy cảm; Bền",
                    "Không dính; Đòi hỏi lưu giữ cơ học lỗ trám; Gây hại cho môi trường và nghề nghiệp; Gây lo lắng cho cộng đồng",
                ],
                [
                    "Composite",
                    "Dính; Thẩm mỹ; Đặc tính mòn có thể chấp nhận được; Yêu cầu nhiều trang thiết bị",
                    "Gây nhạy cảm; Đòi hỏi đặt đê cao su (đam cao su); Sâu răng thứ phát; Giá thành cao",
                ],
                [
                    "Glass-ionomer Cement (GIC)",
                    "Dính; Thẩm mỹ; Giải phóng fluor",
                    "Thời gian đông cứng dài; Giòn, dễ vỡ; Xu hướng xói mòn và mòn; Không cản quang",
                ],
                [
                    "GIC cải tiến (Compomere)",
                    "Dính; Thẩm mỹ; Yêu cầu nhiều trang thiết bị; Thao tác đơn giản",
                    "Độ bền chưa được biết; Hấp thu nước; Một số cản quang",
                ],
            ],
            "footnotes": [],
        },
    ],
    "tap2": [
        {
            "pdf_page": 139,
            "y_min": 2380,
            "y_max": 2785,
            "label": "Bảng 8.1",
            "caption": "Bảng phân độ màu răng theo thang bậc VITA từ sáng nhất (1) đến tối nhất (16)",
            "headers": ["Thứ tự (1 sáng nhất → 16 tối nhất)", "Mã màu VITA"],
            "rows": [
                ["1", "B1"], ["2", "A1"], ["3", "B2"], ["4", "D2"],
                ["5", "A2"], ["6", "C1"], ["7", "C2"], ["8", "D4"],
                ["9", "A3"], ["10", "D3"], ["11", "B3"], ["12", "A3.5"],
                ["13", "B4"], ["14", "C3"], ["15", "A4"], ["16", "C4"],
            ],
            "footnotes": [],
        },
    ],
    "yds1": [
        {
            "pdf_page": 17,
            "y_min": 250,
            "y_max": 1290,
            "label": "Bảng 1-1",
            "caption": "Hướng dẫn tiệt trùng dụng cụ bằng hơi nóng khô và hơi nóng ướt",
            "headers": ["Phương pháp", "Nhiệt độ", "Thời gian khử trùng"],
            "rows": [
                ["Hơi nóng khô", "121°C (250°F)", "6-12 giờ"],
                ["Hơi nóng khô", "140°C (285°F)", "3 giờ"],
                ["Hơi nóng khô", "150°C (300°F)", "2,5 giờ"],
                ["Hơi nóng khô", "160°C (320°F)", "2 giờ"],
                ["Hơi nóng khô", "170°C (340°F)", "1 giờ"],
                ["Hơi nóng ướt", "116°C (240°F)", "60 phút"],
                ["Hơi nóng ướt", "118°C (245°F)", "36 phút"],
                ["Hơi nóng ướt", "121°C (250°F)", "24 phút"],
                ["Hơi nóng ướt", "125°C (257°F)", "16 phút"],
                ["Hơi nóng ướt", "132°C (270°F)", "4 phút"],
                ["Hơi nóng ướt", "138°C (280°F)", "1,5 phút"],
            ],
            "footnotes": [
                "Lưu ý: Thời gian tiệt trùng được tính từ khi nhiệt độ trong lò hấp đạt đến nhiệt độ theo yêu cầu."
            ],
        },
        {
            "pdf_page": 17,
            "y_min": 1390,
            "y_max": 2020,
            "label": "Bảng 1-2",
            "caption": "Chu trình tiệt trùng dụng cụ bằng hơi nước bão hòa dưới áp suất",
            "headers": [
                "Dụng cụ",
                "Nhiệt độ (°C)",
                "Áp suất (bar)",
                "Thời gian hấp (phút)",
                "Làm khô (phút)",
                "Chu kỳ hấp 230V (phút)",
                "Chu kỳ hấp 115V (phút)",
            ],
            "rows": [
                ["Không gói", "121°C", "1,04", "20", "10", "40-49", "51-52"],
                ["Có gói", "121°C", "1,04", "30", "15", "54-63", "56-65"],
                ["Không gói", "134°C", "2,03", "4", "10", "26-35", "28-37"],
                ["Có gói", "134°C", "2,03", "8", "15", "35-44", "37-46"],
            ],
            "footnotes": ["(*) 1 bar = 1,02 kg/cm²"],
        },
        {
            "pdf_page": 18,
            "y_min": 1005,
            "y_max": 2450,
            "label": "Bảng 1-3",
            "caption": "Hiệu quả và thời gian khử trùng của các loại hóa chất",
            "headers": ["Hóa chất & Nồng độ", "Tên thương mại", "Thời gian tẩy trùng", "Hiệu quả"],
            "rows": [
                ["Formaldehyde 3% - 8%", "-", ">30 giây", "Trung bình"],
                ["Formaldehyde 8% trong alcohol 70%", "-", "10 giờ", "Cao"],
                ["Glutaraldehyde 2% ở nhiệt độ phòng", "Wavicide, Sterall", ">10 giây", "Trung bình"],
                ["Glutaraldehyde 2% ở 40-45°C", "Wavicide, Sterall", "4 giờ", "Cao"],
                ["Glutaraldehyde 2% ở 60°C", "Wavicide, Sterall", "1 giờ", "Cao"],
                ["Glutaraldehyde 2% kiềm với đệm fenola (tỉ lệ 1:16)", "Sorcidine", ">10 giây", "Trung bình"],
                ["Glutaraldehyde 2% kiềm với đệm fenola (nguyên chất)", "Sorcidine", "7 giờ", "Cao"],
                ["Dung dịch kiềm glutaraldehyde 2% (ngâm nhanh)", "Cidex, Procide, Glutarex, Omnicide", "≥ 10 phút", "Trung bình"],
                ["Dung dịch kiềm glutaraldehyde 2% (ngâm lâu)", "Cidex, Procide, Glutarex, Omnicide", "10 giờ", "Cao"],
                ["Hợp chất Clo 1% tỉ lệ 1:5", "Clorox", "≥ 30 phút", "Trung bình"],
                ["Iodophor 1% iodine", "Betadine, Isodine", "≥ 30 phút", "Trung bình"],
                ["O-Phenylphenol 9% và O-benzyl-P-chlorophenol 1% tỉ lệ 1:32", "Omni II", "≥ 10 phút", "Trung bình"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 43,
            "y_min": 360,
            "y_max": 660,
            "label": "Bảng 2-1",
            "caption": "So sánh nồng độ ion bên trong và ngoài tế bào thần kinh",
            "headers": ["Vị trí", "K+ (mEq)", "Na+ (mEq)", "Cl- (mEq)"],
            "rows": [
                ["Bên ngoài màng tế bào", "05", "142", "101"],
                ["Bên trong màng tế bào", "140", "10", "4"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 62,
            "y_min": 2525,
            "y_max": 3330,
            "label": "Bảng 2.2",
            "caption": "So sánh tác động và độc tính của một số phân tử thuốc tê (dựa theo thuốc Procaine = 1)",
            "headers": ["Thuốc tê", "Hiệu quả tê", "Thời gian bắt đầu tê", "Thời gian tác dụng", "Độc tính"],
            "rows": [
                ["Procaine", "1", "1", "1", "1"],
                ["Lidocaine", "4", "0,8", "1,5", "2"],
                ["Mepivacaine", "2", "1", "1,5", "2"],
                ["Prilocaine", "3", "1", "1,5", "1,5"],
                ["Articaine", "1,5", "1", "3", "1,5"],
            ],
            "footnotes": ["pKa: hằng số phân ly của thuốc tê"],
        },
        {
            "pdf_page": 63,
            "y_min": 190,
            "y_max": 980,
            "label": "Bảng 2-3",
            "caption": "Liên hệ giữa pKa, nồng độ ion hóa và thời gian bắt đầu tê ở pH 7,4",
            "headers": ["Thuốc tê", "pKa", "% ion hóa", "% không ion hóa", "Thời gian bắt đầu tê (phút)"],
            "rows": [
                ["Mepivacaine", "7,6", "67%", "33%", "2-3"],
                ["Lidocaine", "7,8", "71%", "29%", "2-4"],
                ["Prilocaine", "7,8", "71%", "29%", "2-4"],
                ["Articaine", "7,8", "71%", "29%", "2-4"],
                ["Etidocaine", "7,9", "76%", "24%", "2-4"],
                ["Bupivacaine", "8,1", "83%", "17%", "5-8"],
                ["Propoxycaine", "8,9", "97%", "3%", "9-14"],
                ["Procaine", "8,9", "97%", "3%", "14-18"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 68,
            "y_min": 185,
            "y_max": 1080,
            "label": "Bảng tóm tắt",
            "caption": "Tóm tắt các triệu chứng chủ quan và khách quan khi quá liều thuốc tê",
            "headers": ["Mức độ quá liều", "Triệu chứng khách quan", "Triệu chứng chủ quan"],
            "rows": [
                [
                    "Quá liều ở mức độ nhẹ và trung bình",
                    "Lo sợ, hồi hộp, kích thích, nói nhiều, nói lắp, rung giật nhãn cầu, rung cơ đặc biệt cơ mặt và đầu chi; tăng nhịp tim, huyết áp, hô hấp.",
                    "Nhức đầu, nóng bừng đầu, hoa mắt, chóng mặt, tiếng ồn trong tai, cảm giác ớn lạnh, rùng mình, buồn ngủ, mất định hướng, mất tri giác, tê cứng lưỡi và vùng quanh miệng.",
                ],
                [
                    "Quá liều nặng",
                    "Cơn co giật toàn thể, tiếp sau là suy giảm toàn bộ thần kinh trung ương, giảm huyết áp, nhịp tim, hô hấp.",
                    "-",
                ],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 74,
            "y_min": 190,
            "y_max": 830,
            "label": "Bảng 2-4",
            "caption": "Tác động của thuốc co mạch (Epinephrine 1/200.000) đến nồng độ thuốc tê trong máu",
            "headers": ["Thuốc tê", "Liều dùng (mg)", "Nồng độ trong máu không thuốc co mạch (µg/ml)", "Nồng độ trong máu có thuốc co mạch (µg/ml)"],
            "rows": [
                ["Mepivacaine", "500", "4,7", "3"],
                ["Lidocaine", "400", "4,3", "3"],
                ["Prilocaine", "200", "2,8", "2,6"],
                ["Etidocaine", "300", "1,4", "1,3"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 159,
            "y_min": 215,
            "y_max": 2520,
            "label": "Bảng 3-1",
            "caption": "So sánh các dạng khác nhau của phản ứng quá liều thuốc tê",
            "headers": [
                "Tiêu chí",
                "Chích nhanh vào máu",
                "Tổng liều quá lớn",
                "Hấp thu nhanh",
                "Chuyển hóa chậm",
                "Thải trừ chậm",
            ],
            "rows": [
                [
                    "Khả năng xảy ra",
                    "Thường xuyên",
                    "Rất dễ xảy ra",
                    "Gần giống với liều bình thường cao nếu không dùng thuốc co mạch",
                    "Không thường xuyên",
                    "Rất ít khi xảy ra",
                ],
                [
                    "Thời gian xuất hiện triệu chứng và dấu hiệu lâm sàng",
                    "Nhanh nhất (vài giây). Chích vào động mạch biểu hiện nhanh hơn tĩnh mạch",
                    "3-5 phút",
                    "3-5 phút",
                    "10-30 phút",
                    "10 phút - vài giờ",
                ],
                [
                    "Cường độ biểu hiện",
                    "Mạnh nhất",
                    "Bắt đầu từ từ với cường độ tăng dần rồi chuyển sang trầm trọng",
                    "Bắt đầu từ từ với cường độ tăng dần rồi chuyển sang trầm trọng",
                    "Tăng chậm",
                    "Tăng chậm",
                ],
                [
                    "Thời gian tồn tại các dấu hiệu và triệu chứng",
                    "2-3 phút",
                    "5-30 phút tùy thuộc liều và khả năng biến dưỡng và thải trừ",
                    "5-30 phút tùy thuộc liều và khả năng biến dưỡng và thải trừ",
                    "Thời gian tiềm tàng dài nhất vì không có khả năng biến dưỡng và thải trừ",
                    "Thời gian tiềm tàng dài nhất vì không có khả năng biến dưỡng và thải trừ",
                ],
                [
                    "Dự phòng đầu tiên",
                    "Rút ngược piston; Chích chậm",
                    "Dùng liều tối thiểu",
                    "Dùng thuốc co mạch; Hạn chế dùng thuốc tê thoa hoặc dùng thuốc tê thoa loại không hấp thu (base)",
                    "Đánh giá khả năng đáp ứng trước điều trị của bệnh nhân",
                    "Đánh giá khả năng đáp ứng trước điều trị của bệnh nhân",
                ],
                [
                    "Nhóm thuốc tê",
                    "Amide và Ester",
                    "Amide (Ester ít hơn)",
                    "Amide (Ester ít hơn)",
                    "Amide và Ester",
                    "Amide và Ester",
                ],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 160,
            "y_min": 180,
            "y_max": 2160,
            "label": "Hình 3-21",
            "caption": "Nồng độ thuốc tê Lidocaine trong máu (µg/ml) và ảnh hưởng đến hệ thần kinh trung ương và tuần hoàn",
            "headers": ["Nồng độ Lidocaine trong máu (µg/ml)", "Ảnh hưởng lên hệ tuần hoàn", "Ảnh hưởng lên hệ thần kinh trung ương"],
            "rows": [
                ["0,5 - 2,0", "Nồng độ trong máu bình thường sau khi chích trong miệng; không có tác động trên hệ tuần hoàn", "Nồng độ bình thường sau khi chích trong miệng; 0,5 - 4,0 µg/ml có tác động chống co giật"],
                ["1,8 - 5,0", "Tác động chống loạn nhịp", "0,5 - 4,0 µg/ml: chống co giật; 4,5 - 7,0 µg/ml: suy giảm hệ thần kinh trung ương, biểu hiện kích thích (trừ Lidocaine)"],
                ["5,0 - 10,0", "Ảnh hưởng điện tâm đồ, suy giảm cơ tim, giãn mạch ngoại biên", "7,5 - 10,0 µg/ml: suy giảm hệ thần kinh trung ương, biểu hiện cơn co rung giật"],
                ["≥ 10,0", "Giãn tối đa mạch ngoại biên, suy giảm trầm trọng cơ tim, ngưng tim", "Suy giảm toàn bộ hệ thần kinh trung ương"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 163,
            "y_min": 1345,
            "y_max": 2140,
            "label": "Bảng 3-2",
            "caption": "Nồng độ thuốc co mạch dùng trong nha khoa và số lượng ống thuốc tê tối đa",
            "headers": [
                "Nồng độ",
                "Loại thuốc",
                "mg/ml",
                "mg/1,8ml",
                "Số ống tối đa (bệnh nhân khỏe mạnh)",
                "Số ống tối đa (bệnh nhân bệnh tim)",
            ],
            "rows": [
                ["1:1000", "Epinephrine", "1,0", "Không dùng", "Không dùng", "Không dùng"],
                ["1:10.000", "(Bộ cấp cứu)", "0,1", "Không dùng", "Không dùng", "Không dùng"],
                ["1:20.000", "Levonordefrin", "0,5", "0,09", "10", "2"],
                ["1:30.000", "Levaterenol", "0,034", "0,06", "5", "2"],
                ["1:50.000", "Epinephrine", "0,02", "0,036", "5", "1"],
                ["1:100.000", "Epinephrine", "0,01", "0,018", "10", "2"],
                ["1:200.000", "Epinephrine", "0,005", "0,009", "20", "4"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 164,
            "y_min": 2115,
            "y_max": 3250,
            "label": "Bảng 3-3",
            "caption": "Phân loại bệnh dị ứng (theo Gell và Coombs)",
            "headers": ["Loại", "Cơ chế", "Kháng thể chủ yếu", "Thời gian phản ứng", "Biểu hiện lâm sàng"],
            "rows": [
                ["I", "Phản vệ", "IgE", "Vài giây đến vài phút", "Phản ứng phản vệ do thuốc hay do côn trùng đốt; Suyễn dị ứng; Viêm mũi dị ứng; Phù, Sốt"],
                ["II", "Độc tính tế bào", "IgG, IgM (hoạt hóa bổ thể)", "Vài giây đến vài phút", "Phản ứng truyền máu; Tán huyết tự miễn; Thiếu máu tán huyết"],
                ["III", "Phức hợp miễn dịch", "IgG", "6 đến 8 giờ", "Viêm ổ răng dị ứng; Viêm gan virút cấp tính"],
                ["IV", "Phản ứng muộn", "IgG / tế bào T", "48 giờ", "Viêm da tiếp xúc; Phản ứng thải trừ mảnh ghép; Viêm gan mạn tính"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 165,
            "y_min": 1210,
            "y_max": 1890,
            "label": "Bảng 3-4",
            "caption": "Thành phần của ống thuốc tê chích",
            "headers": ["Thành phần", "Vai trò"],
            "rows": [
                ["Thuốc tê", "Ngăn chặn dẫn truyền thần kinh"],
                ["Thuốc co mạch", "Giảm hấp thu thuốc tê vào máu từ đó làm tăng thời gian tác động và giảm độc tính của thuốc tê"],
                ["Sodium metabisulfite", "Chống oxy hóa thuốc co mạch"],
                ["Methylparaben", "Chất bảo quản để tăng thời gian sử dụng, ngưng vi khuẩn"],
                ["Sodium chloride", "Vai trò đệm"],
                ["Nước cất", "Dung dịch hòa tan"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 205,
            "y_min": 790,
            "y_max": 1540,
            "label": "Bảng 4-1",
            "caption": "Các thuốc không được sử dụng trong thai kỳ",
            "headers": ["Nhóm / Tên thuốc không được sử dụng trong thai kỳ"],
            "rows": [
                ["Aspirin và NSAIDs"],
                ["Carbamazepine"],
                ["Chlordiazepoxide"],
                ["Corticosteroid"],
                ["Diazepam và các Benzodiazepine"],
                ["Morphine"],
                ["Phenobarbital"],
                ["Promethazine hydrochloride"],
                ["Propoxyphene"],
                ["Tetracycline"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 205,
            "y_min": 2320,
            "y_max": 3250,
            "label": "Bảng 4-2",
            "caption": "Tác động của một số thuốc vào sữa mẹ",
            "headers": [
                "Không gây biểu hiện lâm sàng cho trẻ bú sữa mẹ",
                "Có khả năng gây biểu hiện lâm sàng cho trẻ bú sữa mẹ",
            ],
            "rows": [
                ["Acetaminophen", "Ampicilline"],
                ["Antihistamine", "Aspirin"],
                ["Cephalexin", "Atropine"],
                ["Codeine", "Barbiturates"],
                ["Erythromycine", "Corticosteroids"],
                ["Fluoride", "Diazepam"],
                ["Lidocaine", "Metronidazole"],
                ["Oxacilline", "Penicilline"],
                ["Meperidine", "Tetracycline"],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 224,
            "y_min": 235,
            "y_max": 1280,
            "label": "Bảng 4-3",
            "caption": "Xử trí đối với bệnh nhân có rối loạn cầm máu",
            "headers": ["Bước", "Nội dung xử trí"],
            "rows": [
                ["1", "Hoãn can thiệp cho đến khi có ý kiến của bác sĩ chuyên khoa huyết học."],
                ["2", "Thực hiện các xét nghiệm về đông máu với các kết quả trong giới hạn cho phép thực hiện can thiệp."],
                ["3", "Lên kế hoạch thực hiện can thiệp ngay khi bệnh nhân đã được chuẩn bị bằng các liệu pháp thay thế như truyền máu, tiểu cầu, các yếu tố đông máu thiếu hụt, ngưng hay giảm liều thuốc chống đông đang sử dụng."],
                ["4", "Tăng cường sự thành lập cục máu đông tại chỗ bằng các thuốc đông máu tại chỗ, khâu chặn, đè ép vết thương."],
                ["5", "Theo dõi vết thương ít nhất 2 giờ sau can thiệp để đảm bảo cục máu đông thành lập hoàn toàn."],
                ["6", "Dặn dò bệnh nhân các biện pháp bảo vệ vết thương và cách xử trí khi chảy máu trở lại."],
                ["7", "Tránh ghi toa thuốc có kháng viêm AINS (NSAIDs)."],
            ],
            "footnotes": [],
        },
        {
            "pdf_page": 230,
            "y_min": 1680,
            "y_max": 3080,
            "label": "Bảng 4.4",
            "caption": "Tóm tắt các bước xử trí đối với bệnh nhân đái tháo đường",
            "headers": ["Đái tháo đường Loại I", "Đái tháo đường Loại II"],
            "rows": [
                [
                    "Hoãn can thiệp đến khi đường huyết ổn định, tham khảo ý kiến bác sĩ chuyên khoa nội tiết",
                    "Hoãn can thiệp đến khi đường huyết ổn định, tham khảo ý kiến bác sĩ chuyên khoa nội tiết",
                ],
                ["Can thiệp vào sáng sớm, tránh thời gian can thiệp kéo dài", "Can thiệp vào sáng sớm, tránh thời gian can thiệp kéo dài"],
                ["Theo dõi các dấu hiệu sinh tồn trước, trong và sau can thiệp", "Theo dõi các dấu hiệu sinh tồn trước, trong và sau can thiệp"],
                ["Theo dõi tri giác bệnh nhân liên tục trong khi can thiệp", "Theo dõi tri giác bệnh nhân liên tục trong khi can thiệp"],
                [
                    "Hội chẩn với bác sĩ chuyên khoa để điều chỉnh lượng insulin điều trị cho thích hợp với tình trạng bệnh nhân sau điều trị do bị hạn chế ăn uống vì phẫu thuật",
                    "Không dùng thuốc hạ đường huyết trong ngày nếu bệnh nhân không ăn được trước và sau phẫu thuật, chỉ dùng thuốc khi bệnh nhân ăn uống bình thường ngay trong ngày phẫu thuật",
                ],
                ["Theo dõi kỹ các dấu hiệu hạ đường huyết", "Theo dõi kỹ lưỡng các dấu hiệu hạ đường huyết"],
                ["Điều trị phòng ngừa nhiễm trùng", "Điều trị phòng ngừa nhiễm trùng"],
            ],
            "footnotes": [],
        },
    ],
}
