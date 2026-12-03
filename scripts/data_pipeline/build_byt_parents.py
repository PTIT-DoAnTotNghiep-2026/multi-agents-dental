"""Gold-Standard Parent-Unit Builder for BYT (Bộ Y tế): 3 official Vietnamese dental guidelines.

Source: data/processed/public_v1/corpus/byt_documents.jsonl (via src.data.byt_compactor._extract_ordered_items,
which keeps the document reading order, unwraps fake 1-column tables and keeps real tables as TableData).

Rules (user-approved):
  - 1 Parent = 1 disease / procedure (chương), split ONLY when > 1,350 E5 tokens (18 items).
  - Line-1 title = 1 natural Vietnamese sentence (no ALL CAPS, no spaced dashes, no (...) lists, no '/' separator).
  - All 22 real tables converted to natural Vietnamese bullets (0 pipe chars), 2 page-split tables stitched.
  - No repeated ' > ' heading path prefix inside body text.
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main")
sys.path.insert(0, str(REPO))
from src.data.public_schema import PublicDocument  # noqa: E402
import src.data.byt_compactor as bc  # noqa: E402

RAW_PATH = REPO / "data/processed/public_v1/corpus/byt_documents.jsonl"
OUT_DIR = REPO / "data/processed/public_byt_v2_staging/BYT"
OUT_PATH = OUT_DIR / "parents.jsonl"

DOC_CFG = {
    "BYT-3108-2015": {"prefix": "BYT3108_B", "digits": 2, "kind": "disease"},
    "BYT-3634-2025": {"prefix": "BYT3634_QT", "digits": 3, "kind": "procedure"},
    "BYT-3635-2025": {"prefix": "BYT3635_QT", "digits": 2, "kind": "procedure"},
}

SPLIT_3108_TWO = {7, 11, 16, 20, 48, 53, 55}
SPLIT_3108_THREE = {4, 9, 12, 21}
SPLIT_3108_SPECIAL5 = 5
SPLIT_3634 = {21, 22, 206, 208, 209, 210, 211, 213}

# --------------------------------------------------------------------------------------
# Patch compactor line formatter: return plain lines (no ' > ' heading prefix).
# A leading \x01 marks "leaf heading was wrapped over 2 lines -> first body line continues the heading".
# --------------------------------------------------------------------------------------
_BULLETS = ("-", "+", "•", "*")


def _plain_format(sub_path: list[str], lines: list[str]) -> str:
    if not lines:
        return ""
    if not sub_path:
        return "\n".join(lines)
    leaf = " ".join(sub_path[-1].split())
    first = lines[0]
    if (
        first
        and not first.startswith(_BULLETS)
        and first[0].islower()
        and not re.match(r"^[a-z]\.\s", first)
        and not leaf.endswith(bc._WRAP_END_PUNCT)
    ):
        rest = lines[1:]
        return "\x01" + f"{leaf} {first}" + ("\n" + "\n".join(rest) if rest else "")
    return "\n".join(lines)


bc._format_section_text = _plain_format

# --------------------------------------------------------------------------------------
# Title helpers
# --------------------------------------------------------------------------------------
KEEP_UPPER = {"I", "II", "III", "IV", "V", "VI", "VII", "VIII", "GIC", "CT", "MRI", "PRP", "PRF", "PDGF",
              "CAD", "CAM", "TNM", "QTKT"}

TITLE_PRE_SUBS: list[tuple[str, str]] = [
    (r"\bVI PHẪU\b", "vi phẫu"),
    (r"HIỂN VI\b", "hiển vi"),
    (r"VI XÂM LẤN", "vi xâm lấn"),
    (r"\(LẤY TỦY, LÀM SẠCH, TẠO HÌNH VÀ HÀN KÍN\)", "gồm lấy tủy, làm sạch, tạo hình và hàn kín"),
    (r"\(QUAI BỊ\)", "quai bị"),
    (r"\(PRP, PRF, PDGF\.V\.V\.\)", "như PRP, PRF và PDGF"),
    (r"INLAY/ONLAY/OVERLAY", "inlay, onlay hoặc overlay"),
    (r"CAD/CAM", "CAD CAM"),
    (r"VÀ/HOẶC", "hoặc"),
    (r"\bLE FORT\b", "Le Fort"),
    (r"MÁ-CUNG", "MÁ CUNG"),
    (r"MÔI-\s*VÒM", "MÔI, VÒM"),
    (r"MŨI-XƯƠNG", "MŨI VÀ XƯƠNG"),
    (r"MÁU-BẠCH", "MÁU, BẠCH"),
    (r"XƯƠNG-SỤN", "XƯƠNG SỤN"),
    (r"MIỆNG\s+-\s+HÀM MẶT", "MIỆNG, HÀM MẶT"),
    (r"\b1 BÊN\b", "một bên"),
    (r"\b2 BÊN\b", "hai bên"),
    (r"\s*/\s*", " hoặc "),
]


def sentence_case(text: str) -> str:
    t = unicodedata.normalize("NFC", text).strip().rstrip(".")
    for pat, rep in TITLE_PRE_SUBS:
        t = re.sub(pat, rep, t)
    words = []
    for w in re.split(r"(\s+)", t):
        if not w or w.isspace():
            words.append(w)
            continue
        if any(ch.islower() for ch in w):
            words.append(w)
            continue
        core = re.sub(r"[^\wÀ-ỹ]", "", w)
        words.append(w if core in KEEP_UPPER else w.lower())
    out = "".join(words)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


def cap_first(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s


def strip_number(title: str) -> tuple[int, str]:
    m = re.match(r"^(\d+)\s*\.\s*(.*)$", title.strip())
    if not m:
        raise ValueError(f"No leading number: {title}")
    return int(m.group(1)), m.group(2).strip()


def pretty_heading(h: str, level: int) -> str:
    h = " ".join(unicodedata.normalize("NFC", h).split())
    letters = [c for c in h if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) >= 0.7:
        h = re.sub(r"^(VI|IV|V|III|II|I)\s+(?=[A-ZĐÀ-Ỹ])", r"\1. ", h)
        m = re.match(r"^((?:[IVX]+|\d+(?:\.\d+)*)\.\s+)(.*)$", h)
        if m:
            return m.group(1) + cap_first(sentence_case(m.group(2)))
        return cap_first(sentence_case(h))
    return h


# --------------------------------------------------------------------------------------
# Text cleanup
# --------------------------------------------------------------------------------------
_PHRASE_FIXES: list[tuple[str, str]] = [
    # verified clear typos in the official PDFs (each confirmed by the CoArena audit and by surrounding text)
    ("lên quan đến răng", "liên quan đến răng"), ("Lấy dẫu và đổ mẫu", "Lấy dấu và đổ mẫu"),
    ("ngăng ngừa", "ngăn ngừa"), ("Viêm quang cuống", "Viêm quanh cuống"), ("hết ngaykhi", "hết ngay khi"),
    ("phân bi ệt", "phân biệt"), ("Chlohexidine", "Chlorhexidine"), ("Chlohexidine", "Chlorhexidine"),
    ("Monocycline", "Minocycline"), ("xúc miệng", "súc miệng"), ("liên quanh với", "liên quan với"),
    ("b ệnh nhiễm", "bệnh nhiễm"), ("hợi tử", "hoại tử"), ("chiếu đền sợi", "chiếu đèn sợi"),
    ("tuỷ vào giai đoạn", "tuỳ vào giai đoạn"), ("địnhkỳ", "định kỳ"), ("số lượng,kích thước", "số lượng, kích thước"),
    ("lý tưởng nhất là lý tưởng nhất là", "lý tưởng nhất là"), ("bẩm sinhlàm", "bẩm sinh làm"),
    ("có thể có thể", "có thể"), ("Có thể có thể", "Có thể"), ("cuả", "của"), ("nghách", "ngách"),
    ("gia đoạn", "giai đoạn"), ("mổ đúng khe hở vòm miệng", "mổ đóng khe hở vòm miệng"),
    ("thấu quanh ranh giới", "thấu quang ranh giới"), ("Korche", "Kocher"), ("ngòai", "ngoài"),
    ("thây sưng", "thấy sưng"), ("Tiên lương nặng", "Tiên lượng nặng"), ("xuong hàm", "xương hàm"),
    ("đuợc", "được"), ("vùng sang mỏng", "vùng sáng mỏng"), ("giãn nỡ", "giãn nở"), ("ôm bong", "ôm bóng"),
    ("kiểm sóat", "kiểm soát"), ("sinh ly dưới", "sinh lý dưới"), ("sở thấy", "sờ thấy"),
    ("Tigeursted", "Tigerstedt"), ("kết hợp máu ngoài ổ mắt", "kết hợp mấu ngoài ổ mắt"),
    ("lấu máu tụ, cách mảnh xương", "lấy máu tụ, các mảnh xương"), ("ổ gãy,làm sạch", "ổ gãy, làm sạch"),
    ("hoại xương ghép", "hoại tử xương ghép"), ("răng dưới răng dưới", "răng dưới"), ("dạmg", "dạng"),
    ("Bọc lộ", "Bộc lộ"), ("dưỡi lưỡi", "dưới lưỡi"), ("hoặc hoặc", "hoặc"), ("Kiếm tra", "Kiểm tra"),
    ("nướt bọt", "nước bọt"), ("khó khắn", "khó khăn"), ("đường rõ tuyến", "đường rò tuyến"),
    ("sụn vạch mũi", "sụn vách mũi"), ("đi qua da. làn môi", "đi qua da, làn môi"), ("Lagenback", "Langenbeck"),
    ("Furllow", "Furlow"), ("bở khe hở", "bờ khe hở"), ("vè thẩm mỹ", "về thẩm mỹ"), ("trườm lạnh", "chườm lạnh"),
    ("toàn độ đường rò", "toàn bộ đường rò"), ("kết kết hợp", "kết hợp"), ("phần phần lồi cầu", "phần lồi cầu"),
    ("thái hóa biến dạng", "thoái hóa biến dạng"), ("xương vun,", "xương vụn,"), ("ngày lập tức", "ngay lập tức"),
    ("impant", "implant"), ("về về phía", "về phía"), ("thủng sàn/ thùng thành", "thủng sàn/ thủng thành"),
    ("phục hổi", "phục hồi"), ("thông thương không tiếp cận", "thông thường không tiếp cận"),
    ("Đặt đế cao su", "Đặt đê cao su"), ("tái tại hình thể", "tái tạo hình thể"), ("đaum không", "đau, không"),
    ("di tật bẩm sinh", "dị tật bẩm sinh"), ("phát song siêu âm", "phát sóng siêu âm"),
    ("đi làm với phản ứng", "đi kèm với phản ứng"), ("haemophillia", "haemophilia"),
    ("Tắt đèn ghế nha. giảm", "Tắt đèn ghế nha, giảm"), ("bị bị bong", "bị bong"), ("chỉnh sữa phục hình", "chỉnh sửa phục hình"),
    ("đến Trung bình", "đến trung bình"), ("cơ cơ bướm", "cơ bướm"), ("tầng mặt giữa. và liên quan", "tầng mặt giữa và liên quan"),
    ("a.. Lâm sàng", "a. Lâm sàng"), ("a..Lâm sàng", "a. Lâm sàng"),
    ("- 4.2.5. Hàm toàn bộ phủ", "2.5. Hàm toàn bộ phủ"),
    ("viêm quanh cuống răng Quá trình", "viêm quanh cuống răng. Quá trình"),
    ("sơi tạo keo", "sợi tạo keo"),
    ("ở vùng trung mô ở vùng quanh răng", "ở vùng quanh răng"),
    ("gianh giới", "ranh giới"),
    ("khối cản tương đối", "khối cản quang tương đối"),
    ("1. Tiên lương", "1. Tiên lượng"),
    ("trị trí giải phẫu", "vị trí giải phẫu"),
    ("sàn ổ mắt phục bao gồm", "sàn ổ mắt bao gồm"),
    ("dưới hàm kỹ thuật phẫu thuật", "dưới hàm là kỹ thuật phẫu thuật"),
    ("tuyến nước dưới hàm", "tuyến nước bọt dưới hàm"),
    ("nhắm tái tạo", "nhằm tái tạo"),
    ("nếu lấy hoặc mảnh mô", "nếu lấy mảnh mô"),
    ("kít khít", "khít sát"),
    ("điều trị trị viêm", "điều trị viêm"),
    ("(nếu cần)..", "(nếu cần)."),
    ("như biển dạng cánh mũi", "như biến dạng cánh mũi"),
    ("6.4. Bước 4: Thiết kế & rạch da vùng nhận.", "6.4. Bước 4: Thiết kế & rạch da vùng cho."),
    ("Streptococus mutans", "Streptococcus mutans"),
    ("- Triệu chứng cơ năng Đau:", "- Triệu chứng cơ năng: Đau:"),
    ("như nóng,lạnh, chua, ngọt", "như nóng, lạnh, chua, ngọt"),
    ("Có lỗ sâu, Có tổn thương", "Có lỗ sâu, có tổn thương"),
    ("chiều ngang và chiều đứng Đóng khoảng nhổ răng.", "chiều ngang và chiều đứng. Đóng khoảng nhổ răng."),
    ("- Loại bỏ điểm chạm sớm Đeo khí cụ loại bỏ thói quen xấu", "- Loại bỏ điểm chạm sớm.\n- Đeo khí cụ loại bỏ thói quen xấu."),
    ("nguyên nhân.Thử tủy", "nguyên nhân. Thử tủy"),
    ("- X quang thường quy Thường là", "- X quang thường quy: Thường là"),
    ("- ≥ 2 tuổi thấy u xơ thần kinh", "- ≥ 2 u xơ thần kinh"),
    ("- ≥ 6 tuổi thường thấy dát cà phê sữa", "- ≥ 6 dát cà phê sữa"),
    ("cung Tiguersted", "cung Tigerstedt"),
    ("từ 4- 6 tuần Điều trị toàn thân:", "từ 4-6 tuần.\n- Điều trị toàn thân:"),
    ("ngoằn nghèo", "ngoằn ngoèo"),
    ("Che tủy răng chân răng", "Che tủy chân răng"),
]

BODY_REGEX_PATCHES: dict[str, list[tuple[str, str]]] = {
    "BYT3108_B21_P03": [(r"Loại bỏ điểm chạm sớm\s+Đeo khí cụ loại bỏ thói quen xấu", "Loại bỏ điểm chạm sớm.\n- Đeo khí cụ loại bỏ thói quen xấu.")],
    "BYT3108_B54": [(r"từ 4-\s*6 tuần\s+Điều trị toàn thân:", "từ 4-6 tuần.\n- Điều trị toàn thân:")],
}

BODY_PATCHES: dict[str, list[tuple[str, str]]] = {
    "BYT3634_QT080": [("\n- Người bệnh có bất thường vùng sụn sườn, mắc các bệnh lý về vùng cho.", "")],
    "BYT3108_B16_P01": [("- Xương hàm dưới ở vị trí bình thường\n+ Số đo góc SNB giảm.", "- Xương hàm dưới lùi sau\n+ Số đo góc SNB giảm.")],
    "BYT3634_QT237": [("côn bạc, Gutta Percha,\n- Chốt, dị vật hay sỏi tủy:", "côn bạc, Gutta Percha, chốt, dị vật hay sỏi tủy.")],
    "BYT3634_QT259": [("\n\n2.2. Tại chỗ\n\n", "\n\n3.2. Tại chỗ\n\n")],
}

TITLE_OVERRIDES = {
    "BYT3634_QT064": "Quy trình kỹ thuật phẫu thuật vi phẫu tạo hình khuyết hổng vùng hàm mặt bằng vạt phần mềm",
    "BYT3634_QT114": "Quy trình kỹ thuật bơm rửa nội khớp thái dương hàm",
    "BYT3634_QT276": "Quy trình kỹ thuật đặt khí cụ cố định duy trì kết quả nắn chỉnh răng",
    "BYT3635_QT23": "Quy trình kỹ thuật siết lại vít phục hình implant nha khoa bị lỏng",
    "BYT3634_QT213_P01": "Đại cương, chỉ định, chống chỉ định và thận trọng của quy trình kỹ thuật điều trị nội nha lại",
    "BYT3634_QT213_P02": "Các bước tiến hành, theo dõi và xử trí tai biến của quy trình kỹ thuật điều trị nội nha lại",
}

LINE_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"SpO\s*\.v\.v\.\)\.\s*2"), "SpO2 v.v.)."),
    (re.compile(r"[\u200b\u00ad\ufeff]"), ""),
    (re.compile(r"\.v\.v\.(?=[A-ZĐÀ-Ỹ])"), ".v.v. "),
    (re.compile(r"(?<=\.)\s+-\s*$"), ""),
    (re.compile(r"Loại bỏ điểm chạm sớm\s+Đeo khí cụ loại bỏ thói quen xấu$"), "Loại bỏ điểm chạm sớm.\n- Đeo khí cụ loại bỏ thói quen xấu."),
    (re.compile(r"từ 4-\s*6 tuần\s+Điều trị toàn thân:"), "từ 4-6 tuần.\n- Điều trị toàn thân:"),
] + [(re.compile(re.escape(a)), b) for a, b in _PHRASE_FIXES]


def clean_line(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    for pat, rep in LINE_FIXES:
        s = pat.sub(rep, s)
    s = re.sub(r"^([IVX]+)\.(?=[A-ZĐÀ-Ỹ])", r"\1. ", s)
    s = re.sub(r"^(\d+(?:\.\d+)*)\.(?=[A-ZĐÀ-Ỹ])", r"\1. ", s)
    return s.rstrip()


_TERMINAL = (".", ":", ";", "!", "?", "…", ")", "]")


def fix_lines(lines: list[str]) -> list[str]:
    """Join a lowercase-start bullet onto the previous unfinished bullet line (PDF glyph '+' repeated on wrap)."""
    out: list[str] = []
    for ln in lines:
        if (out and re.match(r"^[+\-•]\s+[a-zà-ỹ]", ln) and out[-1][:1] in "+-•"
                and not out[-1].rstrip().endswith(_TERMINAL)):
            out[-1] = out[-1].rstrip() + " " + re.sub(r"^[+\-•]\s+", "", ln)
        else:
            out.append(ln)
    return out


# --------------------------------------------------------------------------------------
# Table -> natural Vietnamese bullets
# --------------------------------------------------------------------------------------
def to_grid(table_data) -> list[list[str]]:
    cells = table_data.cells
    n_rows = max(c.row for c in cells) + 1
    n_cols = max(c.column for c in cells) + 1
    grid = [["" for _ in range(n_cols)] for _ in range(n_rows)]
    for c in cells:
        txt = " ".join(c.text.split())
        if txt and not grid[c.row][c.column]:
            grid[c.row][c.column] = txt
    return grid


SYMBOLS = {"+": "có", "-": "không", "+/-": "có hoặc không", "(+)": "dương tính", "(-)": "âm tính"}


def val(v: str) -> str:
    v = v.strip()
    if v in SYMBOLS:
        v = SYMBOLS[v]
    v = re.sub(r"(^|\s)-\s+(?=[A-ZĐÀ-Ỹ])", r"\1", v).strip()
    v = re.sub(r"\s+:", ":", v)
    if v and v[-1] not in ".!?…:;":
        v += "."
    return v


def norm_colon(s: str) -> str:
    return re.sub(r"\s+:\s*", ": ", s).strip()


PACKED_LABELS = [
    "Có mảng bám răng", "Thay đổi màu sắc lợi", "Thay đổi hình thể lợi", "Chảy máu lợi",
    "Tăng tiết dịch lợi", "Mất bám dính quanh răng", "Túi lợi bệnh lý", "Tiêu xương ổ răng",
]


def render_table(grid: list[list[str]]) -> str:
    hdr = grid[0]
    lines: list[str] = []
    if hdr == ["T", "N", "M"]:
        names = ["Phân loại khối u nguyên phát (T):", "Phân loại hạch vùng (N):", "Phân loại di căn xa (M):"]
        for ci, name in enumerate(names):
            lines.append(name)
            for row in grid[1:]:
                cell = row[ci].strip()
                if cell and cell != "-":
                    lines.append("- " + norm_colon(cell))
            lines.append("")
        return "\n".join(lines).strip()
    if hdr == ["Giai đoạn", "T", "N", "M"]:
        order: list[str] = []
        by_stage: dict[str, list[str]] = defaultdict(list)
        for row in grid[1:]:
            st = row[0].strip()
            if st not in by_stage:
                order.append(st)
            n = row[2].replace(",", " hoặc ")
            by_stage[st].append(f"{row[1]}, {n}, {row[3]}")
        lines.append("Phân giai đoạn bệnh theo hệ thống TNM:")
        for st in order:
            combos = by_stage[st]
            body = combos[0] if len(combos) == 1 else "; ".join(combos[:-1]) + "; hoặc " + combos[-1]
            lines.append(f"- Giai đoạn {st}: {body}.")
        return "\n".join(lines)
    if hdr == ["Giai đoạn", "Thời gian sống sau 5 năm"]:
        lines.append("Tiên lượng theo giai đoạn bệnh:")
        for row in grid[1:]:
            pct = re.sub(r"\s+%", "%", row[1])
            lines.append(f"- Giai đoạn {row[0]}: tỷ lệ sống sau 5 năm là {pct}.")
        return "\n".join(lines)
    if len(grid) == 2 and hdr[0] == "Triệu chứng" and grid[1][0].startswith("Có mảng bám răng"):
        joined = " ".join(PACKED_LABELS)
        assert grid[1][0] == joined, f"Packed labels mismatch: {grid[1][0]!r}"
        m1, m2 = grid[1][1].split(), grid[1][2].split()
        assert len(m1) == len(m2) == len(PACKED_LABELS), (m1, m2)
        lines.append(f"So sánh dấu hiệu giữa {hdr[1].lower()} và {hdr[2].lower()}:")
        for lab, a, b in zip(PACKED_LABELS, m1, m2):
            lines.append(f"- {lab}: {hdr[1]}: {SYMBOLS[a]}. {hdr[2]}: {SYMBOLS[b]}.")
        return "\n".join(lines)
    # Generic differential-diagnosis table: row label + one clause per column
    cols = hdr[1:]
    for row in grid[1:]:
        label = row[0].strip(" :")
        parts = []
        for h, v in zip(cols, row[1:]):
            parts.append(f"{h}: {val(v)}" if h else val(v))
        lines.append(f"- {label}: " + " ".join(parts))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Items -> blocks (stitch page-split tables, drop table lead-in stubs) -> text
# --------------------------------------------------------------------------------------
STUB_RE = re.compile(r"^[-+*•]?\s*(?:Giai đoạn|Các mức độ)\s*:\s*-?$", re.IGNORECASE)


def build_blocks(items: list[dict]) -> list[dict]:
    blocks: list[dict] = []
    for it in items:
        if it["kind"] == "table":
            grid = to_grid(it["table"].data)
            prev = blocks[-1] if blocks else None
            if prev and prev["kind"] == "table" and prev["grid"][0] == grid[0] and prev["sub_path"] == it["sub_path"]:
                if grid[1][0][:1].islower():  # continuation of last row across the page break
                    for ci in range(len(grid[0])):
                        prev["grid"][-1][ci] = (prev["grid"][-1][ci] + " " + grid[1][ci]).strip()
                    prev["grid"].extend(grid[2:])
                else:
                    prev["grid"].extend(grid[1:])
                prev["locators"].extend(it["locators"])
                prev["stitched"] = True
            else:
                blocks.append({"kind": "table", "sub_path": list(it["sub_path"]), "grid": grid,
                               "locators": list(it["locators"]), "stitched": False})
        else:
            blocks.append({"kind": "text", "sub_path": list(it["sub_path"]), "text": it["text"],
                           "locators": list(it["locators"])})
    # drop stubs immediately followed by a table
    out: list[dict] = []
    for i, b in enumerate(blocks):
        if b["kind"] == "text" and STUB_RE.match(b["text"].strip()) and i + 1 < len(blocks) and blocks[i + 1]["kind"] == "table":
            continue
        out.append(b)
    return out


def render_blocks(blocks: list[dict]) -> str:
    parts: list[str] = []
    prev: list[str] = []
    seen_numbered: set[str] = set()

    def emit_headings(sp: list[str]) -> None:
        nonlocal prev
        c = 0
        while c < len(prev) and c < len(sp) and prev[c] == sp[c]:
            c += 1
        for lvl in range(c, len(sp)):
            h = clean_line(pretty_heading(sp[lvl], lvl))
            if roman_of(sp) in ("IV", "V", "VI") and re.match(r"^\d+\.\s+Chẩn đoán", h):
                continue
            if re.match(r"^\d+(?:\.\d+)+\.?\s", h):
                if h in seen_numbered:  # same numbered heading twice in one Parent = hierarchy artifact
                    continue
                seen_numbered.add(h)
            parts.append(h)

    for b in blocks:
        sp = b["sub_path"]
        if b["kind"] == "table":
            emit_headings(sp)
            prev = sp
            parts.append(clean_line(render_table(b["grid"])))
            continue
        txt = b["text"]
        if txt.startswith("\x01"):
            emit_headings(sp[:-1])
            prev = sp
            body = txt[1:]
        else:
            emit_headings(sp)
            prev = sp
            body = txt
        body_lines = [clean_line(ln) for ln in body.splitlines() if ln.strip()]
        body_lines = fix_lines(body_lines)
        body = "\n".join(body_lines)
        if body:
            parts.append(body)
    text = "\n\n".join(p for p in parts if p.strip())
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def pages_of(blocks: list[dict]) -> str:
    pgs = [l.pdf_page for b in blocks for l in b["locators"] if getattr(l, "pdf_page", None)]
    if not pgs:
        return ""
    lo, hi = min(pgs), max(pgs)
    return str(lo) if lo == hi else f"{lo}-{hi}"


# --------------------------------------------------------------------------------------
# Titles for parents / splits
# --------------------------------------------------------------------------------------
def join_vi(words: list[str]) -> str:
    if len(words) == 1:
        return words[0]
    return ", ".join(words[:-1]) + " và " + words[-1]


def roman_of(sub_path: list[str]) -> str | None:
    if not sub_path:
        return None
    m = re.match(r"^(VI|IV|V|III|II|I)(?:\.|\s)", sub_path[0].strip())
    return m.group(1) if m else None


def tail_title(blocks: list[dict], disease: str) -> str:
    heads = " ".join(b["sub_path"][0].upper() for b in blocks if b["sub_path"])
    kws = []
    for key, label in [("ĐIỀU TRỊ", "điều trị"), ("TIÊN LƯỢNG", "tiên lượng"), ("BIẾN CHỨNG", "biến chứng"), ("PHÒNG BỆNH", "phòng bệnh")]:
        if key in heads:
            kws.append(label)
    return f"{cap_first(join_vi(kws))} của {disease}"


def split_parents(doc_id: str, num: int, disease: str, blocks: list[dict]) -> list[tuple[str, str, list[dict]]]:
    """Return list of (suffix, title, blocks)."""
    if doc_id == "BYT-3108-2015" and num == SPLIT_3108_SPECIAL5:
        groups5: list[list[dict]] = [[], [], []]
        for b in blocks:
            r = roman_of(b["sub_path"]) or "I"
            if r in ("I", "II"):
                groups5[0].append(b)
            elif r == "III":
                (groups5[0] if re.match(r"^1\.", b["sub_path"][1].strip()) else groups5[1]).append(b) if len(b["sub_path"]) > 1 else groups5[0].append(b)
            else:
                groups5[2].append(b)
        assert all(groups5), "Empty split group for BYT-3108 #5"
        titles5 = ["Định nghĩa, nguyên nhân và chẩn đoán viêm tủy răng sữa có hồi phục",
                   "Chẩn đoán xác định và chẩn đoán phân biệt viêm tủy răng sữa không hồi phục",
                   "Điều trị, tiên lượng, biến chứng và phòng bệnh của viêm tủy răng sữa"]
        return [(f"_P{i+1:02d}", t, g) for i, (t, g) in enumerate(zip(titles5, groups5))]
    if doc_id == "BYT-3108-2015" and num in SPLIT_3108_TWO | SPLIT_3108_THREE:
        two = num in SPLIT_3108_TWO
        groups: list[list[dict]] = [[] for _ in range(2 if two else 3)]
        for b in blocks:
            r = roman_of(b["sub_path"]) or "I"
            if two:
                idx = 0 if r in ("I", "II", "III") else 1
            else:
                idx = 0 if r in ("I", "II") else (1 if r == "III" else 2)
            groups[idx].append(b)
        assert all(groups), f"Empty split group for {doc_id} #{num}"
        if two:
            titles = [f"Định nghĩa, nguyên nhân và chẩn đoán của {disease}", tail_title(groups[1], disease)]
        else:
            titles = [f"Định nghĩa và nguyên nhân của {disease}",
                      f"Chẩn đoán và chẩn đoán phân biệt của {disease}",
                      tail_title(groups[2], disease)]
        return [(f"_P{i+1:02d}", t, g) for i, (t, g) in enumerate(zip(titles, groups))]
    if doc_id == "BYT-3634-2025" and num in SPLIT_3634:
        g0, g1 = [], []
        for b in blocks:
            m = re.match(r"^(\d+)\.", b["sub_path"][0]) if b["sub_path"] else None
            n = int(m.group(1)) if m else 1
            (g0 if n <= 4 else g1).append(b)
        assert g0 and g1
        return [("_P01", f"Đại cương, chỉ định, chống chỉ định và thận trọng của quy trình kỹ thuật {disease}", g0),
                ("_P02", f"Các bước tiến hành, theo dõi và xử trí tai biến của quy trình kỹ thuật {disease}", g1)]
    cfg = DOC_CFG[doc_id]
    if cfg["kind"] == "disease":
        title = f"Hướng dẫn chẩn đoán và điều trị {disease}"
    else:
        title = f"Quy trình kỹ thuật {disease}"
    return [("", title, blocks)]


def _old_main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
    docs = [PublicDocument.model_validate(json.loads(l)) for l in RAW_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]

    parents: list[dict[str, Any]] = []
    stitched_tables = 0
    total_tables = 0
    for doc in docs:
        cfg = DOC_CFG[doc.document_id]
        grouped, _stats = bc._extract_ordered_items(doc.sections)
        for top_title, _top_loc, items in grouped:
            num, name = strip_number(top_title)
            disease = sentence_case(name)
            blocks = build_blocks(items)
            stitched_tables += sum(1 for b in blocks if b["kind"] == "table" and b["stitched"])
            total_tables += sum(1 for b in blocks if b["kind"] == "table")
            for suffix, title, part_blocks in split_parents(doc.document_id, num, disease, blocks):
                title = cap_first(title)
                body = render_blocks(part_blocks)
                content = f"{title}\n\n{body}"
                parents.append({
                    "parent_id": f"{cfg['prefix']}{num:0{cfg['digits']}d}{suffix}",
                    "book": "BYT",
                    "book_title": doc.title,
                    "chapter_id": doc.document_id,
                    "pages": pages_of(part_blocks),
                    "title": title,
                    "e5_tokens": len(tok.encode(content, add_special_tokens=False)),
                    "content": content,
                    "source": "byt",
                    "document_id": doc.document_id,
                    "decision_number": (doc.source_metadata or {}).get("decision_number", ""),
                    "original_title": top_title,
                    "source_url": doc.source_url or "",
                })

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for p in parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    # ---- stats & hygiene ----
    print(f"BYT BUILT: {len(parents)} Parents | tables={total_tables} (stitched merged tables={stitched_tables})")
    for did in DOC_CFG:
        t = sorted(p["e5_tokens"] for p in parents if p["document_id"] == did)
        print(f"  {did}: n={len(t)} min={t[0]} med={t[len(t)//2]} p90={t[int(len(t)*0.9)]} max={t[-1]} >1450={sum(x>1450 for x in t)}")
    bad = {
        "pipes": [p["parent_id"] for p in parents if "|" in p["content"]],
        "gt_artifacts": [p["parent_id"] for p in parents if re.search(r"[A-ZĐÀ-Ỹa-zà-ỹ0-9]\s>\s[A-ZĐÀ-Ỹa-zà-ỹ0-9]", p["content"].replace("<", "").replace("&gt;", ""))
                         and re.search(r"^.* > .*:$", p["content"], re.M)],
        "empty": [p["parent_id"] for p in parents if len(p["content"].split("\n\n", 1)[-1].strip()) < 20],
        "title_dash": [p["title"] for p in parents if re.search(r"\s[—–-]\s", p["title"])],
        "title_slash": [p["title"] for p in parents if "/" in p["title"]],
        "title_paren": [p["title"] for p in parents if "(" in p["title"]],
        "title_hyphen": [p["title"] for p in parents if "-" in p["title"]],
        "title_caps": [p["title"] for p in parents if re.search(r"[A-ZĐÀ-Ỹ]{4,}", p["title"])],
        "dup_ids": [pid for pid in {p["parent_id"] for p in parents} if sum(1 for p in parents if p["parent_id"] == pid) > 1],
    }
    print("HYGIENE:", {k: len(v) for k, v in bad.items()})
    for k, v in bad.items():
        if v:
            print(f"  {k}: {v[:10]}")


# (old main kept above as _old_main for reference; the lossless raw-PDF main is below)

# ======================================================================================
# LOSSLESS RAW-PDF LOADERS (public_v1 corpus dropped single-line numbered items)
# ======================================================================================
import tempfile  # noqa: E402
from collections import Counter  # noqa: E402

import pypdfium2 as pdfium  # noqa: E402
import src.data.sources.byt as byt_mod  # noqa: E402
from src.data.public_schema import DocumentBuilder  # noqa: E402

RAW_BYT = REPO / "data/raw/public_v1/byt"
PDF_FILES = {
    "BYT-3108-2015": RAW_BYT / "c29148959e5f7205958251050f787e1c46af87decf684ce0b909bad753c266a4.pdf",
    "BYT-3634-2025": RAW_BYT / "5c9c4c664fa53f93e9a17c3f8c430b73b1376a96de8796759ec8d2a24310f5d1.pdf",
    "BYT-3635-2025": RAW_BYT / "4016b73afa75d738cd3b4bde238093bae8d5b95e1dbdfec2b4401eb7ae0b71c6.pdf",
}
SPECS = {s["document_id"]: s for s in byt_mod._BYT_SPECS}
PROC_RANGE = {"BYT-3634-2025": (54, 1119, 320), "BYT-3635-2025": (13, 131, 40)}

SECTION_NAMES = {1: "Đại cương", 2: "Chỉ định", 3: "Chống chỉ định", 4: "Thận trọng",
                 6: "Tiến hành QTKT", 7: "Theo dõi và xử trí tai biến"}


def parse_3108_lossless():
    """parse_byt on the raw PDF, but keep single-line 'a. Label: text' items that the builder would prune."""
    orig_finish = DocumentBuilder.finish_sections

    def finish_keep_inline(self):
        children = {s.parent_section_id for s in self.sections if s.parent_section_id}
        for s in self.sections:
            if not s.blocks and s.section_id not in children:
                m = re.match(r"^((?:[a-z]|\d+(?:\.\d+)*)\.\s+[^:]{1,70}):\s*(\S.*)$", s.title)
                if m:
                    label, rest = m.group(1).strip(), m.group(2).strip()
                    s.title = label
                    s.heading_path = list(s.heading_path[:-1]) + [label]
                    self.block(s, "paragraph", rest, s.locator)
                elif re.match(r"^[a-z]\.\s+[A-ZĐÀ-Ỹ].{30,}\.$", s.title):
                    # whole single-line lettered sentence (e.g. 'd. Trong một số trường hợp ...') is body text, not a heading
                    text = s.title
                    s.title = ""
                    s.heading_path = list(s.heading_path[:-1])
                    self.block(s, "paragraph", text, s.locator)
        return orig_finish(self)

    DocumentBuilder.finish_sections = finish_keep_inline
    orig_heading_level = byt_mod.heading_level

    def heading_level_norm(text, bold, *args, **kwargs):
        # Numbering glued to the title ('1.2.Cận lâm sàng', 'c.Thiết lập', 'II.NGUYÊN NHÂN', 'V TIÊN LƯỢNG') is still a heading
        t = re.sub(r"^((?:[IVX]+|\d+(?:\s*\.\s*\d+)*|[a-z])\.)(?=[A-ZĐÀ-Ỹ])", r"\1 ", text)
        t = re.sub(r"^(I{1,3}|IV|V|VI)\s+(?=[A-ZĐÀ-Ỹ][A-ZĐÀ-Ỹ ]+$)", r"\1. ", t)
        return orig_heading_level(t, bold, *args, **kwargs)

    byt_mod.heading_level = heading_level_norm
    try:
        with tempfile.TemporaryDirectory() as tmp:
            doc = byt_mod.parse_byt(PDF_FILES["BYT-3108-2015"], tmp)
        _roman_fix = re.compile(r"^(VI|IV|V|III|II|I)\s+(?=[A-ZĐÀ-Ỹ][A-ZĐÀ-Ỹ ]+$)")
        for s in doc.sections:
            s.title = _roman_fix.sub(r"\1. ", s.title)
            s.heading_path = [_roman_fix.sub(r"\1. ", h) for h in s.heading_path]
        return doc
    finally:
        DocumentBuilder.finish_sections = orig_finish
        byt_mod.heading_level = orig_heading_level


def read_pdf_lines(pdf_path: Path, lo: int, hi: int) -> list[tuple[int, str]]:
    doc = pdfium.PdfDocument(str(pdf_path))
    out: list[tuple[int, str]] = []
    for pn in range(lo, hi + 1):
        tp = doc[pn - 1].get_textpage()
        txt = tp.get_text_range()
        tp.close()
        txt = unicodedata.normalize("NFC", txt.replace("ƣ", "ư").replace("Ƣ", "Ư"))
        txt = txt.replace("\ufffe", "-").replace("\uffff", "")
        pl = [re.sub(r"\s+", " ", ln).strip() for ln in txt.splitlines()]
        pl = [ln for ln in pl if ln]
        if pl and pl[0].isdigit():
            pl = pl[1:]
        out.extend((pn, ln) for ln in pl)
    doc.close()
    return out


def split_procedures(lines: list[tuple[int, str]], expected: int) -> list[dict]:
    procs: list[dict] = []
    cur: dict | None = None
    next_num = 1
    i = 0
    while i < len(lines):
        pn, ln = lines[i]
        letters = [c for c in ln if c.isalpha()]
        is_caps = bool(letters) and sum(c.isupper() for c in letters) / len(letters) >= 0.85
        if is_caps and re.match(rf"^{next_num}\s*\.\s*[A-ZĐÀ-Ỹ]", ln):
            look = [lines[j][1] for j in range(i + 1, min(i + 8, len(lines)))]
            dc = next((k for k, s in enumerate(look) if re.match(r"^1\s*\.\s*ĐẠI CƯƠNG\b", s, re.I)), None)
            if dc is not None:
                if cur is not None:
                    procs.append(cur)
                cur = {"num": next_num, "title": " ".join([ln] + look[:dc]), "lines": []}
                next_num += 1
                i = i + 1 + dc
                continue
        if cur is not None:
            cur["lines"].append((pn, ln))
        i += 1
    if cur is not None:
        procs.append(cur)
    assert len(procs) == expected, f"Parsed {len(procs)} procedures, expected {expected}"
    return procs


TOP_RE = re.compile(r"^([1-7])\s*\.\s*([A-ZĐÀ-Ỹ][A-ZĐÀ-Ỹ ,]*)\.?$")
BLOCK_START_RE = re.compile(
    r"^(?:[1-7]\s*\.\s*[A-ZĐÀ-Ỹ]|\d+(?:\.\d+)+\.?\s*[A-ZĐÀ-Ỹ]|[a-z]\.\s+[A-ZĐÀ-Ỹ]|[-+•*]\s|TÀI LIỆU THAM KHẢO)"
)
SUBHEAD_RE = re.compile(r"^\d+(?:\.\d+)+\.?\s*[A-ZĐÀ-Ỹ]")


def _is_pure_heading(ln: str) -> bool:
    if TOP_RE.match(ln) or ln.upper() == "TÀI LIỆU THAM KHẢO":
        return True
    return bool(SUBHEAD_RE.match(ln)) and ":" not in ln and len(ln) < 70


def unwrap_proc_lines(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for pn, ln in lines:
        ln = re.sub(r"^(\d+(?:\.\d+)*\.)(?=[A-ZĐÀ-Ỹ])", r"\1 ", ln)
        if out and ln.startswith("+ NaCl"):
            out[-1] = (out[-1][0], out[-1][1] + " " + ln)
            continue
        if out:
            prev_pn, prev = out[-1]
            if (not BLOCK_START_RE.match(ln) and not _is_pure_heading(prev)
                    and (ln[:1].islower() or (not prev.endswith(_TERMINAL) and len(prev) >= 70))):
                out[-1] = (prev_pn, prev + " " + ln)
                continue
        out.append((pn, ln))
    return out


def build_proc_sections(pr: dict) -> list[dict]:
    logical = unwrap_proc_lines(pr["lines"])
    sections: list[dict] = []
    cur: dict | None = None
    skip = False
    in_refs = False
    last_n = 0
    for pn, ln in logical:
        if ln.upper() == "TÀI LIỆU THAM KHẢO":
            skip, cur, in_refs = True, None, True
            continue
        m = TOP_RE.match(ln)
        if m and ln.upper() == ln:
            n = int(m.group(1))
            last_n = max(last_n, n)
            if n == 5:
                skip, cur = True, None
                continue
            skip = False
            cur = {"n": n, "head": f"{n}. {SECTION_NAMES.get(n) or cap_first(sentence_case(m.group(2)))}",
                   "lines": [], "pages": [pn]}
            sections.append(cur)
            continue
        # Sub-numbered line (e.g. '5.1.', '6.3.') whose top heading is missing in the PDF: infer the section
        ms = re.match(r"^(\d)\s*\.\s*\d+\s*\.?\s", ln)
        if ms and not in_refs and int(ms.group(1)) > last_n:
            sn = int(ms.group(1))
            last_n = sn
            if sn == 5:
                skip, cur = True, None
                continue
            if sn in SECTION_NAMES:
                skip = False
                cur = {"n": sn, "head": f"{sn}. {SECTION_NAMES[sn]}", "lines": [], "pages": [pn]}
                sections.append(cur)
        if ln.strip() == "CHỐNG CHỈ ĐỊNH":
            continue
        if skip or cur is None or bc._CLERICAL_LINE_RE.match(ln):
            continue
        cur["lines"].append(ln)
        cur["pages"].append(pn)
    for s in sections:
        chunks: list[str] = []
        prev_bullet = False
        for ln in s["lines"]:
            ln = clean_line(ln)
            is_bullet = bool(re.match(r"^[-+•*]\s", ln))
            if chunks and is_bullet and prev_bullet:
                chunks[-1] += "\n" + ln
            else:
                chunks.append(ln)
            prev_bullet = is_bullet
        s["text"] = "\n\n".join(chunks)
    return [s for s in sections if s["text"].strip()]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
    parents: list[dict[str, Any]] = []

    def add(doc_id: str, num: int, orig_title: str, suffix: str, title: str, body: str, pages: str) -> None:
        cfg = DOC_CFG[doc_id]
        spec = SPECS[doc_id]
        pid = f"{cfg['prefix']}{num:0{cfg['digits']}d}{suffix}"
        title = TITLE_OVERRIDES.get(pid, cap_first(title))
        for old, new in BODY_PATCHES.get(pid, []):
            assert old in body, f"BODY_PATCH not found in {pid}: {old!r}"
            body = body.replace(old, new)
        for pat, new in BODY_REGEX_PATCHES.get(pid, []):
            body, n_sub = re.subn(pat, new, body)
            assert n_sub == 1, f"BODY_REGEX_PATCH hit {n_sub}x in {pid}: {pat!r}"
        content = f"{title}\n\n{body}"
        parents.append({
            "parent_id": pid,
            "book": "BYT",
            "book_title": spec["title"],
            "chapter_id": doc_id,
            "pages": pages,
            "title": title,
            "e5_tokens": len(tok.encode(content, add_special_tokens=False)),
            "content": content,
            "source": "byt",
            "document_id": doc_id,
            "decision_number": spec["decision_number"],
            "original_title": orig_title,
            "source_url": spec["source_url"],
        })

    # ---------- BYT-3108-2015 (parse_byt on raw PDF, inline items kept) ----------
    doc31 = parse_3108_lossless()
    orig_hl = bc._heading_level

    def depth_heading_level(line: str) -> int:
        clean = " ".join(line.split())
        if bc._ROMAN_HEADING_RE.match(clean) or bc._UPPER_NUM_HEADING_RE.match(clean) or clean.upper() == "TÀI LIỆU THAM KHẢO":
            return 1
        m = re.match(r"^(\d+(?:\s*\.\s*\d+)*)\s*\.?\s*[A-ZĐÀ-Ỹ]", clean)
        if m:
            return 2 + m.group(1).count(".")  # '3.' -> 2, '3.1.' -> 3, '3.1.1' -> 4 (deeper never pops its parent)
        if bc._ALPHA_HEADING_RE.match(clean):
            return 9
        return 2

    bc._heading_level = depth_heading_level
    try:
        grouped, _ = bc._extract_ordered_items(doc31.sections)
    finally:
        bc._heading_level = orig_hl
    assert len(grouped) == 57, f"BYT-3108 diseases={len(grouped)}"
    total_tables = stitched = 0
    for top_title, _loc, items in grouped:
        num, name = strip_number(top_title)
        disease = sentence_case(name)
        blocks = build_blocks(items)
        total_tables += sum(1 for b in blocks if b["kind"] == "table")
        stitched += sum(1 for b in blocks if b["kind"] == "table" and b["stitched"])
        for suffix, title, part in split_parents("BYT-3108-2015", num, disease, blocks):
            add("BYT-3108-2015", num, top_title, suffix, title, render_blocks(part), pages_of(part))

    # ---------- BYT-3634 / BYT-3635 (pypdfium2 text of raw PDF) ----------
    top_names: Counter = Counter()
    gap_list: list[str] = []
    for doc_id, (lo, hi, expected) in PROC_RANGE.items():
        procs = split_procedures(read_pdf_lines(PDF_FILES[doc_id], lo, hi), expected)
        for pr in procs:
            num, name = strip_number(pr["title"])
            disease = sentence_case(name)
            secs = build_proc_sections(pr)
            for s in secs:
                top_names[(s["n"], s["head"])] += 1
            snums = sorted({int(m.group(1)) for s in secs for ln in s["text"].splitlines()
                            for m in [re.match(r"^6\.(\d+)\.", ln)] if m})
            if snums and len(snums) != max(snums):
                gap_list.append(f"{doc_id}#{num} steps={snums}")
            if doc_id == "BYT-3634-2025" and num in SPLIT_3634:
                g0 = [s for s in secs if s["n"] <= 4]
                g1 = [s for s in secs if s["n"] >= 6]
                assert g0 and g1, f"Empty split group {doc_id}#{num}"
                groups = [("_P01", f"Đại cương, chỉ định, chống chỉ định và thận trọng của quy trình kỹ thuật {disease}", g0),
                          ("_P02", f"Các bước tiến hành, theo dõi và xử trí tai biến của quy trình kỹ thuật {disease}", g1)]
            else:
                groups = [("", f"Quy trình kỹ thuật {disease}", secs)]
            for suffix, title, part in groups:
                body = "\n\n".join(f"{s['head']}\n\n{s['text']}" for s in part)
                pgs = [p for s in part for p in s["pages"]]
                pages = str(min(pgs)) if min(pgs) == max(pgs) else f"{min(pgs)}-{max(pgs)}"
                add(doc_id, num, pr["title"], suffix, title, body, pages)

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for p in parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"BYT BUILT (lossless): {len(parents)} Parents | 3108 tables={total_tables} (stitched={stitched})")
    for did in DOC_CFG:
        t = sorted(p["e5_tokens"] for p in parents if p["document_id"] == did)
        print(f"  {did}: n={len(t)} min={t[0]} med={t[len(t)//2]} p90={t[int(len(t)*0.9)]} max={t[-1]} >1350={sum(x>1350 for x in t)} >1450={sum(x>1450 for x in t)}")
    over = [(p["parent_id"], p["e5_tokens"]) for p in parents if p["e5_tokens"] > 1350]
    print("  >1350:", over)
    print("  top section names:", sorted(top_names.items())[:20])
    print(f"  procedures with 6.x step-number gaps ({len(gap_list)}):", gap_list[:10])
    bad = {
        "pipes": [p["parent_id"] for p in parents if "|" in p["content"]],
        "gt_artifacts": [p["parent_id"] for p in parents if re.search(r"^.* > .*:$", p["content"], re.M)],
        "empty": [p["parent_id"] for p in parents if len(p["content"].split("\n\n", 1)[-1].strip()) < 20],
        "title_dash": [p["title"] for p in parents if re.search(r"\s[—–-]\s", p["title"])],
        "title_slash": [p["title"] for p in parents if "/" in p["title"]],
        "title_paren": [p["title"] for p in parents if "(" in p["title"]],
        "dup_ids": [pid for pid, n in Counter(p["parent_id"] for p in parents).items() if n > 1],
    }
    print("HYGIENE:", {k: len(v) for k, v in bad.items()})
    for k, v in bad.items():
        if v:
            print(f"  {k}: {v[:10]}")


if __name__ == "__main__":
    main()
