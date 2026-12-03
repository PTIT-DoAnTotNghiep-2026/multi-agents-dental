"""Xây dựng Kho Nội Bộ v3 (internal_v3):
- Nhóm A (trực tiếp từ PDF / curated sạch, KHÔNG dùng OCR mới):
  1. RHM1 khop can hoc.pdf (từ 355 chunk đã rà soát ở internal_v2)
  2. Giao_Trinh_Rang_Ham_Mat_YHue.pdf (PyMuPDF words + trích xuất bảng chuẩn tọa độ)
  3. Benh_Hoc_Rang_Mieng_HVQY.pdf (PyMuPDF TCVN3 span-aware + bảng + lọc bỏ phần As2O3 2003)
- Nhóm B (từ OCR neural đã làm sạch watermark, tự lượng giá, và phục hồi 19 bảng):
  4. 747814356-Sach-Chữa-Răng-Nội-Nha-Tập-1
  5. 1009955009-chua-rang-noi-nha-tap-2
  6. 877581452-PHẪU-THUẬT-MIỆNG-GAY-TE-NHỔ-RĂNG-YDS-Tập-1
- Tái sử dụng Hỏi-Đáp bệnh nhân từ 5 bệnh viện RHM (bvrhm_documents.jsonl), lọc bỏ bài thẩm mỹ/chuyên sâu không phù hợp phòng khám.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Optional

import pdfplumber

from src.data.internal_v3_tables import (
    GROUP_B_VERIFIED_TABLES,
    _words_into_y_lines,
    build_table_block,
    extract_pdf_table_rows,
    join_words_by_gap,
)
from src.data.public_chunks import make_chunks, validate_chunk_sources
from src.data.internal_v3_repairs import REPAIR_VERSION, repair_document
from src.data.public_schema import (
    Block,
    DocumentBuilder,
    Locator,
    Processing,
    PublicDocument,
    RawSource,
    make_document,
)
from src.rag.local_embeddings import MODEL, file_sha256

ROOT = Path(__file__).resolve().parents[2]
RAW_INTERNAL = ROOT / "data/raw/internal"
OCR_NEURAL_DIR = ROOT / "data/processed/internal_ocr_neural"

# Các bài Hỏi-Đáp Bệnh viện RHM cần LOẠI BỎ (thẩm mỹ thuần túy, niềng răng, implant/Zygoma, quảng cáo máy, khe hở môi-vòm, gây mê/PONV ngoại trú)
BVRHM_DROP_IDS: dict[str, str] = {
    # Tẩy trắng & làm đẹp màu răng
    "BVRHM-TWHCM-27f16b5a03": "Thẩm mỹ: Tẩy trắng răng",
    "BVRHM-BVRHMHCM-bbd1dd01c1": "Thẩm mỹ: Tẩy trắng răng",
    "BVRHM-BVRHMHCM-84858e8895": "Thẩm mỹ: Tẩy trắng răng (P.2)",
    "BVRHM-BVRHMHCM-018480a78a": "Thẩm mỹ: Tẩy trắng răng (P.1)",
    "BVRHM-BVRHMDN-bc2fd48a03": "Thẩm mỹ: Có nên tẩy trắng răng",
    "BVRHM-BVRHMDN-3b2434d9bd": "Thẩm mỹ: Răng ố vàng",
    "BVRHM-BVRHMDN-d64ab3c7b9": "Thẩm mỹ: Bí quyết làm trắng răng tại nhà",
    "BVRHM-BVRHMDN-2b6326a78b": "Thẩm mỹ: Thói quen khiến răng xỉn màu",
    "BVRHM-BVRHMDN-7961e306aa": "Thẩm mỹ: Làm trắng răng tự nhiên",
    # Mặt dán sứ Veneer & Bọc răng sứ thẩm mỹ (giữ các bài biến chứng viêm lợi/đau/hôi miệng)
    "BVRHM-BVRHMHCM-e92ee9f0ed": "Thẩm mỹ: Bọc răng sứ thay đổi khuôn mặt",
    "BVRHM-BVRHMHCM-a54e2bd6a6": "Thẩm mỹ: Chỉnh răng hô bằng bọc răng sứ",
    "BVRHM-BVRHMHCM-e999f61a2d": "Thẩm mỹ: Làm răng sứ có phải lấy tủy",
    "BVRHM-BVRHMHCM-58d2a02cf7": "Thẩm mỹ: Top 5 loại răng sứ",
    "BVRHM-BVRHMHCM-4cf8a69ace": "Phục hình thẩm mỹ: Cầu răng sứ là gì",
    "BVRHM-BVRHMHCM-43cb8dfc25": "Thẩm mỹ: Làm răng sứ có niềng được không",
    "BVRHM-BVRHMHCM-ae080926e3": "Thẩm mỹ: Có nên làm răng sứ thẩm mỹ",
    "BVRHM-BVRHMHCM-41b9985d50": "Thẩm mỹ: Quy trình làm răng sứ",
    "BVRHM-BVRHMHCM-718b033a1b": "Thẩm mỹ: Mặt dán sứ thực tế",
    "BVRHM-BVRHMHCM-91d5fadb92": "Thẩm mỹ: Khi nào nên dán sứ",
    "BVRHM-BVRHMHCM-7498309b80": "Thẩm mỹ: Mặt dán sứ hồi phục nụ cười",
    "BVRHM-TWHN-306b3380f2": "Thẩm mỹ: Răng sứ nguyên khối",
    "BVRHM-TWHN-4f81200438": "Thẩm mỹ: Mặt dán Veneer",
    "BVRHM-TWHN-78b32e169c": "Thẩm mỹ: Độ bền răng sứ",
    "BVRHM-TWHN-e396ec1a39": "Thẩm mỹ: Khi nào cần làm răng sứ",
    "BVRHM-TWHN-c7141d515f": "Thẩm mỹ: Răng sứ là gì",
    # Niềng răng / Chỉnh nha thẩm mỹ / Cười hở lợi (giữ bài vệ sinh răng khi đeo mắc cài & thói quen xấu gây lệch lạc)
    "BVRHM-BVRHMHCM-866ce14974": "Chỉnh nha: Chỉnh nha tháo lắp",
    "BVRHM-BVRHMHCM-4f5948b7dc": "Chỉnh nha: Chỉnh nha 1 hàm",
    "BVRHM-BVRHMHCM-6914293bce": "Chỉnh nha: Chỉnh nha mắc cài",
    "BVRHM-BVRHMHCM-1eb82e3594": "Chỉnh nha: Máng trong suốt",
    "BVRHM-BVRHMHCM-b41b8decbf": "Chỉnh nha: Chỉnh nha không mắc cài",
    "BVRHM-BVRHMHCM-13cec02ad3": "Chỉnh nha: Răng móm và chỉnh nha",
    "BVRHM-BVRHMHCM-bfb6b05368": "Chỉnh nha: Khi nào chỉnh nha cho trẻ",
    "BVRHM-BVRHMHCM-1848150f2a": "Chỉnh nha: Các phương pháp chỉnh nha",
    "BVRHM-BVRHMHCM-4af151f951": "Chỉnh nha: Phác đồ chỉnh nha số hóa",
    "BVRHM-BVRHMHCM-5107de60cf": "Chỉnh nha: Thẩm mỹ khi niềng răng",
    "BVRHM-BVRHMHCM-d313ce55dc": "Chỉnh nha: Chỉnh hình RHM tổng quan",
    "BVRHM-BVRHMDN-4e427a0e25": "Chỉnh nha: Nắn chỉnh răng (Niềng răng)",
    "BVRHM-TWHN-363f163fb9": "Thẩm mỹ: Điều trị cười hở lợi",
    "BVRHM-TWHN-b1ed97f34a": "Chỉnh nha: Răng móm",
    "BVRHM-TWHN-9e3fa3fc11": "Chỉnh nha: Nắn chỉnh răng người lớn",
    "BVRHM-TWHN-1abe37db07": "Chỉnh nha: Điều trị răng vẩu",
    "BVRHM-TWHN-f03f4fb341": "Chỉnh nha: Lứa tuổi niềng răng",
    "BVRHM-TWHN-1c9f1cb2fe": "Chỉnh nha: Các phương pháp nắn chỉnh",
    # Cấy ghép Implant / Zygoma / All-on-4 / Ghép xương (giữ bài mất răng & hàm giả tháo lắp)
    "BVRHM-TWHCM-0065d37c5e": "Implant: Cấy ghép implant nha khoa",
    "BVRHM-BVRHMHCM-20f2bac457": "Implant: Làm implant có đau không",
    "BVRHM-BVRHMHCM-e533477c27": "Implant: Trồng răng implant & chi phí",
    "BVRHM-BVRHMHCM-d2869ee2c0": "Implant/Phẫu thuật: Ghép xương là gì",
    "BVRHM-BVRHMHCM-f76914e23c": "Implant chuyên sâu: Implant xương gò má",
    "BVRHM-BVRHMHCM-0aa1478d6a": "Implant chuyên sâu: Zygoma implants",
    "BVRHM-BVRHMHCM-ff0f525bbc": "Implant: Đối tượng cấy ghép răng",
    "BVRHM-BVRHMHCM-4fe989efad": "Implant chuyên sâu: All-on-4 / All-on-6",
    "BVRHM-BVRHMHCM-2079ce3f84": "Implant vs Sứ: Trồng sứ hay Implant",
    "BVRHM-BVRHMDN-7c6d758966": "Implant: Ứng dụng cấy ghép trong phục hình",
    "BVRHM-TWHN-0bf66b598a": "Implant: Cấy ghép Implant có đau không",
    "BVRHM-TWHN-7b83c62ab3": "Implant: Có quá già để cấy Implant",
    "BVRHM-TWHN-56c36140f2": "Implant chuyên sâu: Implant toàn hàm",
    "BVRHM-TWHN-08d94021d8": "Implant: Phương pháp cấy ghép Implant",
    "BVRHM-TWHN-b8968325cf": "Implant: Chăm sóc sau cấy Implant",
    "BVRHM-TWHN-e980cd6ebc": "Implant: Nhổ răng bao lâu thì cấy Implant",
    # Chuyên khoa phẫu thuật hàm mặt lớn / Thiết bị / Dịch vụ không phù hợp phòng khám
    "BVRHM-BVRHMHCM-f7b2bf95d1": "Ngoại hàm mặt: Chăm sóc sau PT khe hở vòm miệng",
    "BVRHM-BVRHMHCM-6647164101": "Ngoại hàm mặt: Chăm sóc sau PT khe hở môi",
    "BVRHM-BVRHMHCM-1717278581": "Ngoại hàm mặt: Chăm sóc trẻ khe hở môi-vòm miệng",
    "BVRHM-BVRHMHCM-7ef7a52adf": "Dược lâm sàng ngoại khoa: Quản lý PONV sau phẫu thuật",
    "BVRHM-BVRHMHCM-a452bdf3e7": "Thiết bị: Ứng dụng CBCT",
    "BVRHM-BVRHMHCM-30f71f137e": "Thiết bị: Chụp Conebeam CT",
    "BVRHM-BVRHMHCM-a2f56dc65b": "Chất lượng kém: Bài dịch máy OMFS",
    "BVRHM-BVRHMDN-391f7da457": "Thiết bị: Ứng dụng Laser trong nha khoa",
    "BVRHM-TWHN-e34120ecbb": "Bệnh viện: Gây mê ngoại trú trẻ em",
    "BVRHM-BVRHMDN-5d7d4cb18b": "Trùng lặp: Những thói quen không tốt làm tổn thương răng (đã có bản BV RHM TP.HCM)",
}

TCVN3_LOWER = {
    0xB5: "à", 0xB6: "ả", 0xB7: "ã", 0xB8: "á", 0xB9: "ạ",
    0xA8: "ă", 0xBB: "ằ", 0xBC: "ẳ", 0xBD: "ẵ", 0xBE: "ắ", 0xC6: "ặ",
    0xA9: "â", 0xC7: "ầ", 0xC8: "ẩ", 0xC9: "ẫ", 0xCA: "ấ", 0xCB: "ậ",
    0xAE: "đ",
    0xCC: "è", 0xCE: "ẻ", 0xCF: "ẽ", 0xD0: "é", 0xD1: "ẹ",
    0xAA: "ê", 0xD2: "ề", 0xD3: "ể", 0xD4: "ễ", 0xD5: "ế", 0xD6: "ệ",
    0xD7: "ì", 0xD8: "ỉ", 0xDC: "ĩ", 0xDD: "í", 0xDE: "ị",
    0xDF: "ò", 0xE1: "ỏ", 0xE2: "õ", 0xE3: "ó", 0xE4: "ọ",
    0xAB: "ô", 0xE5: "ồ", 0xE6: "ổ", 0xE7: "ỗ", 0xE8: "ố", 0xE9: "ộ",
    0xAC: "ơ", 0xEA: "ờ", 0xEB: "ở", 0xEC: "ỡ", 0xED: "ớ", 0xEE: "ợ",
    0xEF: "ù", 0xF1: "ủ", 0xF2: "ũ", 0xF3: "ú", 0xF4: "ụ",
    0xAD: "ư", 0xF5: "ừ", 0xF6: "ử", 0xF7: "ữ", 0xF8: "ứ", 0xF9: "ự",
    0xFA: "ỳ", 0xFB: "ỷ", 0xFC: "ỹ", 0xFD: "ý", 0xFE: "ỵ",
    0xA1: "Ă", 0xA2: "Â", 0xA3: "Ê", 0xA4: "Ô", 0xA5: "Ơ", 0xA6: "Ư", 0xA7: "Đ",
}
SYMBOL_PUA_MAP = {
    "\uf06d": "µ",
    "\uf0b3": "≥",
    "\uf0b4": "×",
    "\uf0bb": "≈",
    "\uf0ae": "→",
    "\uf0b1": "±",
    "\uf0a3": "≤",
    "\uf0b9": "≠",
    "\uf0b0": "°",
}

WATERMARK_LINE_RE = re.compile(
    r"^(contransitionalists|expersional[a-z]*|expers[a-z]*|expos[a-z]*|"
    r"station[a-z]*|states?|anthologist|interpressible|reminition|"
    r"postistleduct[a-z]*|taptically|boytế|disside|forestand|"
    r"phan thanh vai|tô\s*1\s*-\s*\d+|sửa bảo|mới thị thị thị|láh/toơi/h|000k,?\s*đề\s*th[ịi]\s*\d*|"
    r"(?:b[áắaàảãạ]c?,?\s*[sk][ĩi],?|b[áa]h\s*s[ĩi]|b[áa]?\s*cs[ĩi]|ac?si|b[ìi]|s[ĩi]|g\s*ượng\s*s[ĩi])?\s*(?:bac\s*si\s*)?(?:tooth|t[úu]t|topt|aooth)|"
    r"bacsit(?:oo|uu)|"
    r"(?:(?:v[ũụứự]|4)\s*tr[ụúự]\s*)?(?:e?book|bebook|jebook|lebook|trulebooka).*|đ[ềếệ]\s*th[iịì]\s*[^\n]{0,20}|"
    r"bestractions.*|decontractions.*|discontract[a-z]*|missimilities|"
    r"consectional|contermines|a\s+manician[a-z]*|a\s+manisticates|a\s+minitations?|"
    r"\d[\d\s.,]{6,}\d)$",
    re.IGNORECASE,
)
WATERMARK_INLINE_RE = re.compile(
    r"(?:Contransitionalists|Expersionalists|Expersively|Expersiveness|Exposed|Exposition|"
    r"(?<!GC\s)(?:(?:B[ÁẮÀẢÃẠA]C?,?\s*[SK]Ĩ,?|B[ÁA]H\s*SĨ|B[áa]\s*CSĨ|AC?SI|BÁC\s*SĨ|BÌ|SĨ|G\s*ượng\s*SĨ|Á[Cc]\s*S[ĩi])\s*){1,2}(?:BAC\s*SI\s*)?TOOTH\b|"
    r"\bBAC\s*SI\s*TOOTH\b|\bBACSIT(?:OO|UU)[A-Za-z0-9]*\b|BÁC\s*SĨ\s*TỚO\s*TH|BÁC\s*SĨ\s*TOPT|BÁO\s*SĨ\s*TOOTH|SĨ\s*AOOTH|BACKTOOTH|ASTOOTH|STOOTH|"
    r"(?:VŨ\s*TR[ỤÚỰ]\s*)?(?:E?BOOK|BEBOOK|JEBOOK|LEBOOK|VŨ\s*TRULEBOOKA)\s*[-–]?\s*(?:Đ[ỀẾỆ]\s*TH?[IỊÌ]?[^\n]{0,25}|NH\s+1Rhm\?\d+)|"
    r"(?:v[ũụ]\s*tr[ụú]\s*)?ebook\s*[-–]\s*nhánh\s+thần\s*k\w*|000K,?\s*ĐỀ\s*TH[ỊI]\s*\d+|LÁH/TOƠI/H|\bĐỀ\s+TH[IỊÌ]\s+(?:RHM|RHÍM|RHN|Ý)\b|"
    r"bestractions(?:\s+(?:a\s+minitations?|a\s+manic[a-z]*|a\s+manisticates|missimilities|discontract[a-z]*|construction|contraction|consectional|contermines)){0,4}|"
    r"decontractions|discontract[a-z]*|missimilities|"
    r"Consectional|CONTERMINES|CONTRACTION\s+a\s+manic[a-z]*|a\s+manisticates|a\s+manician[a-z]*|a\s+minitations?|"
    r"nguyễn thị thuận|\bgranding\b)",
    re.IGNORECASE,
)
OBJECTIVE_VERB_RE = re.compile(
    r"^(?:\d+|[IVX]+)\.\s+(?:Trình bày|Mô tả|Phân biệt|Nêu được|Kể được|Giải thích|Chẩn đoán|"
    r"Thực hiện|Phân tích|Áp dụng|Xác định|Hiểu được|Liệt kê|Vận dụng|Nhận biết|Hướng dẫn|"
    r"Sơ cứu,?\s+xử trí)\b",
    re.IGNORECASE,
)
STANDALONE_FIG_RE = re.compile(r"^(?:\d{4,6}\s+)?(?:Hình|Hinh)\s+\d+(?:[.\-]\d+)*[a-zA-Z]?[:.,].{0,180}$", re.IGNORECASE)
_MAJOR_SEC_RE = re.compile(
    r"^(?:[IVX]+\.\s+|\d+(?:\.\d+)?\.?\s+)[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"
)
_BVRHM_SKIP_SEC_RE = re.compile(
    r"^(?:Tài liệu tham khảo|Thông tin bạn nên biết|Thiên Châu|.*Địa chỉ uy tín.*|.*ở đâu uy tín.*)$",
    re.IGNORECASE,
)


_YDS1_SKIP_PAGES = {94, 95, 96, 97}  # Quét trùng lặp các trang 90–93 trong file PDF YDS Tập 1
_RHM1_GARBLE_CHAR_RE = re.compile(r"[®¬⁄¡‡†¿ÐÄïÏöøˆ›]")
_OCR_TERM_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[\u00ad\u200b🥦]"), ""),
    (re.compile(r"\s*Œ\)"), ""),
    (re.compile(r"(\d)⁄(\d)"), r"\1/\2"),
    (re.compile(r"\bHÀM ĐƯỚI\b"), "HÀM DƯỚI"),
    (re.compile(r"\bHàm đưới\b"), "Hàm dưới"),
    (re.compile(r"\bhàm đưới\b"), "hàm dưới"),
    (re.compile(r"\bBẢN LỄ\b"), "BẢN LỀ"),
    (re.compile(r"\bBản lễ\b"), "Bản lề"),
    (re.compile(r"\bbản\s+l(?:ễ|â)\b"), "bản lề"),
    (re.compile(r"\blễ tận cùng\b"), "lề tận cùng"),
    (re.compile(r"\bLỗng múi\b"), "Lồng múi"),
    (re.compile(r"\blỗng múi\b"), "lồng múi"),
    (re.compile(r"LỄng mới tối đa\s*†?"), "Lồng múi tối đa"),
    (re.compile(r"mặt phẳng đọc giữa"), "mặt phẳng dọc giữa"),
    (re.compile(r"\bl[ềô]i\s+cầu\b"), "lồi cầu"),
    (re.compile(r"\bTQTTD\b|\bTQTTT+\b|\bTƠTIT\b"), "TQTT"),
    (re.compile(r"\bL_MITTĐ\b|\bLMT\?Đ\b"), "LMTĐ"),
    (re.compile(r"\?húp cắn\b"), "khớp cắn"),
    (re.compile(r"\bmáng nhớt\b"), "máng nhai"),
    (re.compile(r"\bnhục hồi\b"), "phục hồi"),
    (re.compile(r"\bchúc năng\b"), "chức năng"),
    (re.compile(r"\b([Đđ]iều chỉnh|trên|vào|lên|ở)\s+giả khớp\b"), r"\1 giá khớp"),
    (re.compile(r"\b([Vv]ị|[Uu]ị|0ị)\s*trí\b"), "vị trí"),
    (re.compile(r"\buĩnh\s+uiễn\b"), "vĩnh viễn"),
    (re.compile(r"\bbhi\b"), "khi"),
    (re.compile(r"\b0u?à\b|\buùà\b|\buò\b"), "và"),
    (re.compile(r"\bLiật hê cúc yếu tố hướng dẫn khớp cẩn\b"), "Liệt kê các yếu tố hướng dẫn khớp cắn"),
    (re.compile(r"\bTrường hợn mốt răng\b"), "Trường hợp mất răng"),
    (re.compile(r"^9\.\s+TƯƠNG QUAN TRUNG TÂM\b", re.M), "2. TƯƠNG QUAN TRUNG TÂM"),
    (re.compile(r"\b9\.9\.1\.\s+Trục bản lề\b"), "2.2.1. Trục bản lề"),
    (re.compile(r"\b92\.1\.\s+Điều chỉnh lần đầu\b"), "2.1. Điều chỉnh lần đầu"),
    (re.compile(r"tối đu\b"), "tối đa"),
    (re.compile(r"\b([Bb])ân l[¡iö]\s+tâm\b"), r"\1ên li tâm"),
    (re.compile(r"\b(?:KŒTTT?|RŒTTT)\b"), "KCTT"),
    (re.compile(r"\b(?:TQƑUT|TQ UD)\b"), "TQTT"),
    (re.compile(r"ør\+ng tâm"), "trung tâm"),
    (re.compile(r"Hðõm khớp"), "Hõm khớp"),
    (re.compile(r"\bñssura\b"), "fissura"),
    (re.compile(r"\bNă¡n\b"), "Năm"),
    (re.compile(r"thời kỳ “nghŸ”"), "thời kỳ “nghỉ”"),
    (re.compile(r"bộ răng uĩïnh uiễn"), "bộ răng vĩnh viễn"),
    (re.compile(r"đường cong SÄpee"), "đường cong Spee"),
    (re.compile(r"®gười nuôi đưỡng"), "người nuôi dưỡng"),
    (re.compile(r"†rung tâm"), "trung tâm"),
    (re.compile(r"‡rong\b"), "trong"),
    (re.compile(r"\bshif†\b"), "shift"),
    (re.compile(r"cối sữa Ï\b"), "cối sữa I"),
    (re.compile(r"\bÖ tư thế"), "Ở tư thế"),
    (re.compile(r"Äfô tả được bỹ thuật mài điều chỉnh củn trở cắn khứp bên làn uiệc, bên hhông"),
     "Mô tả được kỹ thuật mài điều chỉnh cản trở cắn khớp bên làm việc, bên không"),
    (re.compile(r"\b([Tt])huốc lê\b"), r"\1huốc tê"),
    (re.compile(r"\b([Gg])ây t[ếệ]\b"), r"\1ây tê"),
    (re.compile(r"\blưõi\b"), "lưỡi"),
    (re.compile(r"\b([Kk])ểm\b"), r"\1ềm"),
    (re.compile(r"\bpH kiểm\b"), "pH kiềm"),
    (re.compile(r"\b([Rr])ãng\b"), "răng"),
    (re.compile(r"\bvô trừng\b"), "vô trùng"),
    (re.compile(r"\b([Cc])hấn đoán\b"), r"\1hẩn đoán"),
    (re.compile(r"\b([Cc])hống chi định\b"), r"\1hống chỉ định"),
    (re.compile(r"chất trám bit\b"), "chất trám bít"),
    (re.compile(r"\bCẮN RKHỚP HỌC\b"), "CẮN KHỚP HỌC"),
    (re.compile(r"\b185ã0\b"), "1850"),
    (re.compile(r"\bmôn họe\b"), "môn học"),
    (re.compile(r"\bmỗ bệnh học\b"), "mô bệnh học"),
    (re.compile(r"\bmảng bám rằng\b"), "mảng bám răng"),
    (re.compile(r"\bthăm dò AND\b"), "thăm dò ADN"),
    (re.compile(r"\bTUÝ\b"), "TỦY"),
    (re.compile(r"\b(ĐIỀU TRỊ|ỐNG|MỞ|BƠM RỬA|VÙNG|BUỒNG|SỪNG|CHỤP|LẤY|VIÊM|MÔ)\s+TUY\b"), r"\1 TỦY"),
    (re.compile(r"\bthứ nghiệm tuy\b"), "thử nghiệm tủy"),
    (re.compile(r"\bvãi\s+TO\s*0?TH\b"), "vải"),
    (re.compile(r"\s*\bTO\s*0?TH\b"), ""),
    (re.compile(r"\bfiber\?optic\b"), "fiber-optic"),
    (re.compile(r"\bhow\?capped\b"), "snow-capped"),
    (re.compile(r"\?vết trắng\?"), "“vết trắng”"),
    (re.compile(r"\?bệnh tật\b"), "“bệnh tật”"),
    (re.compile(r"\blên men \?- acid\b"), "lên men – acid"),
    (re.compile(r"\bPro\s*\?\s*Argin\b"), "Pro - Argin"),
    (re.compile(r"(\d+)\s*\?\s*([CFcf])\b"), r"\1°\2"),
    (re.compile(r"(\d+)\s*\?\s*(\d+)\b"), r"\1 – \2"),
    (re.compile(r"\bCentral pupi\b"), "Central pulp"),
    (re.compile(r"\b(thần kinh|lỗ|tê|vùng)\s+cầm\b", re.IGNORECASE), r"\1 cằm"),
]


def _is_all_caps_phrase(text: str) -> bool:
    letters = [ch for ch in text if ch.isalpha()]
    return bool(letters) and sum(ch.isupper() for ch in letters) / len(letters) >= 0.72


def _is_major_section_heading(line: str, next_line: Optional[str] = None) -> bool:
    """Chỉ nhận tiêu đề cấp 1–2 thực sự; giữ mục cấp 3+ và các mục đánh số của danh sách liệt kê."""
    if not _MAJOR_SEC_RE.match(line) or len(line) > 95 or line.endswith((",", ";")):
        return False
    if re.search(r":\s+[a-zà-ỹ]", line):
        return False
    is_caps = _is_all_caps_phrase(line)
    if not is_caps:
        if OBJECTIVE_VERB_RE.match(line):
            return False
        if ("," in line and len(line) > 48) or (line.endswith(".") and len(line.split()) >= 8) or len(line) > 72:
            return False
        m_single = re.match(r"^(\d+)\.\s+", line)
        if m_single:
            num = int(m_single.group(1))
            if line.endswith(".") or num >= 7:
                return False
            if next_line and re.match(r"^\d+[.,]\s+", next_line.strip()):
                return False
    return True


def _merge_small_sections(builder: DocumentBuilder, min_chars: int = 120) -> list:
    """Gộp các block nhỏ cùng section (vd tiêu đề phụ trước bảng) và các section lá quá ngắn (<120 ký tự)."""
    sections = builder.finish_sections()
    for sec in sections:
        # Gộp block văn bản nhỏ (<110 ký tự) đặt ngay trước block kế tiếp trong cùng section (vd: 3.2.1 trước Bảng 2.2)
        b_idx = 0
        while b_idx + 1 < len(sec.blocks):
            cur_b = sec.blocks[b_idx]
            nxt_b = sec.blocks[b_idx + 1]
            if (
                cur_b.kind == "paragraph"
                and not getattr(cur_b, "table", None)
                and len(cur_b.text.strip()) < 110
                and nxt_b.kind == "paragraph"
                and len(cur_b.text) + len(nxt_b.text) <= 1250
            ):
                nxt_b.text = f"{cur_b.text.strip()}\n\n{nxt_b.text.lstrip()}"
                seen_locs = {lc.model_dump_json() for lc in nxt_b.locators}
                for lc in cur_b.locators:
                    k = lc.model_dump_json()
                    if k not in seen_locs:
                        nxt_b.locators.append(lc)
                        seen_locs.add(k)
                sec.blocks.pop(b_idx)
                continue
            b_idx += 1

    if len(sections) <= 1:
        return sections
    merged = list(sections)
    idx = 0
    while idx < len(merged) and len(merged) > 1:
        sec = merged[idx]
        has_children = any(other.parent_section_id == sec.section_id for other in merged)
        total_len = sum(len(b.text.strip()) for b in sec.blocks)
        if not has_children and sec.blocks and total_len < min_chars and all(not getattr(b, "table", None) for b in sec.blocks):
            addon = f"{sec.title}\n" + "\n\n".join(b.text.strip() for b in sec.blocks if b.text.strip())
            sec_locs = [lc for b in sec.blocks for lc in b.locators]
            if idx == 0 or (idx > 0 and not (merged[idx - 1].blocks and merged[idx - 1].blocks[-1].kind == "paragraph" and not getattr(merged[idx - 1].blocks[-1], "table", None))):
                if idx + 1 < len(merged) and merged[idx + 1].blocks and merged[idx + 1].blocks[0].kind == "paragraph":
                    nxt = merged[idx + 1]
                    nxt.blocks[0].text = f"{addon}\n\n{nxt.blocks[0].text.lstrip()}".strip()
                    seen = {lc.model_dump_json() for lc in nxt.blocks[0].locators}
                    for lc in sec_locs:
                        k = lc.model_dump_json()
                        if k not in seen:
                            nxt.blocks[0].locators.append(lc)
                            seen.add(k)
                    merged.pop(idx)
                    continue
            if idx > 0 and merged[idx - 1].blocks:
                prev = merged[idx - 1]
                prev.blocks[-1].text = f"{prev.blocks[-1].text.rstrip()}\n\n{addon}".strip()
                seen = {lc.model_dump_json() for lc in prev.blocks[-1].locators}
                for lc in sec_locs:
                    k = lc.model_dump_json()
                    if k not in seen:
                        prev.blocks[-1].locators.append(lc)
                        seen.add(k)
                merged.pop(idx)
                continue
        idx += 1

    # Chuyển dòng tiêu đề lớn (in hoa) nằm trơ trọi cuối section sang đầu section kế tiếp
    for k in range(len(merged) - 1):
        cur_s, nxt_s = merged[k], merged[k + 1]
        if not (cur_s.blocks and nxt_s.blocks):
            continue
        lb, fb = cur_s.blocks[-1], nxt_s.blocks[0]
        if lb.kind != "paragraph" or fb.kind != "paragraph" or getattr(lb, "table", None):
            continue
        parts = lb.text.rstrip().rsplit("\n\n", 1)
        if len(parts) == 2:
            head_t, tail_t = parts[0].rstrip(), parts[1].strip()
            if (
                head_t
                and "\n" not in tail_t
                and 6 <= len(tail_t) <= 85
                and len(tail_t.split()) >= 2
                and not tail_t.endswith((".", "!", "?", "…", ":"))
                and _is_all_caps_phrase(tail_t)
            ):
                lb.text = head_t
                fb.text = f"{tail_t}\n\n{fb.text.lstrip()}"
    return merged


def _consume_section_heading(events: list[tuple[float, str, object]], idx: int) -> tuple[str, int]:
    """Ghép dòng tiêu đề bị xuống dòng (tiêu đề in hoa 2 dòng hoặc cụm từ rơi 1–3 chữ) trước khi tạo Section."""
    title = str(events[idx][2]).strip()
    next_idx = idx + 1
    if next_idx < len(events) and events[next_idx][1] == "line":
        nxt = str(events[next_idx][2]).strip()
        if nxt and not re.match(r"^(?:\d+\.|[-+•❖*]|Hình\s+\d+|Bảng\s+\d+)", nxt, re.I):
            is_wrapped_caps = _is_all_caps_phrase(title) and _is_all_caps_phrase(nxt) and len(nxt) <= 45
            is_wrapped_tail = len(nxt) <= 35 and (nxt[0].islower() or nxt[0] == ")")
            if is_wrapped_caps or is_wrapped_tail:
                title = f"{title} {nxt}"
                next_idx += 1
    return title, next_idx


def decode_tcvn3_span(text: str, upper_font: bool = False) -> str:
    out: list[str] = []
    for ch in text:
        if ch in SYMBOL_PUA_MAP:
            out.append(SYMBOL_PUA_MAP[ch])
            continue
        try:
            byte_val = ch.encode("cp1252")[0]
            mapped = TCVN3_LOWER.get(byte_val, ch)
        except UnicodeEncodeError:
            mapped = ch
        out.append(mapped.upper() if upper_font else mapped)
    return "".join(out)


def normalize_vi_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    for pat, repl in _OCR_TERM_FIXES:
        text = pat.sub(repl, text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def flush_paragraphs(
    builder: DocumentBuilder,
    section,
    lines_buf: list[tuple[int, str]],
    rel_path: str,
    quality_flags: list[str],
) -> None:
    """Ghép toàn bộ buffer dòng xuyên trang thành khối văn bản liền mạch (ngăn chunk vụn) và gắn danh sách Locator."""
    if not lines_buf:
        return
    paragraphs: list[str] = []
    current: list[str] = []
    pages_seen: list[int] = []
    bullet_re = re.compile(r"^([-+•❖*]|\d+[.)]|[a-z]\s*[-.)])\s+")
    inline_heading_re = re.compile(
        r"^(?:\d+(?:\.\d+){1,4}\.?|[IVX]+\.)\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]"
    )
    for pno, raw_line in lines_buf:
        if not pages_seen or pages_seen[-1] != pno:
            pages_seen.append(pno)
        line = normalize_vi_text(raw_line)
        if not line:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            continue
        is_inline_subhead = bool(
            (inline_heading_re.match(line) and len(line) <= 105 and not line.endswith((",", ";")))
            or (
                _is_all_caps_phrase(line)
                and 6 <= len(line) <= 85
                and len(line.split()) >= 2
                and not line.endswith(".")
                and not bullet_re.match(line)
            )
        )
        if is_inline_subhead:
            if current:
                paragraphs.append(" ".join(current))
                current = []
            paragraphs.append(line)
            continue
        if bullet_re.match(line) and current:
            paragraphs.append(" ".join(current))
            current = [line]
        else:
            if current and current[-1].endswith("-") and not current[-1].endswith(" -"):
                current[-1] = current[-1][:-1] + line
            else:
                current.append(line)
            if line.endswith((".", "?", "!")) and len(" ".join(current)) >= 380:
                paragraphs.append(" ".join(current))
                current = []
    if current:
        paragraphs.append(" ".join(current))

    clean_paras = [normalize_vi_text(p) for p in paragraphs if normalize_vi_text(p)]
    if clean_paras:
        locators = [Locator(path=rel_path, pdf_page=p, printed_page=str(p)) for p in pages_seen]
        builder.block(
            section,
            kind="paragraph",
            text="\n\n".join(clean_paras),
            locator=locators,
            quality_flags=quality_flags,
        )
    lines_buf.clear()


# ---------------------------------------------------------------------------
# 1. RHM1: Khôi phục văn bản liên tục theo 13 chương (khử overlap/cắt ngang câu từ v2)
# ---------------------------------------------------------------------------
def build_rhm1_documents() -> list[PublicDocument]:
    pdf_path = RAW_INTERNAL / "RHM1 khop can hoc.pdf"
    rel_path = "data/raw/internal/RHM1 khop can hoc.pdf"
    raw_info = RawSource(
        path=rel_path,
        sha256=file_sha256(pdf_path),
        media_type="application/pdf",
    )
    proc_info = Processing(
        parser="rhm1-curated-v2-adapter",
        method="curated_v2_ocr_reviewed_deoverlapped",
        quality_flags=["visually_reviewed"],
    )
    v2_chunks = [
        json.loads(line)
        for line in (ROOT / "data/processed/internal_v2/corpus/chunks.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    by_chapter: dict[int, list[dict]] = defaultdict(list)
    for item in v2_chunks:
        by_chapter[int(item["metadata"]["chapter_number"])].append(item)

    documents: list[PublicDocument] = []
    for ch_num in sorted(by_chapter):
        items = by_chapter[ch_num]
        ch_title = normalize_vi_text(items[0]["metadata"]["chapter_title"])
        doc_id = f"RHM1-CH{ch_num:02d}"
        builder = DocumentBuilder(doc_id)

        # Khử phần chồng lấn ký tự giữa các đoạn liên tiếp trong internal_v2 để khôi phục mạch văn gốc
        glued_text = items[0]["content"]
        char_pages: list[tuple[int, int, int]] = [
            (0, len(glued_text), int(items[0]["metadata"]["page_start"]))
        ]
        for item in items[1:]:
            cb = item["content"]
            ov = 0
            for k in range(min(len(glued_text), len(cb), 450), 10, -1):
                if glued_text[-k:] == cb[:k]:
                    ov = k
                    break
            s_off = len(glued_text)
            glued_text += cb[ov:]
            char_pages.append((s_off, len(glued_text), int(item["metadata"]["page_end"])))

        def _page_at(offset: int) -> int:
            for a, b, p in char_pages:
                if a <= offset < b:
                    return p
            return char_pages[-1][2]

        # Tách dòng kèm số trang nguồn và làm sạch nhiễu OCR/hình vẽ
        events: list[tuple[int, str, str]] = []
        offset = 0
        for raw_ln in glued_text.splitlines(keepends=True):
            pno = _page_at(offset)
            offset += len(raw_ln)
            ln = raw_ln.strip()
            if not ln:
                continue
            if re.fullmatch(r"\d{1,3}", ln):
                continue
            if _RHM1_GARBLE_CHAR_RE.search(ln) and len(re.findall(r"[A-Za-zÀ-ỹ]{3,}", ln)) < 2:
                continue
            ln = re.sub(r"\s*\(\?\)\.?(?=\s|$)", "", ln).strip()
            ln = normalize_vi_text(ln)
            if not ln or STANDALONE_FIG_RE.match(ln):
                continue
            non_ws = re.sub(r"\s+", "", ln)
            if len(non_ws) >= 6 and sum(c.isalpha() for c in non_ws) / len(non_ws) < 0.45 and not re.match(r"^\d", ln):
                continue
            events.append((pno, "line", ln))

        first_page = int(items[0]["metadata"]["page_start"])
        cur_sec = builder.section(
            f"Chương {ch_num}: {ch_title}",
            Locator(path=rel_path, pdf_page=first_page, printed_page=str(first_page)),
        )
        buf: list[tuple[int, str]] = []
        in_objectives = False
        idx = 0
        while idx < len(events):
            pno, _, line = events[idx]
            if re.match(r"^MỤC TIÊU", line, re.I):
                in_objectives = True
                buf.append((pno, line))
                idx += 1
                continue
            nxt_line = events[idx + 1][2] if idx + 1 < len(events) else None
            if in_objectives and _is_all_caps_phrase(line) and _is_major_section_heading(line, nxt_line):
                in_objectives = False
            if not in_objectives and _is_major_section_heading(line, nxt_line):
                flush_paragraphs(builder, cur_sec, buf, rel_path, ["visually_reviewed"])
                sec_title = line
                next_idx = idx + 1
                if next_idx < len(events):
                    nxt = events[next_idx][2]
                    if nxt and not re.match(r"^(?:\d+\.|[-+•❖*]|Hình\s+\d+|Hinh\s+\d+|Bảng\s+\d+)", nxt, re.I):
                        is_wrapped_caps = _is_all_caps_phrase(sec_title) and _is_all_caps_phrase(nxt) and len(nxt) <= 45
                        is_wrapped_tail = len(nxt) <= 35 and (nxt[0].islower() or nxt[0] == ")")
                        if is_wrapped_caps or is_wrapped_tail:
                            sec_title = f"{sec_title} {nxt}"
                            next_idx += 1
                cur_sec = builder.section(
                    sec_title,
                    Locator(path=rel_path, pdf_page=pno, printed_page=str(pno)),
                )
                idx = next_idx
                continue
            buf.append((pno, line))
            idx += 1
        flush_paragraphs(builder, cur_sec, buf, rel_path, ["visually_reviewed"])

        sections_kept = _merge_small_sections(builder)
        if sections_kept:
            documents.append(
                make_document(
                    document_id=doc_id,
                    title=f"Giáo trình Cắn khớp học - Chương {ch_num}: {ch_title}",
                    source="rhm1",
                    source_type="internal",
                    language="vi",
                    source_url=f"internal://{doc_id}",
                    source_metadata={"book": "Giáo trình Cắn khớp học (ĐH Y Dược TP.HCM)", "chapter_number": ch_num},
                    raw=raw_info,
                    processing=proc_info,
                    sections=sections_kept,
                )
            )
    return documents


# ---------------------------------------------------------------------------
# 2. YHue: Trích trực tiếp từ PDF Unicode + word-gap + find_tables
# ---------------------------------------------------------------------------
def build_yhue_documents() -> list[PublicDocument]:
    pdf_path = RAW_INTERNAL / "Giao_Trinh_Rang_Ham_Mat_YHue.pdf"
    rel_path = "data/raw/internal/Giao_Trinh_Rang_Ham_Mat_YHue.pdf"
    raw_info = RawSource(path=rel_path, sha256=file_sha256(pdf_path), media_type="application/pdf")
    proc_info = Processing(
        parser="pdfplumber-yhue-wordgap-v1",
        method="pdf_unicode_wordgap_and_tables",
        quality_flags=["direct_pdf_text_layer", "table_reconstructed"],
    )
    documents: list[PublicDocument] = []
    heading_re = re.compile(r"^(\d+(?:\.\d+)*\.?\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ].{2,100})$")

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

    with pdfplumber.open(pdf_path) as doc:
        for ch_num in sorted(chapter_pages):
            doc_id = f"YHUE-CH{ch_num:02d}"
            ch_title = chapter_titles[ch_num]
            builder = DocumentBuilder(doc_id)
            cur_sec = builder.section(
                f"Chương {ch_num}: {ch_title}",
                Locator(path=rel_path, pdf_page=chapter_pages[ch_num][0], printed_page=str(chapter_pages[ch_num][0])),
            )
            skip_mcq = False
            buf: list[tuple[int, str]] = []
            pending_caption: Optional[str] = None
            for pno in chapter_pages[ch_num]:
                if skip_mcq:
                    break
                page = doc.pages[pno - 1]
                words = page.extract_words(keep_blank_chars=False, use_text_flow=False)
                # Chỉ các trang {13, 18, 34, 95} chứa bảng thống kê/tuổi mọc răng thật; loại khung hình vẽ ở trang 4, 73.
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
                    events.append((yc, "line", txt))
                for (bx0, by0, bx1, by1), grid in real_tables:
                    events.append((by0, "table", grid))
                events.sort(key=lambda e: e[0])

                idx = 0
                while idx < len(events):
                    _, kind, payload = events[idx]
                    if kind == "line":
                        line = str(payload)
                        if re.match(r"^(CÂU HỎI TỰ LƯỢNG GIÁ|TÀI LIỆU THAM KHẢO)", line, re.I):
                            flush_paragraphs(builder, cur_sec, buf, rel_path, ["direct_pdf_text_layer"])
                            skip_mcq = True
                            break
                        if STANDALONE_FIG_RE.match(line):
                            idx += 1
                            continue
                        if re.match(r"^Bảng\s+\d+(?:\.\d+)?\s*:", line, re.I):
                            pending_caption = line
                            idx += 1
                            continue
                        nxt_line = str(events[idx + 1][2]) if idx + 1 < len(events) and events[idx + 1][1] == "line" else None
                        if _is_major_section_heading(line, nxt_line):
                            flush_paragraphs(builder, cur_sec, buf, rel_path, ["direct_pdf_text_layer"])
                            sec_title, next_idx = _consume_section_heading(events, idx)
                            cur_sec = builder.section(
                                sec_title,
                                Locator(path=rel_path, pdf_page=pno, printed_page=str(pno)),
                            )
                            idx = next_idx
                            continue
                        buf.append((pno, line))
                        idx += 1
                    else:
                        flush_paragraphs(builder, cur_sec, buf, rel_path, ["direct_pdf_text_layer"])
                        grid = payload  # type: ignore[assignment]
                        if pno == 18 and len(grid) >= 4 and grid[0][0].lower() == "lứa":
                            headers = ["Lứa tuổi", "Tỉ lệ chung (1)", "Hà Nội (1)", "Huế (2)", "TP HCM (1)", "Cao Bằng (1)", "Đà Lạt - Lâm Đồng (3)"]
                            rows = [r for r in grid[3:] if any(r)]
                        else:
                            headers = grid[0]
                            rows = grid[1:] if len(grid) > 1 else []
                        lbl, cap = None, pending_caption
                        if pending_caption and ":" in pending_caption:
                            lbl, cap = [p.strip() for p in pending_caption.split(":", 1)]
                        pending_caption = None
                        build_table_block(
                            builder,
                            cur_sec,
                            label=lbl or f"Bảng (tr.{pno})",
                            caption=cap or cur_sec.title,
                            headers=headers,
                            rows=rows,
                            locators=[Locator(path=rel_path, pdf_page=pno, printed_page=str(pno))],
                            quality_flags=["table_reconstructed"],
                        )
                        idx += 1
            flush_paragraphs(builder, cur_sec, buf, rel_path, ["direct_pdf_text_layer"])

            if any(s.blocks for s in builder.sections):
                documents.append(
                    make_document(
                        document_id=doc_id,
                        title=f"Giáo trình Răng Hàm Mặt (ĐH Y Dược Huế) - Chương {ch_num}: {ch_title}",
                        source="internal",
                        source_type="internal",
                        language="vi",
                        source_url=f"internal://{doc_id}",
                        source_metadata={"book": "Giáo trình Răng Hàm Mặt (ĐH Y Dược Huế)", "chapter_number": ch_num},
                        raw=raw_info,
                        processing=proc_info,
                        sections=_merge_small_sections(builder),
                    )
                )
    return documents


# ---------------------------------------------------------------------------
# 3. HVQY: Giải mã TCVN3 trực tiếp theo word + fontname + bảng, bỏ phần As2O3 2003 (Bài 6)
# ---------------------------------------------------------------------------
def _hvqy_word_decode(w: dict) -> str:
    fn = str(w.get("fontname") or "")
    is_h = bool(re.search(r"H($|Bold|Italic)", fn))
    return decode_tcvn3_span(w["text"], is_h)


def _hvqy_decoded_lines(page) -> list[tuple[float, float, float, float, str]]:
    """Trả về list (x0, y0, x1, y1, decoded_text) từng dòng trên trang HVQY."""
    words = page.extract_words(extra_attrs=["fontname"], keep_blank_chars=False, use_text_flow=False)
    lines: list[list[dict]] = []
    for w in sorted(words, key=lambda x: ((x["top"] + x["bottom"]) / 2.0, x["x0"])):
        yc = (w["top"] + w["bottom"]) / 2.0
        h = max(4.0, w["bottom"] - w["top"])
        if not lines or abs(yc - (lines[-1][-1]["top"] + lines[-1][-1]["bottom"]) / 2.0) > h * 0.55:
            lines.append([w])
        else:
            lines[-1].append(w)
    out: list[tuple[float, float, float, float, str]] = []
    for line in lines:
        line.sort(key=lambda w: w["x0"])
        parts: list[str] = []
        prev = None
        for w in line:
            txt = _hvqy_word_decode(w)
            if prev is None:
                parts.append(txt)
            else:
                h = max(4.0, min(prev["bottom"] - prev["top"], w["bottom"] - w["top"]))
                gap = w["x0"] - prev["x1"]
                parts.append((" " + txt) if gap > max(1.0, 0.14 * h) else txt)
            prev = w
        joined = normalize_vi_text("".join(parts))
        if joined:
            out.append((
                min(w["x0"] for w in line),
                min(w["top"] for w in line),
                max(w["x1"] for w in line),
                max(w["bottom"] for w in line),
                joined,
            ))
    return out


def build_hvqy_documents() -> list[PublicDocument]:
    pdf_path = RAW_INTERNAL / "Benh_Hoc_Rang_Mieng_HVQY.pdf"
    rel_path = "data/raw/internal/Benh_Hoc_Rang_Mieng_HVQY.pdf"
    raw_info = RawSource(path=rel_path, sha256=file_sha256(pdf_path), media_type="application/pdf")
    proc_info = Processing(
        parser="pdfplumber-hvqy-tcvn3-v1",
        method="pdf_tcvn3_span_decoded_and_tables",
        quality_flags=["direct_pdf_tcvn3_decoded", "excluded_obsolete_bai6_as2o3"],
    )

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

    documents: list[PublicDocument] = []
    sec_heading_re = re.compile(r"^\d+(?:\.\d+)*\.\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ]")

    with pdfplumber.open(pdf_path) as doc:
        for num, title, p_start, p_end in lessons:
            doc_id = f"HVQY-B{num:02d}"
            builder = DocumentBuilder(doc_id)
            cur_sec = builder.section(
                f"Bài {num}: {title}",
                Locator(path=rel_path, pdf_page=p_start, printed_page=str(p_start)),
            )
            buf: list[tuple[int, str]] = []
            stop_lesson = False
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
                        # Trang 11 bị dính 2 dòng cuối Tài liệu tham khảo (36. Rainer Zuhrt...) trước tiêu đề Bài 1
                        if "khám răng - hàm - mặt" in txt.lower():
                            p11_started = True
                        else:
                            continue
                    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                    if any(bx0 - 3 <= cx <= bx1 + 3 and by0 - 3 <= cy <= by1 + 3 for (bx0, by0, bx1, by1), _ in table_entries):
                        continue
                    if re.fullmatch(r"\d{1,3}", txt) or re.match(r"^giáo trình bệnh học răng\s*-\s*miệng$", txt, re.I):
                        continue
                    if not buf and len(builder.sections) == 1 and txt.lower() in {title.lower(), f"bài {num}: {title}".lower()}:
                        continue
                    if txt.startswith("-i") and len(txt) > 3:
                        txt = "- " + txt[2:].lstrip()
                    events.append((y0, "line", txt))
                for (bx0, by0, bx1, by1), grid in table_entries:
                    events.append((by0, "table", grid))
                events.sort(key=lambda e: e[0])

                idx = 0
                while idx < len(events):
                    _, kind, payload = events[idx]
                    if kind == "line":
                        line = str(payload)
                        if re.match(r"^TÀI LIỆU THAM KHẢO\b", line, re.I):
                            stop_lesson = True
                            break
                        if STANDALONE_FIG_RE.match(line):
                            idx += 1
                            continue
                        nxt_line = str(events[idx + 1][2]) if idx + 1 < len(events) and events[idx + 1][1] == "line" else None
                        if _is_major_section_heading(line, nxt_line):
                            flush_paragraphs(builder, cur_sec, buf, rel_path, ["direct_pdf_tcvn3_decoded"])
                            sec_title, next_idx = _consume_section_heading(events, idx)
                            cur_sec = builder.section(
                                sec_title,
                                Locator(path=rel_path, pdf_page=pno, printed_page=str(pno)),
                            )
                            idx = next_idx
                            continue
                        buf.append((pno, line))
                        idx += 1
                    else:
                        flush_paragraphs(builder, cur_sec, buf, rel_path, ["direct_pdf_tcvn3_decoded"])
                        grid = payload  # type: ignore[assignment]
                        locs = [Locator(path=rel_path, pdf_page=pno, printed_page=str(pno))]
                        if pno in {27, 28}:
                            headers = ["Tên răng", "Tuổi mọc răng sữa (tháng)", "Tuổi mọc răng vĩnh viễn (năm)"]
                            rows = grid
                            cap = "Tuổi mọc răng sữa và răng vĩnh viễn"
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
                            cap = "Các bước thực hiện hàm khung"
                            locs = [
                                Locator(path=rel_path, pdf_page=173, printed_page="173"),
                                Locator(path=rel_path, pdf_page=174, printed_page="174"),
                            ]
                        elif pno == 174:
                            idx += 1
                            continue
                        else:
                            headers = ["Lần hẹn", "Công việc lâm sàng", "Công việc labo"]
                            rows = grid
                            cap = "Các bước thực hiện hàm khung"
                        build_table_block(
                            builder,
                            cur_sec,
                            label=f"Bảng (HVQY tr.{pno})" if pno != 173 else "Bảng (HVQY tr.173–174)",
                            caption=cap,
                            headers=headers,
                            rows=rows,
                            locators=locs,
                            quality_flags=["table_reconstructed"],
                        )
                        idx += 1
            flush_paragraphs(builder, cur_sec, buf, rel_path, ["direct_pdf_tcvn3_decoded"])

            documents.append(
                make_document(
                    document_id=doc_id,
                    title=f"Giáo trình Bệnh học Răng - Miệng (HVQY) - Bài {num}: {title}",
                    source="internal",
                    source_type="internal",
                    language="vi",
                    source_url=f"internal://{doc_id}",
                    source_metadata={"book": "Giáo trình Bệnh học Răng - Miệng (HVQY)", "lesson_number": num},
                    raw=raw_info,
                    processing=proc_info,
                    sections=_merge_small_sections(builder),
                )
            )
    return documents


# ---------------------------------------------------------------------------
# 4. Group B: 3 cuốn OCR làm sạch watermark + Tự lượng giá + bảng phục hồi
# ---------------------------------------------------------------------------
def _clean_ocr_line(text: str, box: list[list[float]], skip_ranges: list[tuple[int, int]]) -> Optional[str]:
    y0 = min(pt[1] for pt in box)
    y1 = max(pt[1] for pt in box)
    x0 = min(pt[0] for pt in box)
    x1 = max(pt[0] for pt in box)
    yc = (y0 + y1) / 2.0
    w, h = x1 - x0, y1 - y0

    # Bỏ vùng bảng đã có bảng chuẩn hóa
    if any(r_min <= yc <= r_max for r_min, r_max in skip_ranges):
        return None
    # Bỏ watermark dọc bên lề trái ("Bác sĩ Tút" / "Exposed"...)
    if h > max(1.0, w) * 2.0 and x0 < 120:
        return None

    t = unicodedata.normalize("NFC", text).strip()
    if not t:
        return None
    t = WATERMARK_INLINE_RE.sub("", t).strip()
    if not t or WATERMARK_LINE_RE.match(t):
        return None
    # Số trang hoặc mã ảnh OCR đơn lẻ
    if re.fullmatch(r"\d{1,3}|0\d{3,4}|\d{5}", t):
        return None
    if re.fullmatch(r"ỎH\s+ÓH\s+b\s+a\s+c\s+QH", t):
        return None

    # Khắc phục các lỗi ký tự OCR đã kiểm chứng
    t = re.sub(r"\bPro\s*\?\s*Argin\b", "Pro - Argin", t)
    t = re.sub(r"(\d+)\s*\?\s*([CFcf])\b", r"\1°\2", t)
    t = re.sub(r"(\d+)\s*\?\s*(\d+)", r"\1 – \2", t)
    t = re.sub(r"^(?:%|❖|\?)\s+", "- ", t)
    t = re.sub(r"\brãng\b", "răng", t)
    t = re.sub(r"\bsau răng\b", "sâu răng", t, flags=re.I)
    t = re.sub(r"\btuỷ rãng\b", "tủy răng", t, flags=re.I)
    t = re.sub(r"\bống tuỷ\b", "ống tủy", t, flags=re.I)
    t = re.sub(r"\bvùng ngà rằng\b", "vùng ngà răng", t, flags=re.I)
    t = re.sub(r"\bcần phải được điều 1\b", "cần phải được điều trị", t)
    return normalize_vi_text(t)


def build_group_b_book(
    book_key: str,
    book_title: str,
    raw_pdf_name: str,
    ocr_folder: str,
    lessons: list[tuple[str, str, int, int]],
) -> list[PublicDocument]:
    pdf_path = RAW_INTERNAL / raw_pdf_name
    rel_path = f"data/raw/internal/{raw_pdf_name}"
    raw_info = RawSource(path=rel_path, sha256=file_sha256(pdf_path), media_type="application/pdf")
    proc_info = Processing(
        parser="ocr-neural-cleaned-v1",
        method="ppocr_vietocr_cleaned_tables",
        quality_flags=["ocr_watermark_stripped", "table_reconstructed"],
    )
    pages_dir = OCR_NEURAL_DIR / ocr_folder / "pages"
    tables_by_page: dict[int, list[dict]] = defaultdict(list)
    for tbl in GROUP_B_VERIFIED_TABLES.get(book_key, []):
        tables_by_page[tbl["pdf_page"]].append(tbl)

    documents: list[PublicDocument] = []
    sec_heading_re = re.compile(
        r"^(\d+(?:\.\d+)+\.?\s+|[IVX]+\.\s+|\d+\.\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ])"
    )

    for code, title, p_start, p_end in lessons:
        doc_id = f"{book_key.upper()}-{code}"
        builder = DocumentBuilder(doc_id)
        cur_sec = builder.section(
            title,
            Locator(path=rel_path, pdf_page=p_start, printed_page=str(p_start)),
        )
        skip_tail = False
        in_objectives = False
        buf: list[tuple[int, str]] = []
        for pno in range(p_start, p_end + 1):
            if skip_tail:
                break
            if book_key == "yds1" and pno in _YDS1_SKIP_PAGES:
                continue
            jf = pages_dir / f"{pno:05d}.json"
            if not jf.exists():
                continue
            jdata = json.loads(jf.read_text(encoding="utf-8"))
            page_tables = tables_by_page.get(pno, [])
            skip_ranges = [(t["y_min"], t["y_max"]) for t in page_tables]

            events: list[tuple[float, str, object]] = []
            for ln in jdata.get("lines", []):
                cleaned = _clean_ocr_line(ln["text"], ln["box"], skip_ranges)
                if not cleaned:
                    continue
                yc = sum(pt[1] for pt in ln["box"]) / len(ln["box"])
                events.append((yc, "line", cleaned))
            for tbl in page_tables:
                events.append((tbl["y_min"], "table", tbl))
            events.sort(key=lambda e: e[0])

            idx = 0
            while idx < len(events):
                _, kind, payload = events[idx]
                if kind == "line":
                    line = str(payload)
                    if re.match(r"^(TỰ LƯỢNG GIÁ|TÀI LIỆU THAM KHẢO|ĐÁP ÁN|BẢNG TRA TỪ)\b", line, re.I):
                        flush_paragraphs(builder, cur_sec, buf, rel_path, ["ocr_watermark_stripped"])
                        skip_tail = True
                        break
                    if STANDALONE_FIG_RE.match(line):
                        idx += 1
                        continue
                    if re.match(r"^MỤC TIÊU(\s+HỌC TẬP)?\b", line, re.I):
                        in_objectives = True
                        buf.append((pno, line))
                        idx += 1
                        continue
                    if in_objectives and (
                        re.match(r"^(NỘI DUNG|ĐẠI CƯƠNG|MỞ ĐẦU|[IVX]+\.\s|\d+\.\d+\.)", line, re.I)
                        or (_is_all_caps_phrase(line) and not re.match(r"^MỤC TIÊU", line, re.I) and _is_major_section_heading(line))
                    ):
                        in_objectives = False
                    nxt_line = str(events[idx + 1][2]) if idx + 1 < len(events) and events[idx + 1][1] == "line" else None
                    if not in_objectives and _is_major_section_heading(line, nxt_line):
                        flush_paragraphs(builder, cur_sec, buf, rel_path, ["ocr_watermark_stripped"])
                        sec_title, next_idx = _consume_section_heading(events, idx)
                        cur_sec = builder.section(
                            sec_title,
                            Locator(path=rel_path, pdf_page=pno, printed_page=str(pno)),
                        )
                        idx = next_idx
                        continue
                    buf.append((pno, line))
                    idx += 1
                else:
                    flush_paragraphs(builder, cur_sec, buf, rel_path, ["ocr_watermark_stripped"])
                    tbl = payload  # type: ignore[assignment]
                    build_table_block(
                        builder,
                        cur_sec,
                        label=tbl["label"],
                        caption=tbl["caption"],
                        headers=tbl["headers"],
                        rows=tbl["rows"],
                        footnotes=tbl.get("footnotes", []),
                        locators=[Locator(path=rel_path, pdf_page=pno, printed_page=str(pno))],
                        quality_flags=["table_reconstructed"],
                    )
                    idx += 1
        flush_paragraphs(builder, cur_sec, buf, rel_path, ["ocr_watermark_stripped"])

        sections_non_empty = _merge_small_sections(builder)
        if sections_non_empty:
            documents.append(
                make_document(
                    document_id=doc_id,
                    title=f"{book_title} - {title}",
                    source="internal",
                    source_type="internal",
                    language="vi",
                    source_url=f"internal://{doc_id}",
                    source_metadata={"book": book_title, "unit_code": code},
                    raw=raw_info,
                    processing=proc_info,
                    sections=sections_non_empty,
                )
            )
    return documents


def build_all_group_b_documents() -> list[PublicDocument]:
    docs: list[PublicDocument] = []
    docs.extend(
        build_group_b_book(
            book_key="tap1",
            book_title="Chữa răng và Nội nha - Tập 1 (ĐH Y Hà Nội)",
            raw_pdf_name="747814356-Sach-Chữa-Răng-Nội-Nha-Tập-1.pdf",
            ocr_folder="747814356-Sach-Chữa-Răng-Nội-Nha-Tập-1-d49d85ab",
            lessons=[
                ("B01", "Bài 1: Bệnh sâu răng", 8, 29),
                ("B02", "Bài 2: Tổn thương mô cứng không do sâu răng", 30, 52),
                ("B03", "Bài 3: Các bất thường của hệ răng", 53, 63),
                ("B04", "Bài 4: Bệnh lý tủy", 64, 76),
                ("B05", "Bài 5: Bệnh lý cuống răng", 77, 88),
                ("B06", "Bài 6: Các phương pháp khám, chẩn đoán và thử nghiệm lâm sàng", 89, 102),
                ("B07", "Bài 7: Phương pháp trám phục hồi thân răng", 103, 125),
                ("B08", "Bài 8: Điều trị tổn thương mô cứng không do sâu răng", 126, 147),
            ],
        )
    )
    docs.extend(
        build_group_b_book(
            book_key="tap2",
            book_title="Chữa răng và Nội nha - Tập 2: Nội nha lâm sàng (ĐH Y Hà Nội)",
            raw_pdf_name="1009955009-chua-rang-noi-nha-tap-2.pdf",
            ocr_folder="1009955009-chua-rang-noi-nha-tap-2-8129498e",
            lessons=[
                ("B01", "Bài 1: Các phương pháp điều trị tủy", 9, 40),
                ("B02", "Bài 2: Các phương pháp trám bít ống tủy", 41, 62),
                ("B03", "Bài 3: Liên hệ giữa nội nha và nha chu", 63, 80),
                ("B04", "Bài 4: Răng người cao tuổi", 81, 90),
                ("B05", "Bài 5: Điều trị tủy lại", 91, 102),
                ("B06", "Bài 6: Trám ngược ống tủy", 103, 116),
                ("B07", "Bài 7: Phục hồi thân - chân răng sau điều trị tủy", 117, 126),
                ("B08", "Bài 8: Tẩy trắng răng trong nha khoa phục hồi", 127, 150),
            ],
        )
    )
    docs.extend(
        build_group_b_book(
            book_key="yds1",
            book_title="Phẫu thuật Miệng - Tập 1: Gây tê & Nhổ răng (ĐH Y Dược TP.HCM)",
            raw_pdf_name="877581452-PHẪU-THUẬT-MIỆNG-GAY-TE-NHỔ-RĂNG-YDS-Tập-1.pdf",
            ocr_folder="877581452-PHẪU-THUẬT-MIỆNG-GAY-TE-NHỔ-RĂNG-YDS-Tập-1-c313da18",
            lessons=[
                ("CH01", "Chương I: Vô trùng trong phẫu thuật răng miệng và nhổ răng", 10, 37),
                ("CH02", "Chương II: Gây tê trong nha khoa", 38, 123),
                ("CH03", "Chương III: Nhổ răng (chỉ định, kỹ thuật, săn sóc và biến chứng)", 124, 202),
                ("CH04", "Chương IV: Nhổ răng cho những bệnh nhân đặc biệt", 203, 246),
            ],
        )
    )
    return docs


# ---------------------------------------------------------------------------
# 5. BVRHM: Tái sử dụng & lọc bớt bài thẩm mỹ không phù hợp phòng khám
# ---------------------------------------------------------------------------
_BVRHM_BYLINE_RE = re.compile(
    r"^(?:Nguồn tin|Thông tin thuốc|Trưởng [Kk]hoa|(?:(?:TS|PGS|GS|BSCKI+|BS\.?CKI+|ThS)\.?\s*)+(?:BS\.?\s+)?|DS\.?\s+|BS\.?\s+)[A-ZÀ-Ỹ]"
)


def _is_bvrhm_byline(line: str) -> bool:
    if line in {"SKĐS", "T/H"} or re.fullmatch(r"https?://\S+", line):
        return True
    if len(line) <= 95 and not line.endswith((".", "?", "!")) and _BVRHM_BYLINE_RE.match(line):
        low = line.lower()
        if not any(v in low for v in ("cho biết", "khuyến cáo", "khuyên", "hướng dẫn", "là ")):
            return True
    return False


def _clean_bvrhm_text(txt: str) -> str:
    txt = re.sub(r"^https?://\S+\s*", "", txt.strip())
    txt = re.sub(r"\n*TÀI LIỆU THAM KHẢO:\s*[\s\S]*$", "", txt, flags=re.I)
    txt = re.sub(r"\n*Liên hệ ngay để được tư vấn và đặt lịch hẹn khám:[\s\S]*$", "", txt, flags=re.I)
    txt = re.sub(r"\n*Vui lòng liên hệ ngay với bệnh viện để được tư vấn và hỗ trợ kịp\s*thời\.?", "", txt, flags=re.I)
    txt = txt.strip()
    if not txt or _is_bvrhm_byline(txt):
        return ""

    # Gỡ xuống dòng nhân tạo (~48 ký tự/dòng từ HTML cào) trong cùng đoạn, giữ nguyên các dòng liệt kê
    bullet_re = re.compile(r"^(?:[-+–•❖*]|\d+[.)])\s+")
    clean_paras: list[str] = []
    for raw_para in re.split(r"\n\s*\n", txt):
        lines = [ln.strip() for ln in raw_para.splitlines() if ln.strip()]
        # Lọc bỏ dòng tác giả/chức danh đứng riêng lẻ ở cuối bài
        lines = [ln for ln in lines if not _is_bvrhm_byline(ln)]
        if not lines:
            continue
        cur: list[str] = []
        sub_paras: list[str] = []
        for ln in lines:
            if bullet_re.match(ln) and cur:
                sub_paras.append(" ".join(cur))
                cur = [ln]
            else:
                cur.append(ln)
        if cur:
            sub_paras.append(" ".join(cur))
        clean_paras.extend(sub_paras)
    return normalize_vi_text("\n\n".join(clean_paras))


def _compact_bvrhm_sections(raw_obj: dict) -> list[dict]:
    """Lọc section quảng cáo/tham khảo, chuyển bảng nhỏ thành khối liền mạch và gộp đoạn cùng section."""
    doc_id = raw_obj["document_id"]
    builder = DocumentBuilder(doc_id)
    sec_map: dict[str, object] = {}
    skip_sec_ids: set[str] = set()
    for sec in raw_obj.get("sections", []):
        sid = sec["section_id"]
        pid = sec.get("parent_section_id")
        if pid in skip_sec_ids or _BVRHM_SKIP_SEC_RE.match(sec.get("title", "").strip()):
            skip_sec_ids.add(sid)
            continue
        parent = sec_map.get(pid) if pid else None
        locs = [Locator.model_validate(l) for l in sec.get("locator", [])] if isinstance(sec.get("locator"), list) else Locator.model_validate(sec["locator"])
        new_sec = builder.section(sec["title"], locs, parent=parent)
        sec_map[sid] = new_sec

        pending_texts: list[str] = []
        pending_locs: list[Locator] = []
        pending_flags: list[str] = []

        def _flush_pending():
            if not pending_texts:
                return
            seen_keys = set()
            uniq_locs = []
            for lc in pending_locs:
                k = lc.model_dump_json()
                if k not in seen_keys:
                    seen_keys.add(k)
                    uniq_locs.append(lc)
            builder.block(
                new_sec,
                kind="paragraph",
                text="\n\n".join(pending_texts),
                locator=uniq_locs or locs,
                quality_flags=list(dict.fromkeys(pending_flags)),
            )
            pending_texts.clear()
            pending_locs.clear()
            pending_flags.clear()

        for blk in sec.get("blocks", []):
            b_locs = [Locator.model_validate(l) for l in blk.get("locators", [])]
            if blk.get("kind") in {"paragraph", "list"} and not blk.get("table"):
                txt = _clean_bvrhm_text(blk["text"])
                if txt:
                    pending_texts.append(txt)
                    pending_locs.extend(b_locs)
                    pending_flags.extend(blk.get("quality_flags", []))
            elif blk.get("table"):
                _flush_pending()
                tbl = blk["table"]
                by_row: dict[int, dict[int, tuple[str, bool]]] = defaultdict(dict)
                for cell in tbl.get("cells", []):
                    by_row[int(cell["row"])][int(cell["column"])] = (cell["text"], bool(cell.get("is_header")))
                sorted_rows = sorted(by_row)
                headers: list[str] = []
                rows: list[list[str]] = []
                for r_idx in sorted_rows:
                    cols = by_row[r_idx]
                    max_c = max(cols) + 1 if cols else 0
                    row_vals = [cols.get(c, ("", False))[0] for c in range(max_c)]
                    is_hdr = any(cols.get(c, ("", False))[1] for c in range(max_c))
                    if is_hdr and not headers:
                        headers = row_vals
                    else:
                        rows.append(row_vals)
                build_table_block(
                    builder,
                    new_sec,
                    label=tbl.get("label"),
                    caption=tbl.get("caption"),
                    headers=headers,
                    rows=rows,
                    footnotes=tbl.get("footnotes", []),
                    locators=b_locs or ([locs] if isinstance(locs, Locator) else locs),
                    quality_flags=blk.get("quality_flags", []),
                )
            else:
                _flush_pending()
                builder.order += 1
                new_blk = dict(blk)
                new_blk["block_id"] = f"{doc_id}:b{builder.order:05}"
                new_blk["order"] = builder.order
                new_sec.blocks.append(Block.model_validate(new_blk))
        _flush_pending()
    return [s.model_dump() for s in _merge_small_sections(builder)]


def load_filtered_bvrhm_documents() -> tuple[list[PublicDocument], list[dict]]:
    src = ROOT / "data/processed/public_v1/corpus/bvrhm_documents.jsonl"
    kept: list[PublicDocument] = []
    dropped: list[dict] = []
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw_obj = json.loads(line)
        did = raw_obj["document_id"]
        if did in BVRHM_DROP_IDS:
            dropped.append({"document_id": did, "title": raw_obj["title"], "reason": BVRHM_DROP_IDS[did]})
            continue
        compact_secs = _compact_bvrhm_sections(raw_obj)
        kept.append(
            make_document(
                document_id=raw_obj["document_id"],
                title=raw_obj["title"],
                source=raw_obj["source"],
                source_type="internal",
                language=raw_obj["language"],
                source_url=raw_obj["source_url"],
                content_type=raw_obj.get("content_type", "full_text"),
                content_scope=raw_obj.get("content_scope", "full_document"),
                publication_date=raw_obj.get("publication_date"),
                updated_date=raw_obj.get("updated_date"),
                source_metadata=raw_obj.get("source_metadata", {}),
                raw=raw_obj["raw"],
                processing=raw_obj["processing"],
                sections=compact_secs,
            )
        )
    return kept, dropped


def build_internal_v3_corpus(
    output_dir: Path,
    tokenizer,
    max_tokens: int = 380,
) -> dict:
    """Lắp ráp, chunk hóa, kiểm định và ghi toàn bộ kho nội bộ v3 ra output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[PublicDocument]] = {
        "rhm1": build_rhm1_documents(),
        "yhue": build_yhue_documents(),
        "hvqy": build_hvqy_documents(),
        "group_b": build_all_group_b_documents(),
    }
    bvrhm_kept, bvrhm_dropped = load_filtered_bvrhm_documents()
    groups["bvrhm"] = bvrhm_kept

    # Keep reviewed source corrections on rebuild, not just in generated JSONL.
    groups = {key: [repair_document(doc) for doc in docs] for key, docs in groups.items()}

    all_docs: list[PublicDocument] = []
    for key, docs in groups.items():
        all_docs.extend(docs)

    all_chunks = []
    counts_by_group: dict[str, dict] = {}
    for key, docs in groups.items():
        grp_chunks = 0
        for doc in docs:
            chunks = make_chunks(
                doc,
                tokenizer,
                max_tokens=max_tokens,
                overlap_words=16,
                tokenizer_name=MODEL,
                prefer_sentence_boundary=True,
            )
            validate_chunk_sources(doc, chunks)
            all_chunks.extend(chunks)
            grp_chunks += len(chunks)
        counts_by_group[key] = {"documents": len(docs), "chunks": grp_chunks}

    docs_path = output_dir / "documents.jsonl"
    chunks_path = output_dir / "chunks.jsonl"
    with docs_path.open("w", encoding="utf-8") as f:
        for d in all_docs:
            f.write(d.model_dump_json() + "\n")
    with chunks_path.open("w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(c.model_dump_json() + "\n")

    manifest = {
        "schema_version": "internal-v3-public-chunk-compatible",
        "source_review_version": REPAIR_VERSION,
        "sentence_boundary_version": "complete-sentences-v3",
        "tokenizer": MODEL,
        "max_tokens": max_tokens,
        "total_documents": len(all_docs),
        "total_chunks": len(all_chunks),
        "counts_by_group": counts_by_group,
        "bvrhm_kept": len(bvrhm_kept),
        "bvrhm_dropped": len(bvrhm_dropped),
        "bvrhm_dropped_items": bvrhm_dropped,
        "excluded_notes": [
            "HVQY Bài 6 (tr.84-94, phác đồ As2O3/cocain/lá lốt 2003) được loại bỏ vì đã có Chữa răng & Nội nha HMU Tập 1 Bài 4 và Tập 2 Bài 1.",
            "Nhóm C (646148802, bệnh lý PT RHM tập 2, Benh_Ly_Tuy_Quanh_Chop) đã loại bỏ hoàn toàn.",
            "Đã loại Tự lượng giá, Đáp án, Tài liệu tham khảo, Bảng tra từ và watermark Scribd/Bác sĩ Tooth/Tút.",
        ],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest
