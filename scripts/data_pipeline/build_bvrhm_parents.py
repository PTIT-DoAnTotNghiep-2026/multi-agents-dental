"""Gold-Standard Parent-Unit Builder for BVRHM (Tài liệu GDSK & Hỏi-Đáp 5 Bệnh viện RHM).

Builds `data/processed/internal_v4_staging/BVRHM/parents.jsonl` from
`data/processed/public_v1/corpus/bvrhm_documents.jsonl` with:
  - Curated filtering: BVRHM_DROP_IDS (69) + 14 verified junk/duplicate/advertorial/textbook-copy drops = 83 dropped, 110 kept.
  - Complete hygiene cleaning: strips hospital promo/contact/CTA blocks, related-post lists,
    references, standalone doctor bylines, scraped URLs, image captions, emojis, and
    intra-document verbatim duplicated blocks.
  - Exact conversion of all 5 structured HTML tables (4 perioperative drug cessation tables +
    1 pediatric periodontal systemic-condition table) into natural Vietnamese bullet prose (0 pipe chars).
  - Verified typo & safety fixes (e.g., removing erroneous straw instruction contradicting TW HN original,
    fixing "Nước bọt khỏe mạnh" -> "Nướu khỏe mạnh" in Table 1).
  - Semantic splitting of all >1,050 E5-token articles into cohesive ~400-1,000t Parents.
  - Hand-crafted natural spoken Vietnamese Line-1 titles (no ALL-CAPS, no clickbait, no `—`/` - `,
    no parenthetical lists, no word-separator `/`).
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
from src.data.internal_v3_builder import BVRHM_DROP_IDS

RAW_PATH = REPO / "data/processed/public_v1/corpus/bvrhm_documents.jsonl"
OUT_DIR = REPO / "data/processed/internal_v4_staging/BVRHM"
OUT_PATH = OUT_DIR / "parents.jsonl"
DROPS_PATH = OUT_DIR / "dropped_articles.json"

BOOK_CODE = "BVRHM"
BOOK_TITLE = "Tài liệu Giáo dục sức khỏe và Hỏi đáp Bệnh viện Răng Hàm Mặt"

# 14 verified additional drops beyond BVRHM_DROP_IDS (69)
EXTRA_DROPS: dict[str, str] = {
    "BVRHM-BVRHMHCM-e02c79174d": "Nội dung rỗng (134t): chỉ khuyên đưa trẻ đến BV RHM TP.HCM, không có hướng dẫn sơ cứu",
    "BVRHM-BVRHMHCM-48b8cbbd03": "Quảng bá ca lâm sàng chỉnh nha (219t): chỉ gồm 3 chú thích ảnh EF-line/Monoblock + giới thiệu bệnh viện",
    "BVRHM-BVRHMDN-b71412c621": "Nội dung phi y khoa (2,626t): bài giật tít yoga, bật nhảy, đạp xe, bấm huyệt chữa sâu răng",
    "BVRHM-BVRHMDN-26b12feb33": "Tin tức hội nghị và chính sách (816t): tường thuật triển lãm 2019 và đề án nhân lực Bộ Y tế, không phải hướng dẫn lâm sàng",
    "BVRHM-BVRHMDN-9559384193": "Bài PR quảng cáo bệnh viện tư (850t): quảng bá cấy ghép Implant All-on-4 tại BV RHM Sài Gòn",
    "BVRHM-BVRHMDN-08aca99de1": "Tin báo chí một khảo sát đơn lẻ (399t): tóm tắt khảo sát smartphone ĐH Tel Aviv, không có hướng dẫn xử trí",
    "BVRHM-CANTHO-5f3bd053e9": "Trùng lặp 93% với BVRHM-CANTHO-9a25e3fb85 kèm quảng bá địa chỉ bệnh viện",
    "BVRHM-TWHN-16485fb52a": "Trùng lặp 74% nội dung chăm sóc sau nhổ răng khôn với BVRHM-BVRHMDN-bda79cbcc8",
    "BVRHM-BVRHMDN-725309f415": "Sao chép 84.9% giáo trình YHUE (Chăm sóc răng miệng ban đầu)",
    "BVRHM-BVRHMDN-1d7f492714": "Sao chép 71.5% giáo trình RHM1 (Khớp cắn trung tâm)",
    "BVRHM-BVRHMDN-bf56707858": "Mảnh giáo trình sao chép RHM1 (38.4%, lẫn Hình 9. Cơ cắn)",
    "BVRHM-BVRHMDN-706fe671b2": "Mảnh giáo trình sao chép YHUE (30.1%, nhảy mục lỗi 1 -> 3.2.3 Hoại tử tủy)",
    "BVRHM-BVRHMDN-7c797da590": "Bài giảng sao chép chưa biên tập (6,351t, khối văn bản 13.6KB lẫn Hình 4, đã có ở YHUE và HVQY)",
    "BVRHM-BVRHMDN-096e9a1c5e": "Bài giảng thô nhiều lỗi OCR và sai kiến thức y khoa (ghi cam chanh chứa acid chlorhydric; đã có ở TAP1 và YDS1)",
}

# Section titles to skip completely
SKIP_SEC_RE = re.compile(
    r"^(?:Tài liệu tham khảo|Thông tin bạn nên biết|Lời kết|Thiên Châu|"
    r".*Địa chỉ uy tín.*|.*ở đâu uy tín.*|Chọn (?:lựa )?cơ sở nha khoa uy tín.*|"
    r"Ths\.?\s*Bs\.?CKII.*|Hình ảnh răng cửa được cắm lại[^\n]*)$",
    re.IGNORECASE,
)

# Standalone byline / source / caption / promo lines to drop
DROP_LINE_RE = re.compile(
    r"^(?:"
    r"https?://\S+|"
    r"\(?(?:Theo|Nguồn|Nguồn tin)\s*[:.]?\s*(?:vnexpress(?:\.net)?|Sức khỏe và [Đđ]ời sống|SKĐS|Sohu[^\n]*|https?://\S+|Bệnh viện[^\n]*)\)?\s*\.?|"
    r"\(Quang Tây\s*[–-]\s*theo[^\n]*\)\.?|"
    r"\(SKDS\)\s*[–-]\s*Ê buốt răng[^\n]*|"
    r"(?:PGS\.?\s*TS\.?\s*|BS(?:CKI+|CK2|\.CKI+|\.CK2)?\.?\s+)[^.?!\n]{2,55}\((?:Theo\s+)?(?:SKĐS|SK\s*&\s*ĐS|Sức khỏe[^\n]*)\s*\)\s*\.?|"
    r"(?:BS|BSCKI+|BSCK2|BS\.CKI+|ThS\.?\s*BS|TS\.?\s*BS|TS\.|PGS\.?\s*TS|DS\.?)[^.?!\n]{2,65}|"
    r"(?:Phó\s+)?Trưởng\s+[Kk]hoa[^\n]{0,80}|"
    r"Thông tin thuốc\s*[–-]\s*Dược lâm sàng:[^\n]*|"
    r"Xin cảm ơn\s+(?:ThS\.|TS\.|BS\.)[^\n]*|"
    r"(?:Phương Vân|Khuê Lăng)\.?|"
    r"[Ảả]nh minh họa\.?|"
    r"Hình ảnh\s+(?:Răng hàm trên|răng được điều trị tủy|Phẫu thuật làm sạch|răng cửa được cắm lại|tủy răng)[^\n]*|"
    r"Thiết bị kiểm tra hôi miệng\.?|"
    r"Chải răng đúng phương pháp giúp cải thiện hôi miệng\.?|"
    r"Sâu răng để lại lỗ thủng trên bề mặt răng\.?|"
    r"Khám răng định kỳ, điều trị sâu răng sớm để tránh biến chứng\.?|"
    r"Răng khôn là răng mọc muộn nhất dễ mọc lệch và mọc ngầm\.?|"
    r"Cảnh báo bất lợi trên răng miệng khi dùng buprenorphine trị rối loạn sử dụng opioid\.?|"
    r"\*?\s*An toàn cho người bệnh bắt đầu từ bước tầm soát cẩn thận!?|"
    r"\*?\s*Dược sĩ lâm sàng\s*[–-]\s*đồng hành cùng bạn vì sức khỏe bền vững!?|"
    r"\*?\s*Bệnh [Vv]iện Răng Hàm Mặt TP\.?\s*Hồ Chí Minh\s+(?:hỗ trợ khám|luôn sẵn sàng)[^\n]*|"
    r"Liên hệ ngay để được tư vấn[^\n]*|"
    r"Vui lòng liên hệ ngay với bệnh viện[^\n]*|"
    r"-\s*(?:Địa chỉ|Website|Giờ làm việc|Liên hệ các khoa chuyên môn):[^\n]*|"
    r"SKĐS|T/H"
    r")$",
    re.IGNORECASE,
)

# Promo paragraphs (drop whole block if matched)
DROP_BLOCK_PATTERNS = [
    re.compile(r"(?i)^Hiện nay,\s*tại khoa Chữa răng Nội nha,\s*Bệnh viện Răng Hàm Mặt"),
    re.compile(r"(?i)^Ở bệnh viện Răng Hàm Mặt thành phố,\s*với trang thiết bị hiện đại"),
    re.compile(r"(?i)^Tại Bệnh viện Răng Hàm Mặt Trung ương Hà Nội,\s*với đội ngũ bác sỹ chuyên sâu"),
    re.compile(r"(?i)^Hàng năm tại Khoa Răng trẻ em\s*[-–]\s*Bệnh viện RHMTWHN"),
    re.compile(r"(?i)^Để được tư vấn về phương pháp điều trị,\s*bạn nên đến Bệnh viện Răng Hàm Mặt TW Hà Nội"),
    re.compile(r"(?i)^Qua những thông tin trên đây,\s*hy vọng mọi người đã hiểu rõ.*liên hệ với chúng tôi"),
    re.compile(r"(?i)^Vui lòng liên hệ ngay với bệnh viện để được tư vấn"),
    re.compile(r"(?i)^TÀI LIỆU THAM KHẢO:?$"),
    re.compile(r"(?i)^(?:Drugs in the peri-operative|Kuwajerwala NK|Mercado DL|Personal communication|Reuben SS|Visser K|Whinney C)\b"),
]

# Targeted surgical text cleanups (typos, clinical safety fixes, scraped artifacts)
TEXT_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[🍓🥦\u200b\u00ad\ufeff]"), ""),
    (re.compile(r"\s*\(phần 1…\)\s*"), " "),
    (re.compile(r"\s*\((?:Hình \d+|hình ảnh|h/ả)\)"), ""),
    # Clinical safety fixes
    (re.compile(r"\s*Khi uống nước nên sử dụng ống hút\."), ""),
    (re.compile(r"\bĐánh răng 2 ngày 1 lần\b"), "Đánh răng 2 lần 1 ngày"),
    (re.compile(r"\bNước bọt khỏe mạnh \(màu hồng, săn chắc, cứng\)"), "Nướu khỏe mạnh (màu hồng, săn chắc, cứng)"),
    # Duplicated consecutive sentence in TWHCM-57ac7c35da
    (re.compile(r"mô mềm gọi là tủy răng, ở đó có động mạch, tĩnh mạch, thần kinh và các mao mạch bạch huyết của răng…\s*Răng chúng ta phía ngoài là men, bên trong là ngà, trong cùng là vùng mô mềm gọi là tủy răng, ở đó có động mạch, tĩnh mạch, thần kinh và các mao mạch bạch huyết của răng\."),
     "mô mềm gọi là tủy răng, ở đó có động mạch, tĩnh mạch, thần kinh và các mao mạch bạch huyết của răng."),
    # Verified spelling, spacing & punctuation fixes from source & API audit
    (re.compile(r"\bcđược\b"), "được"),
    (re.compile(r"\bsức-\s*khỏe\b", re.I), "sức khỏe"),
    (re.compile(r"\bM iệng\b"), "Miệng"),
    (re.compile(r"\b3\.\s*M áng nhai\b"), "3. Máng nhai"),
    (re.compile(r"\bkhôngdùng\b"), "không dùng"),
    (re.compile(r"\blạnhngoài\b"), "lạnh ngoài"),
    (re.compile(r"\bthởtheo\b"), "thở theo"),
    (re.compile(r"\bgâytích\b"), "gây tích"),
    (re.compile(r"\bchovi\b"), "cho vi"),
    (re.compile(r"\bdòtinh vi\b"), "dò tinh vi"),
    (re.compile(r"\bnhưchlorine dioxide\b"), "như chlorine dioxide"),
    (re.compile(r"vi khuẩn\.Nha sĩ"), "vi khuẩn. Nha sĩ"),
    (re.compile(r"Khô miệngNhét thức ăn"), "Khô miệng\n\nNhét thức ăn"),
    (re.compile(r"đáng kểở"), "đáng kể ở"),
    (re.compile(r"chữa trị\.Bệnh nhân"), "chữa trị. Bệnh nhân"),
    (re.compile(r"chân răng\.Đây"), "chân răng. Đây"),
    (re.compile(r"Bên cạnh đó,đối với"), "Bên cạnh đó, đối với"),
    (re.compile(r"thực hiệntỉ mỉ"), "thực hiện tỉ mỉ"),
    (re.compile(r"\bc ó thể\b"), "có thể"),
    (re.compile(r"\bgốc c eton\b"), "gốc ceton"),
    (re.compile(r"\bChoral Hydrate\b"), "Chloral Hydrate"),
    (re.compile(r"đánh răng trong ba trước khi đi khám bệnh"), "đánh răng trong ba giờ trước khi đi khám bệnh"),
    (re.compile(r"\bnhựa nhựa composite\b"), "nhựa composite"),
    (re.compile(r"\btrám trám vào\b"), "trám vào"),
    (re.compile(r"\bvới với amoxicillin\b"), "với amoxicillin"),
    (re.compile(r"\bgây gây trướng\b"), "gây trướng"),
    (re.compile(r"\bnguyên nhân gây gây mòn\b"), "nguyên nhân gây mòn"),
    (re.compile(r"\bcó thể có thể\b"), "có thể"),
    (re.compile(r"\bviitamin\b"), "vitamin"),
    (re.compile(r"\brăng răng ê buốt\b"), "răng ê buốt"),
    (re.compile(r"\bnhư như viêm nha chu\b"), "như viêm nha chu"),
    (re.compile(r"\btrãi qua\b"), "trải qua"),
    (re.compile(r"\bnướu vị viêm\b"), "nướu bị viêm"),
    (re.compile(r"\bsung lợi\b"), "sưng lợi"),
    (re.compile(r"\btrải ngang\b"), "chải ngang"),
    (re.compile(r"\btốt nhât\b"), "tốt nhất"),
    (re.compile(r"\btiểm ẩn\b"), "tiềm ẩn"),
    (re.compile(r"\bcó thề tách rời\b"), "có thể tách rời"),
    (re.compile(r"\bsẽ đươc tiến hành\b"), "sẽ được tiến hành"),
    (re.compile(r"\bbếnh lý\b"), "bệnh lý"),
    (re.compile(r"\bhiểu quả\b"), "hiệu quả"),
    (re.compile(r"\bbào gồm\b"), "bao gồm"),
    (re.compile(r"\bthậm chí ko có\b"), "thậm chí không có"),
    (re.compile(r"\btrụt nướu\b"), "tụt nướu"),
    (re.compile(r"\brất đep\b"), "rất đẹp"),
    (re.compile(r"\btính trạng Răng mọc lệch lạc\b"), "tình trạng răng mọc lệch lạc"),
    (re.compile(r"\bbú đem\b"), "bú đêm"),
    (re.compile(r"\bgây ra nhưng khó chịu\b"), "gây ra những khó chịu"),
    (re.compile(r"\bđat độ thẩm mỹ\b"), "đạt độ thẩm mỹ"),
    (re.compile(r"\btạo ra lổ trên bề mặt\b"), "tạo ra lỗ trên bề mặt"),
    (re.compile(r"\bđã thực hiện nghiên và họ\b"), "đã thực hiện nghiên cứu và họ"),
    (re.compile(r"\bđộc hại co trong\b"), "độc hại có trong"),
    (re.compile(r"chính mình như” mút tay"), "chính mình như: mút tay"),
    (re.compile(r"\bbậc phục huynh\b"), "bậc phụ huynh"),
    (re.compile(r"\bvậy liệu khác\b"), "vật liệu khác"),
    (re.compile(r"cao răng huyết thanh\.\s*Đừng đợi có cao răng mới đi lấy"), "cao răng huyết thanh.\n\nĐừng đợi có cao răng mới đi lấy"),
    (re.compile(r"Làm gì để phòng ngừa\?\s+Trong quá trình"), "Làm gì để phòng ngừa?\n\nTrong quá trình"),
    (re.compile(r"\bTrẻ nên hạn nho khô\b"), "Trẻ nên hạn chế nho khô"),
    (re.compile(r"hình dạng kích, thước răng"), "hình dạng, kích thước răng"),
    (re.compile(r"gia cầm\. thực phẩm lên men"), "gia cầm, thực phẩm lên men"),
    (re.compile(r"\bCác bổ sung vitamin B12\b"), "Cách bổ sung vitamin B12"),
    (re.compile(r"\bviêm tủy răng hường không phát hiện\b"), "viêm tủy răng thường không phát hiện"),
    (re.compile(r"\bviêm quanh răng mạng tính\b"), "viêm quanh răng mạn tính"),
    (re.compile(r"\bkỹ thuât\b"), "kỹ thuật"),
    (re.compile(r"\bbẹnh lý\b"), "bệnh lý"),
    (re.compile(r"ở bé có ít răng, sữa cần"), "ở bé có ít răng sữa, cần"),
    (re.compile(r"\blành viết thương\b"), "lành vết thương"),
    (re.compile(r"\bhạn chế việc chảy đặc biệt là\b"), "hạn chế việc chảy máu, đặc biệt là"),
    (re.compile(r"\bbác sĩ sẽ chỉ thuốc kháng sinh\b"), "bác sĩ sẽ chỉ định thuốc kháng sinh"),
    (re.compile(r"\byếu tố gây nhiễm\b"), "yếu tố gây nhiễu"),
    (re.compile(r"rối loạn vận động \( há miệng lệch, há miệng hạn chế…"), "rối loạn vận động (há miệng lệch, há miệng hạn chế)…"),
    (re.compile(r"\blà và nguyên nhân\b"), "và là nguyên nhân"),
    (re.compile(r"bình thường,\."), "bình thường."),
    (re.compile(r"\bđiều trị nôi nha\b"), "điều trị nội nha"),
    (re.compile(r"\bxung quang\b"), "xung quanh"),
    (re.compile(r"loại thuốc chữa bệnh nha chu, bisphosphonates"), "loại thuốc chữa bệnh loãng xương, bisphosphonates"),
    (re.compile(r"\btrích dẫn lưu mổ\b"), "chích rạch dẫn lưu mủ"),
    (re.compile(r"(?i)tại sao răng số 6 hay bị sâu\?\?\?\s*bệnh lý thiểu sản,\s*r6 bình thường,\s*r6 sâu hố rãnh"),
     "Tại sao răng số 6 hay bị sâu?"),
    # Clean trailing inline hospital promo sentences in otherwise good paragraphs
    (re.compile(r"\s*Hãy liên hệ với chúng tôi để được tư vấn[^\n]*$", re.I), ""),
    (re.compile(r"\s*Vui lòng liên hệ ngay với bệnh viện để được tư vấn và hỗ trợ kịp\s*thời\.?", re.I), ""),
    (re.compile(r"\s*Liên hệ ngay để được tư vấn và đặt lịch hẹn khám:[\s\S]*$", re.I), ""),
    (re.compile(r"\s*Nếu bạn đang gặp một trong số những dấu hiệu bệnh trên hãy đến khám tại Bệnh viện Răng Hàm Mặt TW Hà Nội[^\n]*$", re.I),
     " Nếu có các dấu hiệu trên, người bệnh nên đi khám chuyên khoa răng hàm mặt sớm để được chẩn đoán và điều trị kịp thời."),
    (re.compile(r"\s*Khi có những triệu chứng trên,\s*bệnh nhân nên đến khám ngay tại Bệnh viện Răng Hàm Mặt TP\.HCM để được Bác sĩ chẩn đoán và điều trị tuỷ kịp thời nếu cần\.", re.I),
     " Khi có những triệu chứng trên, bệnh nhân nên đến khám chuyên khoa răng hàm mặt sớm để được bác sĩ chẩn đoán và điều trị tủy kịp thời."),
]

# Hand-crafted natural spoken Vietnamese titles for ALL single-Parent kept docs (86 docs)
SINGLE_TITLES: dict[str, str] = {
    "BVRHM-TWHCM-35f548bc92": "Nguyên nhân, biến chứng và hướng xử trí khi bị sưng đau ở vùng răng khôn",
    "BVRHM-TWHCM-f992debf37": "Vai trò của việc giữ răng thật đối với chức năng ăn nhai và chăm sóc răng miệng ở người cao tuổi",
    "BVRHM-TWHCM-26f59e0213": "Lưu ý tái khám và theo dõi định kỳ khi sử dụng hàm giả tháo lắp lâu năm ở người cao tuổi",
    "BVRHM-TWHCM-da54b3398e": "Cách sơ cứu và hướng xử trí kịp thời khi bị chấn thương răng",
    "BVRHM-TWHCM-0cb9311766": "Nguyên nhân, tác hại của đau răng và rụng răng ở người cao tuổi cùng lời khuyên không tự nhổ răng",
    "BVRHM-TWHCM-f32c0db5dd": "Những lưu ý cầm máu, giảm sưng và chăm sóc sau khi nhổ răng tiểu phẫu",
    "BVRHM-TWHCM-dac3fd1242": "Nguyên nhân và các biện pháp điều trị tình trạng ê buốt răng",
    "BVRHM-TWHCM-60c2dc79a5": "Hướng dẫn chăm sóc răng miệng an toàn cho phụ nữ trong thời kỳ mang thai",
    "BVRHM-BVRHMHCM-77056627b1": "Các nguy cơ bệnh lý toàn thân và thuốc cần tầm soát trước khi thực hiện thủ thuật răng miệng",
    "BVRHM-BVRHMHCM-a7f65c0bdf": "Nguyên nhân, các bệnh răng miệng thường gặp và cách phòng tránh ở người bị bệnh tiểu đường",
    "BVRHM-BVRHMHCM-02129728d6": "Khuyến cáo các nhóm thuốc cần ngừng sử dụng và thời gian ngưng trước khi phẫu thuật răng hàm mặt",
    "BVRHM-BVRHMHCM-6d905da9ed": "Các trường hợp và dấu hiệu chỉ định cần trám răng bảo tồn mô răng",
    "BVRHM-BVRHMHCM-09bfad829f": "Những thói quen sinh hoạt không tốt dễ làm tổn thương và mài mòn răng",
    "BVRHM-BVRHMHCM-963487afdc": "Nguyên nhân sâu răng sữa do bú bình và cách chăm sóc phòng ngừa cho trẻ nhỏ",
    "BVRHM-BVRHMHCM-8d31c0a3ab": "Giải đáp tầm quan trọng và lợi ích của việc khám chăm sóc răng miệng định kỳ",
    "BVRHM-BVRHMHCM-3a3440b871": "Giải đáp các thắc mắc thường gặp của trẻ em về sâu răng, răng sữa, cách chải răng và kem đánh răng",
    "BVRHM-BVRHMHCM-d76ee853ba": "Khái niệm, vai trò của mô nướu sừng hóa và giải pháp ghép nướu khi thiếu hụt quanh răng hoặc implant",
    "BVRHM-BVRHMHCM-fa58724721": "Các rối loạn cơ chức năng do thói quen xấu ở trẻ em và lợi ích của điều trị sớm",
    "BVRHM-BVRHMHCM-94a4ca4345": "Các giải pháp phục hình thay thế răng cho người bị mất răng",
    "BVRHM-BVRHMHCM-24a4e4ad33": "Những thay đổi răng miệng thường gặp và cách chăm sóc cho phụ nữ mang thai",
    "BVRHM-BVRHMHCM-8cb8e27e7e": "Nguyên nhân bệnh răng miệng phổ biến, lưu ý khi tự dùng thuốc giảm đau và dấu hiệu chảy máu chân răng",
    "BVRHM-BVRHMHCM-e53b1ace5e": "Vai trò của vitamin C với chảy máu chân răng, liên hệ bệnh răng miệng với tim mạch và cách phòng ngừa viêm nha chu",
    "BVRHM-BVRHMHCM-ac6a5d6d8e": "Các phương pháp điều trị bệnh sâu răng theo mức độ tổn thương",
    "BVRHM-BVRHMHCM-2843e3ee3b": "Các biến chứng nguy hiểm có thể xảy ra khi sâu răng không được điều trị",
    "BVRHM-BVRHMHCM-83787f8c07": "Nguyên nhân, triệu chứng và cách phòng ngừa bệnh sâu răng thường gặp",
    "BVRHM-BVRHMHCM-739723a0f1": "Các phương pháp điều trị bảo tồn và can thiệp chứng loạn năng khớp thái dương hàm",
    "BVRHM-BVRHMHCM-d5214615a5": "Dấu hiệu nhận biết và các nguyên nhân gây loạn năng khớp thái dương hàm",
    "BVRHM-BVRHMHCM-0394d23774": "Khái niệm, mức độ nguy hiểm và lưu ý điều trị loạn năng khớp thái dương hàm",
    "BVRHM-BVRHMHCM-9bad4996b1": "Ý nghĩa của phẫu thuật nha chu trong việc bảo tồn răng thật và giảm lo lắng cho người bệnh",
    "BVRHM-BVRHMHCM-06a4663afc": "Quy trình thực hiện phẫu thuật nha chu và chăm sóc cơ bản cho người bệnh",
    "BVRHM-BVRHMHCM-402082f988": "Các loại phẫu thuật nha chu phổ biến trong điều trị bệnh lý mô quanh răng",
    "BVRHM-BVRHMHCM-9413d94006": "Các trường hợp chỉ định khi nào cần thực hiện phẫu thuật nha chu",
    "BVRHM-BVRHMHCM-2476e54678": "Quy trình các bước thực hiện điều trị tủy răng và phục hồi sau chữa tủy",
    "BVRHM-BVRHMHCM-d6100b43b5": "Khái niệm, triệu chứng cảnh báo và hậu quả khi không điều trị tủy răng hoặc điều trị nội nha",
    "BVRHM-BVRHMHCM-3fe998ba60": "Các dấu hiệu và tình huống chỉ định khi nào nên đi trám răng",
    "BVRHM-BVRHMHCM-6b526dbcd2": "Nguyên nhân và các cách khắc phục nỗi sợ nha khoa hiệu quả khi đi khám răng",
    "BVRHM-BVRHMHCM-7374b5d46c": "Giải đáp răng bị ê buốt nên dùng thuốc gì và các biện pháp giảm ê buốt hiệu quả",
    "BVRHM-BVRHMHCM-48bdc0cc3d": "Khái niệm chỉ tơ nha khoa, hướng dẫn cách sử dụng đúng và các sai lầm thường gặp",
    "BVRHM-BVRHMHCM-f7681074ee": "Giải đáp bệnh sâu răng có gây mất răng vĩnh viễn không cùng triệu chứng, nguyên nhân và cách điều trị",
    "BVRHM-BVRHMHCM-088e1beabd": "Cơ chế hình thành cao răng, tác hại, các phương pháp lấy cao răng và cách phòng ngừa",
    "BVRHM-BVRHMHCM-a358a2bb13": "Khái niệm, dấu hiệu nhận biết và hướng xử trí áp xe má và lỗ dò ngoài má",
    "BVRHM-BVRHMHCM-bec1b65963": "Nguyên nhân, dấu hiệu nhận biết và các biện pháp dự phòng bệnh sâu răng",
    "BVRHM-BVRHMHCM-53b9273156": "Khái niệm điều trị nội nha hay chữa tủy răng và các hình thức điều trị phổ biến",
    "BVRHM-BVRHMDN-2c839e6b63": "Tần suất đánh răng mỗi ngày và biện pháp vệ sinh giúp phòng tránh hôi miệng",
    "BVRHM-BVRHMDN-677806ca78": "Nguyên nhân, dấu hiệu nhận biết và hướng xử trí tình trạng rạn nứt men răng",
    "BVRHM-BVRHMDN-a310cf1f30": "Nguyên nhân, triệu chứng, biến chứng và cách phòng ngừa bệnh viêm tủy răng ở trẻ em",
    "BVRHM-BVRHMDN-4b5bf7f976": "Những thói quen có lợi và những thói quen gây hại nhất cho sức khỏe răng miệng",
    "BVRHM-BVRHMDN-2c2de382b0": "Nguyên nhân, tác hại và hướng xử trí tật nghiến răng gây hại cho răng và khớp hàm",
    "BVRHM-BVRHMDN-ed5152d4e8": "Các mẹo vệ sinh và chăm sóc răng miệng đúng cách hằng ngày cho trẻ nhỏ",
    "BVRHM-BVRHMDN-38ebe1f99c": "Giải đáp vệ sinh răng miệng kém có làm tăng nguy cơ ung thư vòm họng không",
    "BVRHM-BVRHMDN-db4ca03caa": "Những loại đồ ăn và thức uống dễ làm hỏng men răng và gây sâu răng ở trẻ em",
    "BVRHM-BVRHMDN-689ac461c3": "Giải thích lý do không nên đánh răng ngay sau khi bị nôn mửa và cách xử trí đúng",
    "BVRHM-BVRHMDN-73c70b7be0": "Bốn thói quen xấu thường gặp gây ảnh hưởng đến bệnh lý răng miệng ở trẻ em",
    "BVRHM-BVRHMDN-c08fac58c7": "Nguy cơ viêm nhiễm và biến chứng răng miệng từ phục hình răng sứ không đạt chuẩn",
    "BVRHM-BVRHMDN-12c37f6765": "Hướng dẫn chăm sóc răng miệng hằng ngày giúp phòng bệnh và bảo vệ sức khỏe toàn thân",
    "BVRHM-BVRHMDN-0f13f7da84": "Hướng dẫn đánh răng đúng cách và những lưu ý an toàn khi tẩy trắng răng",
    "BVRHM-BVRHMDN-ac3fb03bdb": "Năm nhóm thực phẩm có lợi nên bổ sung hằng ngày giúp răng chắc khỏe",
    "BVRHM-BVRHMDN-bda79cbcc8": "Thời điểm nhổ răng khôn phù hợp, các triệu chứng thường gặp và hướng dẫn chăm sóc sau nhổ",
    "BVRHM-BVRHMDN-6a313ef474": "Lý do cần duy trì chăm sóc răng miệng đúng cách để ngăn ngừa bệnh lý răng nướu",
    "BVRHM-BVRHMDN-6942bffd7d": "Năm loại thực phẩm giàu dinh dưỡng nên ăn để duy trì hàm răng khỏe mạnh",
    "BVRHM-BVRHMDN-5fd62fed7c": "Nguyên nhân và các cách khắc phục chứng chảy máu chân răng hiệu quả",
    "BVRHM-BVRHMDN-00da2c1769": "Các biện pháp chăm sóc răng miệng hằng ngày và năm loại thực phẩm có lợi cho răng",
    "BVRHM-BVRHMDN-991c68cc7e": "Dấu hiệu nhận biết, đặc điểm lâm sàng và hướng xử trí bệnh thiếu răng bẩm sinh hoặc hội chứng loạn sản ngoại bì",
    "BVRHM-BVRHMDN-b276b7db54": "Sáu thói quen bảo quản và sử dụng sai khiến bàn chải đánh răng tích tụ vi khuẩn gây bệnh",
    "BVRHM-BVRHMDN-b9c9ff064c": "Ảnh hưởng của thói quen mút tay lên sự phát triển bộ răng và cách giúp trẻ bỏ tật mút tay",
    "BVRHM-BVRHMDN-5bd3d26c09": "Giải thích lý do không nên súc miệng ngay sau khi đánh răng và các mẹo giữ răng khỏe hơn",
    "BVRHM-BVRHMDN-72d036a158": "Giải đáp nhổ răng khôn số 8 có nguy hiểm không và các biến chứng cần lưu ý",
    "BVRHM-TWHN-004a3a3270": "Khái niệm răng khôn, các trường hợp nên giữ lại và chỉ định khi nào cần nhổ bỏ",
    "BVRHM-TWHN-2121b93f18": "Tầm quan trọng và các phương pháp điều trị bảo tồn tủy răng trong nha khoa",
    "BVRHM-TWHN-8730770bbf": "Khái niệm, triệu chứng, nguyên nhân và định hướng điều trị bệnh viêm tủy răng",
    "BVRHM-TWHN-cbadf123d7": "Đặc điểm, bất thường bám thấp và hướng xử trí phanh môi hoặc phanh lưỡi",
    "BVRHM-TWHN-3a037dfa99": "Ảnh hưởng của bệnh nha chu lên sức khỏe toàn thân như tim mạch, tiểu đường và thai kỳ",
    "BVRHM-TWHN-66b18759f2": "Triệu chứng, nguyên nhân và cách điều trị hiệu quả bệnh viêm quanh răng hay nha chu",
    "BVRHM-TWHN-27d9ea2cb7": "Hướng dẫn cách chải răng và vệ sinh răng miệng đúng cách khi đang đeo mắc cài nắn chỉnh",
    "BVRHM-TWHN-894bcf6673": "Vai trò của răng hàm vĩnh viễn số 6 và những vấn đề cần quan tâm chăm sóc ở trẻ em",
    "BVRHM-TWHN-d287f253b1": "Đặc điểm, nguy cơ ảnh hưởng mầm răng vĩnh viễn và hướng xử trí chấn thương răng sữa",
    "BVRHM-TWHN-7737f12498": "Khái niệm, chỉ định và những điều cần biết về điều trị nội nha phẫu thuật",
    "BVRHM-TWHN-eac7285519": "Phân loại các dạng chấn thương răng thường gặp và cách xử trí cấp cứu ban đầu",
    "BVRHM-CANTHO-367574372e": "Hướng dẫn thời điểm và cách nhổ răng sữa an toàn, đúng kỹ thuật cho trẻ em",
    "BVRHM-CANTHO-9a25e3fb85": "Chín thói quen xấu thường gặp gây lệch lạc răng và xương hàm ở trẻ em",
    "BVRHM-CANTHO-6501e4d593": "Các tai biến thường gặp khi mọc răng khôn số 8 hàm dưới và hướng xử trí",
}


def normalize_vi_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_text_block(raw: str) -> str:
    txt = unicodedata.normalize("NFC", raw or "").strip()
    if not txt:
        return ""
    for pat in DROP_BLOCK_PATTERNS:
        if pat.search(txt):
            return ""
    # Unwrap artificial HTML line breaks inside paragraphs while preserving bullet lines
    bullet_re = re.compile(r"^(?:[-+–•❖*·]|\d+[.)])\s+")
    clean_paras: list[str] = []
    for raw_para in re.split(r"\n\s*\n", txt):
        lines = [ln.strip() for ln in raw_para.splitlines() if ln.strip()]
        kept_lines = [ln for ln in lines if not DROP_LINE_RE.match(ln)]
        if not kept_lines:
            continue
        cur: list[str] = []
        sub_paras: list[str] = []
        for ln in kept_lines:
            if bullet_re.match(ln) and cur:
                sub_paras.append(" ".join(cur))
                cur = [ln]
            else:
                cur.append(ln)
        if cur:
            sub_paras.append(" ".join(cur))
        for sp in sub_paras:
            sp = re.sub(r"\s{2,}", " ", sp).strip()
            for pat, repl in TEXT_FIXES:
                sp = pat.sub(repl, sp)
            sp = sp.strip()
            if sp and not DROP_LINE_RE.match(sp):
                clean_paras.append(sp)
    return normalize_vi_text("\n\n".join(clean_paras))


def table_to_prose(doc_id: str, sec_title: str, tbl: dict[str, Any]) -> str:
    """Convert structured BVRHM HTML tables to 100% factual natural Vietnamese bullet prose."""
    by_row: dict[int, dict[int, str]] = defaultdict(dict)
    for cell in tbl.get("cells") or []:
        r = int(cell["row"])
        c = int(cell["column"])
        val = re.sub(r"\s+", " ", (cell.get("text") or "").strip())
        by_row[r][c] = val
    rows = sorted(by_row)
    if not rows:
        return ""

    if doc_id == "BVRHM-BVRHMHCM-02129728d6":
        # 3-column table: Thuốc/Thành phần | Ngưng trước mổ | Ghi chú
        bullets: list[str] = []
        for r in rows[1:]:
            drug = by_row[r].get(0, "").strip()
            stop = by_row[r].get(1, "").strip()
            note = by_row[r].get(2, "").strip()
            if not drug:
                continue
            stop = stop.replace("Giảm liều/điều chỉnh", "giảm liều hoặc điều chỉnh")
            note = note.replace(" & ", " và ")
            action = f"{stop} trước mổ" if stop.lower().startswith("giảm liều") else f"ngưng trước mổ {stop}"
            if note:
                note_lo = note[0].lower() + note[1:] if len(note) > 1 and not note[:3].isupper() else note
                bullets.append(f"- {drug}: {action}; lưu ý: {note_lo}.")
            else:
                bullets.append(f"- {drug}: {action}.")
        return "\n".join(bullets)

    if doc_id == "BVRHM-BVRHMDN-c9e7063af6":
        # 2x2 matrix of healthy/diseased gingiva vs healthy/lost alveolar bone
        r1c2 = by_row.get(1, {}).get(2, "")
        r2c1 = by_row.get(2, {}).get(1, "")
        r2c2 = by_row.get(2, {}).get(2, "")

        def _split_items(raw_cell: str) -> list[str]:
            # Normalize en-dash separators into clean list items
            cleaned = re.sub(r"\s*[–—]\s*", "\n", raw_cell).strip()
            items = [re.sub(r"\s+", " ", x).strip(" .") for x in cleaned.splitlines() if x.strip()]
            return items

        parts: list[str] = []
        parts.append("Phân loại các tình trạng toàn thân và bẩm sinh liên quan đến bệnh nha chu ở trẻ em và thanh thiếu niên:")
        parts.append("\nNhóm 1: Nướu khỏe mạnh (màu hồng, săn chắc) nhưng có bệnh xương hoặc mất xương ổ răng:")
        for it in _split_items(r1c2):
            parts.append(f"- {it}")
        parts.append("\nNhóm 2: Nướu bị bệnh (ban đỏ, xuất huyết) nhưng xương ổ răng khỏe mạnh (không mất xương ổ răng):")
        for it in _split_items(r2c1):
            parts.append(f"- {it}")
        parts.append("\nNhóm 3: Nướu bị bệnh (ban đỏ, xuất huyết) kèm bệnh xương hoặc mất xương ổ răng:")
        for it in _split_items(r2c2):
            parts.append(f"- {it}")
        return "\n".join(parts)

    # Generic fallback (never expected to trigger for BVRHM)
    hdr = [by_row[rows[0]].get(c, "") for c in sorted(by_row[rows[0]])]
    out_lines: list[str] = []
    for r in rows[1:]:
        vals = [f"{hdr[i]}: {by_row[r].get(i, '')}" for i in range(len(hdr)) if by_row[r].get(i, "")]
        if vals:
            out_lines.append("- " + "; ".join(vals) + ".")
    return "\n".join(out_lines)


def extract_clean_sections(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Return list of cleaned sections: {idx, title, blocks: [str]} with intra-doc dedup."""
    did = doc["document_id"]
    seen_blocks: set[str] = set()
    out: list[dict[str, Any]] = []

    for si, sec in enumerate(doc.get("sections") or []):
        st = unicodedata.normalize("NFC", (sec.get("title") or "").strip())
        if SKIP_SEC_RE.match(st):
            continue
        cleaned_blocks: list[str] = []
        stop_refs = False
        for blk in sec.get("blocks") or []:
            if stop_refs:
                break
            if blk.get("table"):
                prose = table_to_prose(did, st, blk["table"])
                if prose:
                    cleaned_blocks.append(prose)
                continue
            raw_t = (blk.get("text") or "").strip()
            if re.match(r"(?i)^TÀI LIỆU THAM KHẢO:?$", raw_t):
                stop_refs = True
                break
            ct = clean_text_block(raw_t)
            if not ct:
                continue
            # Deduplicate exact repeated blocks inside same doc (catches c41334b0b9 subheadings & body + 77056627b1)
            norm_key = re.sub(r"\s+", " ", ct).strip().lower()
            min_dup_len = 14 if did == "BVRHM-BVRHMDN-c41334b0b9" else 35
            if len(norm_key) >= min_dup_len and norm_key in seen_blocks:
                continue
            if len(norm_key) >= min_dup_len:
                seen_blocks.add(norm_key)
            cleaned_blocks.append(ct)
        out.append({"idx": si, "title": st, "blocks": cleaned_blocks})
    return out


def render_sections(
    secs: list[dict[str, Any]],
    doc_title: str,
    include_root_heading: bool = False,
) -> str:
    parts: list[str] = []
    norm_doc_title = re.sub(r"\s+", " ", doc_title).strip().lower()
    for s in secs:
        st = s["title"].strip()
        blks = [b for b in s["blocks"] if b.strip()]
        if not blks:
            continue
        norm_st = re.sub(r"\s+", " ", st).strip().lower()
        # Include section heading if it's a subheading (not identical to raw doc title)
        if st and (include_root_heading or norm_st != norm_doc_title):
            # Clean leading `* ` in TW HN subheadings like `* Nên làm` and apply TEXT_FIXES
            clean_st = re.sub(r"^\*\s+", "", st).strip()
            for pat, repl in TEXT_FIXES:
                clean_st = pat.sub(repl, clean_st)
            clean_st = clean_st.strip()
            # Avoid duplicating if first block already starts with this heading
            if clean_st and not DROP_LINE_RE.match(clean_st) and not blks[0].lower().startswith(clean_st.lower()[:35]):
                parts.append(clean_st)
        parts.extend(blks)
    return normalize_vi_text("\n\n".join(parts))


def split_document(doc: dict[str, Any], secs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Return list of (parent_title, parent_body) for one source document."""
    did = doc["document_id"]
    doc_title = doc["title"]
    sec_by_idx = {s["idx"]: s for s in secs}

    def _from_idxs(idxs: list[int]) -> str:
        chosen = [sec_by_idx[i] for i in idxs if i in sec_by_idx]
        return render_sections(chosen, doc_title)

    # Special case: e53b1ace5e (P.2) has duplicated intro b00 from 8cb8e27e7e (P.1)
    if did == "BVRHM-BVRHMHCM-e53b1ace5e":
        s0 = secs[0]
        blks = [b for b in s0["blocks"] if not b.startswith("Mặc dù tầm quan trọng của sức khỏe răng miệng")]
        return [(SINGLE_TITLES[did], normalize_vi_text("\n\n".join(blks)))]

    # Special case: 77056627b1 had duplicated b08/b09 under item 3 (dedup removes second copy,
    # leaving item 3 wrongly carrying item 4's body and item 4 empty -> fix cleanly by moving the 2 bullets to item 4!)
    if did == "BVRHM-BVRHMHCM-77056627b1":
        blks = list(secs[0]["blocks"])
        # Reconstruct cleanly from raw blocks without mismatching item 3 & 4
        raw_blks = [clean_text_block(b.get("text") or "") for b in (doc["sections"][0].get("blocks") or [])]
        raw_blks = [b for b in raw_blks if b]
        fixed: list[str] = []
        skip_next = 0
        for i, b in enumerate(raw_blks):
            if skip_next > 0:
                skip_next -= 1
                continue
            fixed.append(b)
            # Right after "3.Dị ứng thuốc – đặc biệt là kháng sinh và thuốc tê", skip its accidentally pasted copy of item 4's 2 bullets
            if b.startswith("3.") and i + 2 < len(raw_blks) and "Sốt, ho, viêm hô hấp" in raw_blks[i + 1]:
                skip_next = 2
        return [(SINGLE_TITLES[did], normalize_vi_text("\n\n".join(fixed)))]

    # --- 29 Multi-Parent Split Specs (all >1,050 E5 tokens) ---
    if did == "BVRHM-TWHCM-0c6179f9bb":
        blks = secs[0]["blocks"]
        cut = next(i for i, b in enumerate(blks) if b.startswith("VẬY TRẺ ĐAU RĂNG SỮA"))
        return [
            ("Tác hại và biến chứng khi không điều trị răng sữa bị sâu hoặc viêm tủy ở trẻ em",
             normalize_vi_text("\n\n".join(blks[:cut]))),
            ("Phương pháp điều trị bảo tồn răng sữa đau và hướng dẫn cha mẹ chăm sóc trẻ",
             normalize_vi_text("\n\n".join(blks[cut:]))),
        ]

    if did == "BVRHM-TWHCM-ed23b202bc":
        blks = secs[0]["blocks"]
        cut = next(i for i, b in enumerate(blks) if b.startswith("Người mắc bệnh toàn thân, có yếu tố nguy cơ cao thường mắc"))
        return [
            ("Nguyên tắc an toàn và thông tin cần chuẩn bị khi người mắc bệnh toàn thân đi khám răng miệng",
             normalize_vi_text("\n\n".join(blks[:cut]))),
            ("Các bệnh lý răng miệng thường gặp, nguy cơ can thiệp và cách chăm sóc cho người có bệnh nền",
             normalize_vi_text("\n\n".join(blks[cut:]))),
        ]

    if did == "BVRHM-TWHCM-57ac7c35da":
        return [
            ("Cấu tạo tủy răng và nguyên nhân khiến răng bị yếu sau điều trị tủy",
             _from_idxs([0])),
            ("Lập kế hoạch và lựa chọn vật liệu phục hồi thân răng sau điều trị tủy",
             _from_idxs([1, 2])),
        ]

    if did == "BVRHM-BVRHMHCM-0218657a26":
        return [
            ("Triệu chứng và nguyên nhân gây viêm lợi sau khi làm răng sứ",
             _from_idxs(list(range(0, 10)))),
            ("Cách khắc phục và phòng ngừa tình trạng viêm lợi sau khi làm răng sứ",
             _from_idxs([10, 11, 12, 13, 14, 16])),
        ]

    if did == "BVRHM-BVRHMHCM-c475ff97b4":
        return [
            ("Giải đáp làm răng sứ có gây hôi miệng không và các nguyên nhân thường gặp",
             _from_idxs(list(range(0, 8)))),
            ("Cách điều trị và phòng ngừa tình trạng hôi miệng sau khi làm răng sứ",
             _from_idxs(list(range(8, 15)))),
        ]

    if did == "BVRHM-BVRHMHCM-d6301c82ce":
        return [
            ("Giải đáp làm răng sứ có đau không và các nguyên nhân gây đau nhức sau bọc răng sứ",
             _from_idxs(list(range(0, 11)))),
            ("Cách xử lý giảm đau tại nhà và khi nào cần đến nha khoa sau khi bọc răng sứ bị nhức",
             _from_idxs(list(range(11, 17)))),
            ("Các lưu ý chăm sóc, ăn uống và theo dõi để tránh đau nhức sau khi làm răng sứ",
             _from_idxs(list(range(17, 23)))),
        ]

    if did == "BVRHM-BVRHMHCM-ea927628b8":
        return [
            ("Khái niệm và các nguyên nhân thường gặp gây chứng hôi miệng",
             _from_idxs([0, 1])),
            ("Phương pháp điều trị chứng hôi miệng theo từng nguyên nhân cụ thể",
             _from_idxs([2, 3])),
        ]

    if did == "BVRHM-BVRHMHCM-55392d133a":
        return [
            ("Giải đáp sức khỏe răng miệng tốt hay xấu có phải do di truyền không",
             _from_idxs([0])),
            ("Hướng dẫn chăm sóc răng miệng, chế độ ăn uống, bỏ thói quen xấu và thăm khám định kỳ",
             _from_idxs([1, 2, 3, 4, 5])),
        ]

    if did == "BVRHM-BVRHMDN-ad9f11fc98":
        return [
            ("Tác hại và biến chứng khi trì hoãn nhổ răng khôn mọc lệch hoặc mọc ngầm",
             _from_idxs([0])),
            ("Rủi ro có thể gặp khi nhổ răng khôn và hướng dẫn chăm sóc giảm đau cầm máu sau nhổ",
             _from_idxs([1])),
        ]

    if did == "BVRHM-BVRHMDN-0c4e03f747":
        return [
            ("Nguyên nhân, đặc điểm và dấu hiệu nhận biết răng mọc lạc chỗ",
             _from_idxs([0, 1, 2, 3, 4])),
            ("Cách xử lý răng mọc lạc chỗ và lời khuyên chăm sóc sau phẫu thuật",
             _from_idxs([5, 6])),
        ]

    if did == "BVRHM-BVRHMDN-0f3d28f788":
        s0 = sec_by_idx[0]["blocks"]
        s1 = sec_by_idx[1]["blocks"]
        cut = next(i for i, b in enumerate(s1) if b.startswith("Điều trị răng nhạy cảm không khó"))
        part_a = normalize_vi_text("\n\n".join(s0 + ["Nguyên nhân gây răng ê buốt, nhạy cảm"] + s1[:cut]))
        part_b = normalize_vi_text("\n\n".join(s1[cut:]))
        return [
            ("Cấu tạo răng và các nguyên nhân phổ biến gây răng ê buốt nhạy cảm", part_a),
            ("Các biện pháp chăm sóc tại nhà và can thiệp nha khoa điều trị răng ê buốt nhạy cảm", part_b),
        ]

    if did == "BVRHM-BVRHMDN-d213760ed4":
        return [
            ("Tám nguyên nhân thường gặp khiến răng mọc lệch lạc",
             _from_idxs([0, 1])),
            ("Ảnh hưởng của tình trạng răng mọc lệch lạc và lời khuyên khám định kỳ từ thầy thuốc",
             _from_idxs([2])),
        ]

    if did == "BVRHM-BVRHMDN-2c82ed2e80":
        return [
            ("Vai trò của vitamin A và vitamin D đối với sức khỏe xương và răng",
             _from_idxs([0, 1, 2])),
            ("Vai trò của vitamin C, vitamin K và vitamin B12 đối với sức khỏe xương và răng",
             _from_idxs([3, 4, 5])),
        ]

    if did == "BVRHM-BVRHMDN-631b789304":
        return [
            ("Nguyên nhân, triệu chứng điển hình và nguyên tắc điều trị bệnh viêm tủy răng",
             _from_idxs([1, 2])),
            ("Cách phòng tránh viêm tủy răng hiệu quả và lời khuyên giữ răng khỏe mạnh",
             _from_idxs([3, 4])),
        ]

    if did == "BVRHM-BVRHMDN-805f981ac6":
        s1 = render_sections([sec_by_idx[1]], doc_title)
        s2_blks = sec_by_idx[2]["blocks"]
        cut = next(i for i, b in enumerate(s2_blks) if "Vitamin A:" in b)
        part_a = normalize_vi_text(s1 + "\n\nCác vitamin thiếu hụt ảnh hưởng đến sức khỏe răng miệng\n\n" + "\n\n".join(s2_blks[:cut]))
        part_b = normalize_vi_text("\n\n".join(s2_blks[cut:]))
        return [
            ("Ảnh hưởng của vitamin đến cấu trúc răng và tác hại khi thiếu vitamin D hoặc canxi", part_a),
            ("Vai trò và nguồn thực phẩm bổ sung vitamin A, vitamin nhóm B và vitamin K đối với sức khỏe răng miệng", part_b),
        ]

    if did == "BVRHM-BVRHMDN-962b49e089":
        return [
            ("Tổng quan, nguyên nhân và triệu chứng của bệnh viêm tủy răng",
             _from_idxs([1, 2, 3])),
            ("Các phương pháp điều trị viêm tủy răng theo từng mức độ tổn thương",
             _from_idxs([4])),
        ]

    if did == "BVRHM-BVRHMDN-c41334b0b9":
        # After intra-doc dedup, b16-b25 duplicate blocks are already removed!
        blks = sec_by_idx[1]["blocks"]
        lead = sec_by_idx[1]["title"].strip()
        cut = next(i for i, b in enumerate(blks) if b.startswith("Khô miệng và lưỡi gây sâu răng"))
        part_a = normalize_vi_text("\n\n".join([lead] + blks[:cut]))
        part_b = normalize_vi_text("\n\n".join(blks[cut:]))
        return [
            ("Mối liên hệ giữa bệnh răng nướu với bệnh tim mạch, tiểu đường, rối loạn ăn uống, HIV, viêm khớp, bệnh thận và sinh non", part_a),
            ("Mối liên hệ giữa khô miệng, thuốc đang dùng, căng thẳng, loãng xương và thiếu máu với sức khỏe răng miệng", part_b),
        ]

    if did == "BVRHM-BVRHMDN-8309d82f0b":
        return [
            ("Nguyên nhân gây bệnh viêm quanh răng mạn tính từ tình trạng viêm lợi kéo dài",
             _from_idxs([1, 2])),
            ("Diễn biến của bệnh viêm quanh răng mạn tính và hướng xử trí khi mắc bệnh",
             _from_idxs([3, 4])),
        ]

    if did == "BVRHM-BVRHMDN-dc70cb0fc9":
        return [
            ("Tác hại của mảng bám, đồ uống có đường và kẹo ngậm đối với men răng",
             _from_idxs([1, 2, 3])),
            ("Tác hại của trái cây họ cam quýt, bánh mì trắng, khoai tây chiên và rượu đối với men răng",
             _from_idxs([4, 5, 6])),
        ]

    if did == "BVRHM-BVRHMDN-5bdbe85d87":
        return [
            ("Những sai lầm thường gặp về thời điểm, lực chải và tần suất chải răng hằng ngày",
             _from_idxs([1, 2, 3, 4])),
            ("Những sai lầm về lấy cao răng, vệ sinh bàn chải, chăm sóc nướu và dùng baking soda tẩy trắng",
             _from_idxs([5, 6, 7, 8])),
        ]

    if did == "BVRHM-BVRHMDN-03be770382":
        return [
            ("Biểu hiện lâm sàng và phương pháp điều trị nha khoa đối với bệnh sâu răng",
             _from_idxs([0, 1, 2])),
            ("Các nhóm thuốc giảm đau, kháng sinh hỗ trợ điều trị sâu răng và lưu ý khi sử dụng",
             _from_idxs([3, 4])),
        ]

    if did == "BVRHM-BVRHMDN-e30162a0aa":
        return [
            ("Tác hại của thói quen mút tay, cắn móng tay, cắn bút và cắn môi đối với sự phát triển răng trẻ em",
             _from_idxs([1, 2, 3, 4])),
            ("Tác hại và hướng xử trí thói quen đẩy lưỡi ảnh hưởng đến sự phát triển răng và khớp cắn",
             _from_idxs([5])),
        ]

    if did == "BVRHM-BVRHMDN-305fe5616b":
        return [
            ("Các thành phần trong kem đánh răng cần lưu ý tránh gồm chất tạo màu nhân tạo, DEA và SLS",
             _from_idxs([1, 2, 3, 4])),
            ("Các thành phần trong kem đánh răng cần lưu ý tránh gồm triclosan, titanium dioxide và chất làm ngọt nhân tạo",
             _from_idxs([5, 6, 7])),
        ]

    if did == "BVRHM-BVRHMDN-d311795dc3":
        return [
            ("Các mốc thời gian trẻ mọc răng sữa và hướng dẫn chăm sóc răng miệng cơ bản",
             _from_idxs([1, 2])),
            ("Các biện pháp giảm đau nướu, vệ sinh miệng, khử trùng đồ chơi và chọn thức ăn khi trẻ mọc răng",
             _from_idxs([4, 5, 6, 7])),
        ]

    if did == "BVRHM-BVRHMDN-205d4d8c0d":
        return [
            ("Sự thật và nguy cơ mòn men răng khi dùng baking soda làm trắng răng",
             _from_idxs([1])),
            ("Giải đáp có nên dùng gạc rơ lưỡi chứa baking soda cho trẻ và khuyến cáo của chuyên gia",
             _from_idxs([2, 3])),
        ]

    if did == "BVRHM-BVRHMDN-c9e7063af6":
        return [
            ("Tổng quan mối liên hệ giữa sức khỏe răng miệng và sức khỏe toàn thân",
             _from_idxs([1, 2])),
            ("Ảnh hưởng của mối liên hệ giữa bệnh răng miệng và bệnh toàn thân trong thực hành điều trị",
             _from_idxs([3])),
            ("Bệnh nha chu ở trẻ em và phân loại các tình trạng toàn thân, bẩm sinh liên quan",
             _from_idxs([4, 5])),
        ]

    if did == "BVRHM-BVRHMDN-f64a899416":
        return [
            ("Khái niệm, dịch tễ, nguyên nhân và tác hại của chứng nghiến răng",
             _from_idxs([1, 2])),
            ("Biểu hiện lâm sàng, phương pháp chẩn đoán và hướng điều trị chứng nghiến răng",
             _from_idxs([3, 4, 5])),
        ]

    if did == "BVRHM-BVRHMDN-6265cb7b29":
        blks = sec_by_idx[0]["blocks"]
        cut = next(i for i, b in enumerate(blks) if "Dự phòng bệnh nha chu" in b)
        return [
            ("Khái niệm, dấu hiệu nhận biết, diễn tiến và phân loại bệnh nha chu",
             normalize_vi_text("\n\n".join(blks[:cut]))),
            ("Các biện pháp dự phòng bệnh nha chu và xử trí ngăn chặn biến chứng",
             normalize_vi_text("\n\n".join(blks[cut:]))),
        ]

    if did == "BVRHM-CANTHO-26fbad62a3":
        s01 = _from_idxs([0, 1])
        s2_blks = sec_by_idx[2]["blocks"]
        # s2_blks[1] contains bullets separated by \n\n after clean_text_block
        sub_items = [p.strip() for p in s2_blks[1].split("\n\n") if p.strip()]
        # First 3 bullets: Thực phẩm, Các vấn đề về nha khoa, Khô miệng
        # Remaining bullets: Bệnh tật, Miệng mũi họng
        dental_causes = "\n\n".join([s2_blks[0]] + sub_items[:3])
        systemic_causes = "\n\n".join(sub_items[3:] + s2_blks[2:])
        s34 = _from_idxs([3, 4])
        part_a = normalize_vi_text(s01 + "\n\nNguyên nhân gây hôi miệng từ thực phẩm và răng miệng\n\n" + dental_causes)
        part_b = normalize_vi_text("Nguyên nhân gây hôi miệng từ bệnh lý toàn thân, tai mũi họng, thuốc lá và thuốc\n\n" + systemic_causes + "\n\n" + s34)
        part_c = _from_idxs([5, 6])
        part_d = _from_idxs([7])
        return [
            ("Triệu chứng nhận biết và các nguyên nhân từ thực phẩm, bệnh nha khoa hoặc khô miệng gây chứng hôi miệng", part_a),
            ("Các nguyên nhân do bệnh lý toàn thân, bệnh tai mũi họng, thuốc lá và thuốc gây chứng hôi miệng", part_b),
            ("Hướng dẫn chuẩn bị trước khi đi khám và phương pháp điều trị chuyên khoa chứng hôi miệng", part_c),
            ("Các biện pháp chăm sóc đơn giản tại nhà giúp cải thiện và phòng ngừa chứng hôi miệng", part_d),
        ]

    # Single-Parent document
    if did not in SINGLE_TITLES:
        raise KeyError(f"Missing curated title for {did} ({doc_title})")
    body = render_sections(secs, doc_title)
    return [(SINGLE_TITLES[did], body)]


def hospital_group(did: str) -> str:
    parts = did.split("-")
    return f"BVRHM_{parts[1]}" if len(parts) >= 2 else "BVRHM"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")

    raw_docs = [json.loads(l) for l in RAW_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    parents: list[dict[str, Any]] = []
    dropped_log: list[dict[str, str]] = []

    kept_docs = 0
    for doc in raw_docs:
        did = doc["document_id"]
        if did in BVRHM_DROP_IDS:
            dropped_log.append({"document_id": did, "title": doc["title"], "group": "BVRHM_DROP_IDS", "reason": BVRHM_DROP_IDS[did]})
            continue
        if did in EXTRA_DROPS:
            dropped_log.append({"document_id": did, "title": doc["title"], "group": "EXTRA_DROPS", "reason": EXTRA_DROPS[did]})
            continue

        kept_docs += 1
        secs = extract_clean_sections(doc)
        units = split_document(doc, secs)
        meta = doc.get("source_metadata") or {}
        hosp_code = hospital_group(did)
        hosp_name = meta.get("hospital_name") or meta.get("site_name") or hosp_code
        cat_type = meta.get("category_type") or ""
        short_hash = did.split("-")[-1]

        for u_idx, (title, body) in enumerate(units, 1):
            suffix = f"_P{u_idx:02d}" if len(units) > 1 else ""
            pid = f"{hosp_code}_{short_hash}{suffix}"
            full_content = f"{title}\n\n{body}"
            e5_tokens = len(tok.encode(full_content, add_special_tokens=False))
            parents.append(
                {
                    "parent_id": pid,
                    "book": BOOK_CODE,
                    "book_title": BOOK_TITLE,
                    "chapter_id": hosp_code,
                    "pages": "web",
                    "title": title,
                    "e5_tokens": e5_tokens,
                    "content": full_content,
                    "source": "bvrhm",
                    "document_id": did,
                    "original_title": doc["title"],
                    "source_url": doc.get("source_url") or "",
                    "hospital_name": hosp_name,
                    "category_type": cat_type,
                }
            )

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for p in parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    DROPS_PATH.write_text(json.dumps(dropped_log, ensure_ascii=False, indent=2), encoding="utf-8")

    # Summary & automated hygiene verification
    toks = sorted(p["e5_tokens"] for p in parents)
    med = toks[len(toks) // 2]
    print(f"BVRHM BUILT: raw={len(raw_docs)} | dropped={len(dropped_log)} | kept_docs={kept_docs} -> {len(parents)} Parents")
    print(f"Token stats: min={toks[0]} | med={med} | p90={toks[int(len(toks)*0.9)]} | max={toks[-1]} | >1050={sum(t>1050 for t in toks)}")

    # Automated hygiene + title style checks
    bad_pipes = [p["parent_id"] for p in parents if "|" in p["content"]]
    bad_urls = [p["parent_id"] for p in parents if re.search(r"https?://|bvranghammat\.com", p["content"], re.I)]
    bad_addr = [p["parent_id"] for p in parents if re.search(r"263-265 Trần Hưng Đạo|Liên hệ ngay để được tư vấn", p["content"], re.I)]
    bad_figs = [p["parent_id"] for p in parents if re.search(r"(?im)\[Hình|^ảnh minh họa", p["content"])]
    bad_emoji = [p["parent_id"] for p in parents if re.search(r"[🍓🥦]", p["content"])]
    bad_title_dash = [(p["parent_id"], p["title"]) for p in parents if re.search(r"\s[—–-]\s", p["title"])]
    bad_title_slash = [(p["parent_id"], p["title"]) for p in parents if re.search(r"[A-Za-zÀ-ỹ]/[A-Za-zÀ-ỹ]", p["title"])]
    bad_title_paren = [(p["parent_id"], p["title"]) for p in parents if "(" in p["title"]]
    over_1050 = [(p["parent_id"], p["e5_tokens"], p["title"]) for p in parents if p["e5_tokens"] > 1050]

    print(f"HYGIENE: pipes={len(bad_pipes)} | urls={len(bad_urls)} | addr={len(bad_addr)} | figs={len(bad_figs)} | emoji={len(bad_emoji)}")
    print(f"TITLES : dash={len(bad_title_dash)} | slash={len(bad_title_slash)} | paren={len(bad_title_paren)} | >1050t={len(over_1050)}")
    if bad_pipes:
        print("  PIPES:", bad_pipes)
    if bad_urls:
        print("  URLS:", bad_urls)
    if bad_addr:
        print("  ADDR:", bad_addr)
    if over_1050:
        for pid, t, ti in over_1050:
            print(f"  >1050: {pid} ({t}t) | {ti}")


if __name__ == "__main__":
    main()
