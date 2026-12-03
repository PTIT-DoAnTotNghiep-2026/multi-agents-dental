"""Targeted, reproducible repairs checked against rendered RHM1 PDF pages.

Original PDF files are never changed. Each edit records its before/after text
and PDF page in document metadata; unknown variants fail instead of guessing.
"""
from __future__ import annotations

from src.data.public_schema import PublicDocument, make_document

REPAIR_VERSION = "rhm1-source-review-20261114-v2"

# (document, field, exact old text, replacement, PDF page)
PATCHES = [
    ("RHM1-CH02", "text",
     "Lồi cầu Cành lên xương hàm dưới / , Cành ngang xương hàm dưới Khuyết sig ma Mồm quạ -... À Lồi cầu Cành lên xương hàm dưới Lỗ ống răng dưới Góc hàm ",
     "\n\n", 20),
    ("RHM1-CH02", "text",
     "Môm qua Áj, ` Lồi cầu... # Cành lên : Ì xương hàm dưới Cành ngang xương hàm dưới ", "", 20),
    ("RHM1-CH02", "text",
     " Cơ thái dương\n\nMẶT NGOÀI\n\nCơ bám da cổ Cơ chân hướm ngoài\n\nMẶT TRONG\n\nCơ thái dương Cơ hàm móng Cơ cằm móng . Cơ cằm lưỡi Cơ nhị thân “ Cơ chân bướm trong ",
     "\n\n", 21),
    ("RHM1-CH02", "text", "Môm qua (cơ thái dương)", "Mỏm quạ (cơ thái dương)", 21),
    ("RHM1-CH02", "text", "Hõm (eơ chân bướm ngoài)", "Hõm (cơ chân bướm ngoài)", 21),
    ("RHM1-CH02", "text", "(eơ cằm lưỡi và cơ cằm móng)", "(cơ cằm lưỡi và cơ cằm móng)", 21),
    ("RHM1-CH02", "text", "(eơ chân bướm trong)", "(cơ chân bướm trong)", 21),
    ("RHM1-CH02", "text", "Ngoài ra, còn có các đây chằng:", "Ngoài ra, còn có các dây chằng:", 21),
    ("RHM1-CH02", "title", "1.8. Cơ thái dương", "1.3. Cơ thái dương", 24),
    ("RHM1-CH02", "text",
     "Thần kinh chỉ phối cơ thái dương là ba nhánh của thần kinh thái dương, từ: nhánh nhàm dưới của thần kinh V Về mặt chức năng, cơ thái dương có tác: du như hai cơ, phân trước như . _ một cơ nâng, phần sau tác động như một cơ Túi! 'saư khi một bên co. Thông thường, phần trước của cơ co sớm. hơn một cHút so với dác phần còn lại. Nếu cả hai cơ.\n\ntác động toàn bộ và từ các, sợi cớ phíá trước 'đến các sợi cơ phía sau, hướng tủa lực kéo tổng hợp sẽ nắng hàm dưới' một, cách. đều. đặn. Do hướng co cơ, các răng hàm dưới có xu hướng được đưa, đến lông múi tổi đa. Cơ thái dương là,eơ nhạy cảm nhất với các cản trở cắn khớp... \"_— xl £ sô AHÌ Nhóm giữa Nhóm trước",
     "Thần kinh chi phối cơ thái dương là ba nhánh của thần kinh thái dương, từ nhánh hàm dưới của thần kinh V (Hình 2-9).\n\nVề mặt chức năng, cơ thái dương có tác dụng như hai cơ, phần trước như một cơ nâng, phần sau tác động như một cơ lùi sau khi một bên co. Thông thường, phần trước của cơ co sớm hơn một chút so với các phần còn lại. Nếu cả hai cơ tác động toàn bộ và từ các sợi cơ phía trước đến các sợi cơ phía sau, hướng của lực kéo tổng hợp sẽ nâng hàm dưới một cách đều đặn. Do hướng co cơ, các răng hàm dưới có xu hướng được đưa đến lồng múi tối đa. Cơ thái dương là cơ nhạy cảm nhất với các cản trở cắn khớp.", 24),
    ("RHM1-CH02", "title", "2.2. Cơ nhị thân \"1\"... ¬¬", "2.2. Cơ nhị thân", 26),
    ("RHM1-CH02", "text",
     "\n\nTất Thân trước cơ nhị thân ám tủ IộNgnô- ;Gận trung gian - \" già để -¬mar nrÐHÄ nâno Hình 2-11. Cơ nhị thân 3ú gio máÏ sài ¡ \" %", "", 26),
    ("RHM1-CH02", "text", "Các cơ nhị thân là thành phân", "Các cơ nhị thân là thành phần", 26),
    ("RHM1-CH02", "text", "hoặc đo chui qua gân cơ trên móng", "hoặc do chui qua gân cơ trên móng", 26),
    ("RHM1-CH06", "text", "1.2.3. Phân loại mút chịu", "1.2.3. Phân loại múi chịu", 111),
    ("RHM1-CH06", "text", "Nhóm 3: hàm dưới, bờ cắn răng cửa và răng nanh,", "Nhóm 2: hàm dưới, bờ cắn răng cửa và răng nanh,", 111),
    ("RHM1-CH06", "text",
     "ăn khớp với vùng gờ bên và trũng giữa hoặc trũng tam giác của bản nhai. Múi chịu cũng gồm các răng cửa và răng nanh hàm dưới tựa vào mặt trong các răng trên.",
     "Ở lồng múi tối đa, các múi chịu ăn khớp với vùng gờ bên và trũng giữa hoặc trũng tam giác của bản nhai. Múi chịu cũng gồm các răng cửa và răng nanh hàm dưới tựa vào mặt trong các răng trên.", 111),
    ("RHM1-CH12", "text", "Không buộc hàm dưới ở vào vị trí mà\n\n- các cơ bị co thắt.",
     "Không buộc hàm dưới ở vào vị trí mà các cơ bị co thắt.", 263),
    ("RHM1-CH12", "text", "Những nguyên tắc cần tôn trọng đối với hướng dẫn răng nanh: 1/ 2i Hướng dẫn",
     "Những nguyên tắc cần tôn trọng đối với hướng dẫn răng nanh:\n\n1/ Hướng dẫn", 263),
    ("RHM1-CH12", "text", "9.3.3. Đường uiên (hay giới hạn) của múng nhai",
     "2.3.3. Đường viền (hay giới hạn) của máng nhai", 264),
    ("RHM1-CH12", "text", "Giới hạn của máng phải theo đúng đường viên các đỉnh múi",
     "Giới hạn của máng phải theo đúng đường viền các đỉnh múi", 264),
    ("RHM1-CH12", "text", "Giới hạn phía trong cần theo đúng đường viển giải phẫu",
     "Giới hạn phía trong cần theo đúng đường viền giải phẫu", 264),
    ("RHM1-CH12", "text", "Độ dày của máng cần mỏng nhiều ở vùng sau các răng cửa và vùng răng cối l\n",
     "Độ dày của máng cần mỏng nhiều ở vùng sau các răng cửa và vùng răng cối lớn.\n", 264),
]

PATCHES.extend([
    ("RHM1-CH04", "text",
     "\n\n() Xem Hoàng Tử Hùng, “Giải phẫu răng\", nxb Y học, 2003. (!) Hoàng tử Hùng, Nguyễn Phúc Diên Thảo, (1995), tài liệu đã dẫn. 7B Tạ 5 §. le ướt L\n\n\\ D \\ Ñ\n\n* 1 % 1 ` \\ ' \\\n\n\\ 1 k) B \\ Ì Ị\n\n% t }\n\n% ' H * Ì H\n\n\\ H H { N H „` Ầ » với D là điểm đối đầu giữa các răng cửa.",
     "\n\nHình 4-10. Đoạn LT thường là đoạn gấp khúc lõm lên trên, với D là điểm đối đầu giữa các răng cửa.", [81, 82]),
    ("RHM1-CH11", "text",
     "CUNG MẶT HANAU CUNG MẶT QUICK-MASTER\n\n1. Cung chữ U: 1. Cung chữ Ủ, có khớp ở giữa, gồm: 1a. Thanh dọc la. Thanh dọc 1b. Thanh ngang 1b. Thanh ngang\n\n2. Trục bản lề của cung mặt 2. Ốc cố định thanh\n\n3. Thước đo 3. Trục ống tai của cung mặt\n\n4. Öc khóa trục bản lề 4. Mũ tai\n\n5. Vòng cố định nĩa cắn 5. Bộ phận cố định nĩa cắn:\n\n6. Ốc hãm nĩa cắn 5a. Cành đứng\n\n7. Ốc nâng đỡ cung 5b. Cành ngang\n\n8. Cây chỉ điểm dưới ổ mắt 5e. Ốc cố định cành đứng\n\n9. Vòng cố định cây chỉ điểm dưới ốổ mắt 5d. Ốc cố định cành ngang\n\n10. Cung nĩa cắn 5e. Vòng cố định nĩa cắn 2532\n\n11. Cần nĩa cắn Bf. Ốc hãm nữa cắn\n\n6. Cây chống mũi\n\n7. Cung nĩa cắn\n\n8. Cán nĩa cắn 1b",
     "CUNG MẶT HANAU\n\n1. Cung chữ U: 1a. Thanh dọc; 1b. Thanh ngang.\n\n2. Trục bản lề của cung mặt.\n\n3. Thước đo.\n\n4. Ốc khóa trục bản lề.\n\n5. Vòng cố định nĩa cắn.\n\n6. Ốc hãm nĩa cắn.\n\n7. Ốc nâng đỡ cung.\n\n8. Cây chỉ điểm dưới ổ mắt.\n\n9. Vòng cố định cây chỉ điểm dưới ổ mắt.\n\n10. Cung nĩa cắn.\n\n11. Cán nĩa cắn.\n\nCUNG MẶT QUICK-MASTER\n\n1. Cung chữ U, có khớp ở giữa, gồm: 1a. Thanh dọc; 1b. Thanh ngang.\n\n2. Ốc cố định thanh.\n\n3. Trục ống tai của cung mặt.\n\n4. Mũ tai.\n\n5. Bộ phận cố định nĩa cắn: 5a. Cành đứng; 5b. Cành ngang; 5c. Ốc cố định cành đứng; 5d. Ốc cố định cành ngang; 5e. Vòng cố định nĩa cắn; 5f. Ốc hãm nĩa cắn.\n\n6. Cây chống mũi.\n\n7. Cung nĩa cắn.\n\n8. Cán nĩa cắn.", [237, 238]),
])


def repair_document(document: PublicDocument) -> PublicDocument:
    """Apply scoped edits, preserving raw hashes and rebuilding the revision."""
    if document.source_metadata.get("source_review_version") == REPAIR_VERSION:
        return document
    patches = [p for p in PATCHES if p[0] == document.document_id]
    if not patches:
        return document
    data = document.model_dump()
    changes = list(data["source_metadata"].get("source_review_edits", []))
    for _, field, before, after, page in patches:
        if any(c["field"] == field and c["before"] == before and c["after"] == after for c in changes):
            continue
        targets = data["sections"] if field == "title" else [b for s in data["sections"] for b in s["blocks"] if b["kind"] == "paragraph"]
        matches = [(obj, obj[field].count(before)) for obj in targets if before in obj[field]]
        if sum(n for _, n in matches) != 1:
            raise ValueError(f"{document.document_id}: repair anchor not unique: {before[:75]!r}")
        obj = matches[0][0]
        obj[field] = obj[field].replace(before, after, 1)
        if field == "title":
            # These are root sections; synchronize the heading context too.
            if obj["parent_section_id"] is not None:
                raise ValueError("Reviewed heading unexpectedly has children/parent")
            obj["heading_path"] = [obj["title"]]
        changes.append({"target": obj.get("block_id", obj.get("section_id")), "field": field,
                        "before": before, "after": after, "pdf_page": page,
                        "method": "visual_comparison_with_rendered_original_pdf"})
    data["source_metadata"]["source_review_version"] = REPAIR_VERSION
    data["source_metadata"]["source_review_edits"] = changes
    data.pop("revision_id")
    return make_document(**data)
