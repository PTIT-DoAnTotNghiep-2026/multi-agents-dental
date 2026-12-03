"""Kiểm thử bộ gộp đoạn và lọc mục hành chính thừa (Option B) cho 3 tài liệu Bộ Y tế."""
import hashlib

from src.agents.contracts import evidence_bundle
from src.agents.evidence_review import body_start, paragraph_contexts
from src.data.byt_compactor import _repair_table, compact_byt_document, is_excluded_byt_section, repair_vietnamese_pdf_text
from src.data.public_chunks import make_chunks, validate_chunk_sources
from src.data.public_schema import DocumentBuilder, Locator, Processing, RawSource, TableCell, TableData, make_document, table_text
from src.rag.base import DentalDocument


class WordTokenizer:
    def encode(self, text, add_special_tokens=True, verbose=False):
        return list(range(len(text.split()) + (2 if add_special_tokens else 0)))


def _sample_byt_doc():
    raw = RawSource(path="data/raw/public_v1/byt/sample.pdf", sha256=hashlib.sha256(b"sample").hexdigest(), media_type="application/pdf")
    builder = DocumentBuilder("BYT-3634-2025")
    loc = Locator(url="file://byt.pdf", pdf_page=10)
    proc = builder.section("1. PHẪU THUẬT NHỔ RĂNG NGẦM", loc)

    s1 = builder.section("1. ĐẠI CƯƠNG", loc, parent=proc)
    builder.block(s1, "paragraph", "Răng ngầm là răng không mọc được lên cung hàm đúng thời điểm sinh lý và có thể gây tiêu xương kế cận hoặc hình thành nang thân răng.", loc)

    s2 = builder.section("2. CHỈ ĐỊNH", loc, parent=proc)
    builder.block(s2, "paragraph", "Răng ngầm gây đau tái diễn hoặc ảnh hưởng tới răng bên cạnh.", loc)

    s3 = builder.section("3. CHỐNG CHỈ ĐỊNH", loc, parent=proc)
    s31 = builder.section("3.1. Toàn thân: Người bệnh có tình trạng toàn thân không cho phép thực hiện phẫu", loc, parent=s3)
    builder.block(s31, "paragraph", "thuật.", loc)

    s5 = builder.section("5. CHUẨN BỊ", loc, parent=proc)
    for sub, text in (
        ("5.1. Người thực hiện", "- Bác sĩ chuyên khoa Răng Hàm Mặt."),
        ("5.2. Thuốc", "- Thuốc tê và kháng sinh dự phòng."),
        ("5.3. Thiết bị y tế", "- Bộ dụng cụ phẫu thuật răng ngầm."),
        ("5.4. Người bệnh", "- Giải thích cho người bệnh trước mổ."),
        ("5.8. Kiểm tra hồ sơ và người bệnh", "- Đúng người bệnh, đúng vị trí."),
    ):
        child = builder.section(sub, loc, parent=s5)
        builder.block(child, "list", text, loc, list_items=[text])

    s6 = builder.section("6. TIẾN HÀNH QTKT", loc, parent=proc)
    for item in (
        "- Sát khuẩn vùng phẫu thuật.",
        "- Gây tê tại chỗ hoặc gây tê vùng.",
        "- Tạo vạt niêm mạc màng xương, mở xương bộc lộ thân răng ngầm và chia cắt chân răng khi cần thiết.",
        "- Làm sạch ổ nhổ răng, bơm rửa bằng nước muối sinh lý và khâu đóng vạt cầm máu.",
        "- Hoàn thiện ghi chép bệnh án, lưu hồ sơ.",
    ):
        builder.block(s6, "list", item, loc, list_items=[item])

    s_ref = builder.section("TÀI LIỆU THAM KHẢO", loc, parent=proc)
    builder.block(s_ref, "paragraph", "1. Bộ Y tế (2025).", loc)
    table = TableData(cells=[TableCell(row=0, column=0, text="Loại", is_header=True), TableCell(row=0, column=1, text="Hướng xử trí", is_header=True),
                             TableCell(row=1, column=0, text="Sát bản ngoài", is_header=False), TableCell(row=1, column=1, text="Mở xương mặt ngoài", is_header=False)])
    s7 = builder.section("7. THEO DÕI VÀ XỬ TRÍ TAI BIẾN", loc, parent=proc)
    builder.block(s7, "table", table_text(table), loc, table=table)

    return make_document(
        document_id="BYT-3634-2025",
        title="Hướng dẫn quy trình kỹ thuật về Răng Hàm Mặt – Tập 1",
        source="byt",
        language="vi",
        source_url="file://byt.pdf",
        raw=raw,
        processing=Processing(parser="byt_pdf", method="native_pdf_layout"),
        sections=builder.finish_sections(),
    )


def test_is_excluded_byt_section_option_b():
    assert is_excluded_byt_section(["1. QT", "5. CHUẨN BỊ", "5.1. Người thực hiện"]) is True
    assert is_excluded_byt_section(["1. QT", "5. CHUẨN BỊ", "5.2. Thuốc"]) is True
    assert is_excluded_byt_section(["1. QT", "5. CHUẨN BỊ", "5.3. Thiết bị y tế"]) is True
    assert is_excluded_byt_section(["1. QT", "5. CHUẨN BỊ", "5.8. Kiểm tra hồ sơ và người bệnh"]) is True
    assert is_excluded_byt_section(["1. QT", "TÀI LIỆU THAM KHẢO"]) is True
    assert is_excluded_byt_section(["1. QT", "2. CHỈ ĐỊNH"]) is False
    assert is_excluded_byt_section(["1. QT", "6. TIẾN HÀNH QTKT"]) is False


def test_compact_byt_document_filters_admin_merges_chunks_and_preserves_review_contract():
    doc = _sample_byt_doc()
    tok = WordTokenizer()
    compacted, stats = compact_byt_document(doc, tok, target_tokens=220, max_tokens=280)
    assert stats["dropped_sections"] == 6
    chunks = make_chunks(compacted, tok, max_tokens=280, overlap_words=20, prefer_sentence_boundary=True)
    assert validate_chunk_sources(compacted, chunks) is True

    joined_text = "\n".join(c.content for c in chunks)
    assert "Bác sĩ chuyên khoa Răng Hàm Mặt" not in joined_text
    assert "Thuốc tê và kháng sinh dự phòng" not in joined_text
    assert "Bộ dụng cụ phẫu thuật răng ngầm" not in joined_text
    assert "Hoàn thiện ghi chép bệnh án" not in joined_text
    assert "Bộ Y tế (2025)" not in joined_text
    assert "thực hiện phẫu thuật." in joined_text
    assert "Gây tê tại chỗ hoặc gây tê vùng." in joined_text
    assert "Sát bản ngoài | Mở xương mặt ngoài" in joined_text

    # Xác nhận hợp đồng evidence_review (body_start + paragraph_contexts) hoạt động sạch với chunk gộp
    first_chunk = chunks[0]
    ev_doc = DentalDocument(
        id=first_chunk.chunk_id,
        title=compacted.title,
        content=first_chunk.content,
        category="byt",
        metadata={**first_chunk.model_dump(exclude={"content"}), "warehouse": "public", "source_type": "public"},
    )
    ev = evidence_bundle([ev_doc], "P", "public")[0]
    assert body_start(ev) > 0
    assert paragraph_contexts([ev])


def test_repair_vietnamese_pdf_text_fixes_broken_words_and_preserves_valid_tokens():
    broken = "mộ t khối u ở vùng cổ , hay gặp ở trẻ em vớ i chẩ n đóan Chưa rõ . CHẨ N ĐOÁ N BỆNH. 1. Ch ẩn đoán xác định: thay đ ổi, chảy má u, Triệ u chứng Garel."
    fixed = repair_vietnamese_pdf_text(broken)
    assert "một khối u" in fixed
    assert "cổ, hay" in fixed
    assert "với" in fixed
    assert "chẩn đoán" in fixed
    assert "Chưa rõ." in fixed
    assert "CHẨN ĐOÁN BỆNH." in fixed
    assert "1. Chẩn đoán xác định: thay đổi, chảy máu, Triệu chứng Garel." in fixed

    preserved = "Bất kỳ T | N2,N3; LOẠI I; khối u; nhân viên y tế; vùng má u sưng."
    assert repair_vietnamese_pdf_text(preserved) == preserved


def _fake_one_col_table(rows: list[str], *, extra_empty_col: bool = False) -> TableData:
    cells = [TableCell(row=r, column=0, text=text) for r, text in enumerate(rows)]
    if extra_empty_col:
        cells.extend(TableCell(row=r, column=1, text="") for r in range(len(rows)))
    return TableData(cells=cells)


def test_unwraps_fake_one_column_tables_recovers_headings_and_fixes_mid_sentence_breaks():
    raw = RawSource(path="data/raw/public_v1/byt/3108.pdf", sha256=hashlib.sha256(b"3108").hexdigest(), media_type="application/pdf")
    builder = DocumentBuilder("BYT-3108-2015")
    loc = Locator(url="file://3108.pdf", pdf_page=79)
    disease = builder.section("40. U BẠCH MẠCH", loc)

    # Bảng 1 cột giả cho phần I-II bị ngắt giữa câu "...của mạch" / "bạch huyết..."
    tbl1 = _fake_one_col_table(
        [
            "I. ĐỊNH NGHĨA",
            "U bạch mạch là mộ t bất thường bẩm sinh lành tính của mạch",
            "bạch huyết vùng hàm mặt vớ i nhiều nang nhỏ.",
        ],
    )
    builder.block(disease, "table", table_text(tbl1), loc, table=tbl1)

    s_diag = builder.section("III. CHẨN ĐOÁN", loc, parent=disease)
    s_clin = builder.section("1. Chẩn đoán xác định", loc, parent=s_diag)
    builder.block(
        s_clin,
        "paragraph",
        (
            "U bạch mạch vùng hàm mặt thường xuất hiện sớm ở trẻ nhỏ với khối phồng mềm vùng cổ mặt, "
            "lưỡi hoặc sàn miệng, không đau, ranh giới không rõ, kích thước tăng dần khi nhiễm trùng đường hô hấp trên. "
            "Khám lâm sàng thấy tổn thương chứa dịch trong hoặc vàng nhạt, bề mặt niêm mạc có các mụn nước nhỏ giống trứng ếch, "
            "dấu hiệu đè xẹp ít rõ hơn so với u máu và không có tiếng thổi khi nghe. "
            "Siêu âm doppler màu giúp phân biệt các khoang nang vô mạch có vách ngăn rõ và đánh giá mức độ lan rộng sang khoang cạnh hầu. "
            "Chụp cộng hưởng từ có tiêm thuốc đối quang từ là phương tiện có giá trị cao giúp xác định chính xác ranh giới giải phẫu, "
            "liên quan mạch máu lớn vùng cổ, thần kinh mặt và đường thở trước khi lập kế hoạch can thiệp ngoại khoa hay tiêm xơ."
        ),
        loc,
    )
    s_diff = builder.section("2. Chẩn đoán phân biệt", loc, parent=s_diag)
    builder.block(s_diff, "list", "- U máu thể hang có mạch đập và xẹp khi ấn.", loc, list_items=["- U máu thể hang có mạch đập và xẹp khi ấn."])

    # Bảng 1 cột giả (kể cả khi col 1 tồn tại nhưng rỗng) chứa tiêu mục IV. ĐIỀU TRỊ
    tbl2 = _fake_one_col_table(
        [
            "IV. ĐIỀU TRỊ",
            "1. Nguyên tắc điều trị",
            "- Phẫu thuật cắt bỏ tổ chức u khi có chỉ định rõ ràng.",
        ],
        extra_empty_col=True,
    )
    builder.block(s_diff, "table", table_text(tbl2), loc, table=tbl2)
    builder.block(
        s_diff,
        "list",
        "- Tiêm xơ bằng bleomycin nội tổn thương lặp lại nhiều đợt.",
        loc,
        list_items=["- Tiêm xơ bằng bleomycin nội tổn thương lặp lại nhiều đợt."],
    )

    doc = make_document(
        document_id="BYT-3108-2015",
        title="Hướng dẫn BYT",
        source="byt",
        language="vi",
        source_url="file://3108.pdf",
        raw=raw,
        processing=Processing(parser="byt_pdf", method="native_pdf_layout"),
        sections=builder.finish_sections(),
    )
    tok = WordTokenizer()
    compacted, stats = compact_byt_document(doc, tok, target_tokens=220, max_tokens=280)
    assert stats["unwrapped_fake_tables"] == 2
    assert stats["kept_real_tables"] == 0

    chunks = make_chunks(compacted, tok, max_tokens=280, overlap_words=0, prefer_sentence_boundary=True)
    assert validate_chunk_sources(compacted, chunks) is True

    # Không có chunk văn xuôi siêu nhỏ kiểu "I. ĐỊNH NGHĨA" đứng riêng lẻ
    for c in chunks:
        body = c.content.split("\n\n", 1)[1] if "\n\n" in c.content else c.content
        assert len(body) >= 40

    joined = "\n".join(c.content for c in chunks)
    assert "|" not in joined
    assert "của mạch bạch huyết" in joined
    assert "là một bất thường" in joined
    assert "với nhiều nang" in joined

    # Các bước điều trị sau IV. ĐIỀU TRỊ phải mang nhãn IV. ĐIỀU TRỊ, tách bạch bằng tiêu mục riêng thay vì bị kẹp dưới 2. Chẩn đoán phân biệt
    bleo_chunks = [c for c in chunks if "bleomycin" in c.content]
    assert len(bleo_chunks) == 1
    assert any("IV. ĐIỀU TRỊ" in h for h in bleo_chunks[0].heading_path)
    last_section = bleo_chunks[0].content.split("\n\n")[-1]
    assert last_section.startswith("IV. ĐIỀU TRỊ > 1. Nguyên tắc điều trị:")
    assert "2. Chẩn đoán phân biệt" not in last_section
    assert "bleomycin" in last_section


def test_preserves_real_table_reading_order_in_place():
    raw = RawSource(path="data/raw/public_v1/byt/3108.pdf", sha256=hashlib.sha256(b"3108").hexdigest(), media_type="application/pdf")
    builder = DocumentBuilder("BYT-3108-2015")
    loc = Locator(url="file://3108.pdf", pdf_page=95)
    sec = builder.section("49. UNG THƯ LƯỠI", loc)

    s1 = builder.section("1. Chẩn đoán xác định", loc, parent=sec)
    builder.block(s1, "paragraph", "Mục đầu tiên trước bảng mô tả triệu chứng lâm sàng của u lưỡi.", loc)

    real_tbl = TableData(
        cells=[
            TableCell(row=0, column=0, text="Giai đoạn", is_header=True),
            TableCell(row=0, column=1, text="T", is_header=True),
            TableCell(row=0, column=2, text="N", is_header=True),
            TableCell(row=1, column=0, text="I", is_header=False),
            TableCell(row=1, column=1, text="T1", is_header=False),
            TableCell(row=1, column=2, text="N0", is_header=False),
        ],
    )
    builder.block(s1, "table", table_text(real_tbl), loc, table=real_tbl)

    s2 = builder.section("2. Điều trị phẫu thuật", loc, parent=sec)
    builder.block(s2, "paragraph", "Mục điều trị sau bảng trình bày kỹ thuật cắt u rộng kèm vét hạch cổ.", loc)

    doc = make_document(
        document_id="BYT-3108-2015",
        title="Hướng dẫn BYT",
        source="byt",
        language="vi",
        source_url="file://3108.pdf",
        raw=raw,
        processing=Processing(parser="byt_pdf", method="native_pdf_layout"),
        sections=builder.finish_sections(),
    )
    tok = WordTokenizer()
    compacted, stats = compact_byt_document(doc, tok, target_tokens=220, max_tokens=280)
    assert stats["kept_real_tables"] == 1
    chunks = make_chunks(compacted, tok, max_tokens=280, overlap_words=0, prefer_sentence_boundary=True)
    assert validate_chunk_sources(compacted, chunks) is True

    contents = [c.content for c in chunks]
    idx_before = next(i for i, txt in enumerate(contents) if "Mục đầu tiên trước bảng" in txt)
    idx_table = next(i for i, txt in enumerate(contents) if "Giai đoạn | T | N" in txt)
    idx_after = next(i for i, txt in enumerate(contents) if "Mục điều trị sau bảng" in txt)
    assert idx_before < idx_table < idx_after


def test_repair_table_forward_fills_merged_stage_cells_and_keeps_compact_table_whole():
    raw = RawSource(path="data/raw/public_v1/byt/3108.pdf", sha256=hashlib.sha256(b"3108").hexdigest(), media_type="application/pdf")
    builder = DocumentBuilder("BYT-3108-2015")
    loc = Locator(url="file://3108.pdf", pdf_page=172)
    sec = builder.section("49. UNG THƯ LƯỠI", loc)
    diag = builder.section("III. CHẨN ĐOÁN", loc, parent=sec)
    stage_sec = builder.section("2. Chẩn đoán giai đoạn: Sử dụng hệ thống TNM.", loc, parent=diag)
    builder.block(stage_sec, "list", "- Giai đoạn :", loc, list_items=["- Giai đoạn :"])

    rows_data = [
        ("Giai đoạn", "T", "N", "M", True),
        ("I", "T1", "N0", "M0", False),
        ("II", "T2", "N0", "M0", False),
        ("III", "T1", "N1", "M0", False),
        ("", "T2", "N1", "M0", False),
        ("", "T3", "N0,N1", "M0", False),
        ("IV", "T4", "N0,N1", "M0", False),
        ("", "Bất kỳ T", "N2,N3", "M0", False),
        ("", "Bất kỳ T", "Bất kỳ N", "M1", False),
    ]
    cells = []
    for r, (c0, c1, c2, c3, hdr) in enumerate(rows_data):
        for col, txt in enumerate((c0, c1, c2, c3)):
            cells.append(TableCell(row=r, column=col, text=txt, is_header=hdr))
    tbl = TableData(cells=cells)

    repaired = _repair_table(tbl)
    repaired_txt = table_text(repaired)
    assert "III | T2 | N1 | M0" in repaired_txt
    assert "III | T3 | N0,N1 | M0" in repaired_txt
    assert "IV | Bất kỳ T | N2,N3 | M0" in repaired_txt
    assert "IV | Bất kỳ T | Bất kỳ N | M1" in repaired_txt
    assert "\n| " not in repaired_txt

    builder.block(stage_sec, "table", table_text(tbl), loc, table=tbl)
    doc = make_document(
        document_id="BYT-3108-2015",
        title="Hướng dẫn BYT",
        source="byt",
        language="vi",
        source_url="file://3108.pdf",
        raw=raw,
        processing=Processing(parser="byt_pdf", method="native_pdf_layout"),
        sections=builder.finish_sections(),
    )
    tok = WordTokenizer()
    compacted, _ = compact_byt_document(doc, tok, target_tokens=300, max_tokens=360)
    chunks = make_chunks(compacted, tok, max_tokens=360, overlap_words=0, prefer_sentence_boundary=True)
    assert validate_chunk_sources(compacted, chunks) is True

    # Giữ toàn bộ bảng giai đoạn trong 1 chunk mạch lạc, không còn stub '- Giai đoạn :' đứng riêng hay hàng khuyết nhãn
    assert len(chunks) == 1
    content = chunks[0].content
    assert "III | T2 | N1 | M0" in content
    assert "IV | Bất kỳ T | Bất kỳ N | M1" in content
    assert "\n| " not in content


def test_recovers_swallowed_roman_headings_and_misparented_sections():
    raw = RawSource(path="data/raw/public_v1/byt/3108.pdf", sha256=hashlib.sha256(b"3108").hexdigest(), media_type="application/pdf")
    builder = DocumentBuilder("BYT-3108-2015")
    loc = Locator(url="file://3108.pdf", pdf_page=174)

    # Pattern 50. UNG THƯ SÀN MIỆNG: 'III.CHẨN ĐOÁN' bị nuốt cuối dòng của II. NGUYÊN NHÂN
    d50 = builder.section("50. UNG THƯ SÀN MIỆNG", loc)
    cause = builder.section("II. NGUYÊN NHÂN", loc, parent=d50)
    ext = builder.section("2. Nguyên nhân bên ngoài.", loc, parent=cause)
    builder.block(ext, "list", "- Thuốc lá và ăn trầu thuốc là yếu tố nguy cơ thường gặp.", loc, list_items=["- Thuốc lá và ăn trầu thuốc là yếu tố nguy cơ thường gặp."])
    builder.block(ext, "list", "- Tác nhân sinh học: Virus gây ung thư. III.CHẨN ĐOÁN", loc, list_items=["- Tác nhân sinh học: Virus gây ung thư. III.CHẨN ĐOÁN"])

    # Trong dữ liệu thô bị kẹt dưới II. NGUYÊN NHÂN + thêm '3 .Chẩn đoán phân biệt'
    diag_confirm = builder.section("1. Chẩn đoán xác định", loc, parent=cause)
    builder.block(diag_confirm, "paragraph", "Dựa vào triệu chứng lâm sàng, X quang và giải phẫu bệnh lý.", loc)
    clin = builder.section("1.1. Lâm sàng", loc, parent=diag_confirm)
    builder.block(
        clin,
        "list",
        "- Tổn thương loét vùng sàn miệng kéo dài trên 2 tuần không lành, bờ lồi cứng và dễ chảy máu khi thăm khám.",
        loc,
        list_items=["- Tổn thương loét vùng sàn miệng kéo dài trên 2 tuần không lành, bờ lồi cứng và dễ chảy máu khi thăm khám."],
    )
    stage = builder.section("2. Chẩn đoán giai đoạn: Sử dụng hệ thống TNM.", loc, parent=cause)
    builder.block(stage, "paragraph", "3 .Chẩn đoán phân biệt", loc)
    builder.block(stage, "list", "- Áp tơ sàn miệng tự khỏi sau 1 tuần.", loc, list_items=["- Áp tơ sàn miệng tự khỏi sau 1 tuần."])

    # Pattern 51.: 1. Nguyên nhân bên trong bị lồng sai dưới I. ĐỊNH NGHĨA
    d51 = builder.section("51. UNG THƯ TUYẾN NƯỚC BỌT MANG TAI", loc)
    defn = builder.section("I. ĐỊNH NGHĨA", loc, parent=d51)
    builder.block(defn, "paragraph", "Ung thư biểu mô của tuyến nước bọt mang tai.", loc)
    c_in = builder.section("1. Nguyên nhân bên trong", loc, parent=defn)
    builder.block(c_in, "list", "- Yếu tố di truyền và nội tiết.", loc, list_items=["- Yếu tố di truyền và nội tiết."])

    doc = make_document(
        document_id="BYT-3108-2015",
        title="Hướng dẫn BYT",
        source="byt",
        language="vi",
        source_url="file://3108.pdf",
        raw=raw,
        processing=Processing(parser="byt_pdf", method="native_pdf_layout"),
        sections=builder.finish_sections(),
    )
    tok = WordTokenizer()
    compacted, _ = compact_byt_document(doc, tok, target_tokens=160, max_tokens=220)
    chunks = make_chunks(compacted, tok, max_tokens=220, overlap_words=0, prefer_sentence_boundary=True)
    assert validate_chunk_sources(compacted, chunks) is True

    all_txt = "\n".join(c.content for c in chunks)
    assert "II. NGUYÊN NHÂN > 1. Chẩn đoán" not in all_txt
    assert "II. NGUYÊN NHÂN > 1.1" not in all_txt
    assert "II. NGUYÊN NHÂN > 2. Chẩn đoán" not in all_txt

    clin_chunks = [c for c in chunks if "Tổn thương loét vùng sàn miệng" in c.content]
    assert len(clin_chunks) == 1
    assert any("III. CHẨN ĐOÁN" in h for h in clin_chunks[0].heading_path)
    clin_para = next(p for p in clin_chunks[0].content.split("\n\n") if "Tổn thương loét vùng sàn miệng" in p)
    assert clin_para.startswith("III. CHẨN ĐOÁN > 1.1. Lâm sàng:")
    assert "II. NGUYÊN NHÂN" not in clin_para

    diff_chunks = [c for c in chunks if "Áp tơ sàn miệng" in c.content]
    assert len(diff_chunks) == 1
    assert any("III. CHẨN ĐOÁN" in h for h in diff_chunks[0].heading_path)
    diff_para = next(p for p in diff_chunks[0].content.split("\n\n") if "Áp tơ sàn miệng" in p)
    assert diff_para.startswith("III. CHẨN ĐOÁN > 3. Chẩn đoán phân biệt:")
    assert "II. NGUYÊN NHÂN" not in diff_para

    c51_chunks = [c for c in chunks if "Yếu tố di truyền" in c.content]
    assert len(c51_chunks) == 1
    assert "II. NGUYÊN NHÂN > 1. Nguyên nhân bên trong" in c51_chunks[0].content


