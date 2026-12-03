from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.data.public_chunks import make_chunks, validate_chunk_sources
from src.data.sources.bvrhm import parse_bvrhm
from src.data.sources.bvrhm_http import DEFAULT_DELAY, HostRateLimiter, RobotsCache, decode_html


class _FakeTokenizer:
    def encode(self, text, add_special_tokens=True, verbose=False):
        return text.split()


def _write_html(tmp_path: Path, name: str, html: str) -> tuple[Path, Path]:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    html_file = tmp_path / name
    html_file.write_text(html, encoding="utf-8")
    return html_file, raw_dir


def test_parse_tw_hcm_faq_and_fb_divs(tmp_path: Path):
    html = """<!doctype html><html><head>
    <meta property="article:published_time" content="2026-09-08T08:00:00+07:00">
    </head><body>
    <h1>“HỎI NHANH – ĐÁP GỌN” VỀ KHÁM BHYT</h1>
    <div class="col-content"><div class="format-content">
      <div class="x14z9mp">Giới thiệu chung về khám bảo hiểm y tế tại bệnh viện.</div>
      <p><strong>Người tham gia BHYT được chuyển tuyến như thế nào?</strong></p>
      <p>Thực hiện theo quy định Thông tư 01/2025/TT-BYT của Bộ Y tế.</p>
      <p>Chia sẻ</p>
    </div></div>
    </body></html>"""
    p, raw_dir = _write_html(tmp_path, "twhcm.html", html)
    doc = parse_bvrhm(p, raw_dir, "https://benhvienranghammat.vn/hoi-nhanh-dap-gon/")
    assert doc.source == "bvrhm"
    assert doc.language == "vi"
    assert doc.publication_date == "2026-09-08"
    assert doc.source_metadata["hospital_id"] == "tw_hcm"
    assert doc.source_metadata["category_type"] == "faq"
    titles = [s.title for s in doc.sections]
    assert "Người tham gia BHYT được chuyển tuyến như thế nào?" in titles
    all_text = "\n".join(b.text for s in doc.sections for b in s.blocks)
    assert "Thông tư 01/2025/TT-BYT" in all_text
    assert "Chia sẻ" not in all_text
    chunks = make_chunks(doc, _FakeTokenizer())
    assert chunks and validate_chunk_sources(doc, chunks)


def test_parse_bvrhm_hcm_lists_tables_and_boilerplate_removal(tmp_path: Path):
    html = """<!doctype html><html><body>
    <h1>Header Logo</h1>
    <h1 class="entry-title">Chăm sóc răng miệng định kỳ</h1>
    <div class="entry-content">
      <p>Khám răng định kỳ 6 tháng một lần giúp phát hiện sâu răng sớm.</p>
      <h2>Các bước vệ sinh răng miệng</h2>
      <ul><li>Đánh răng ít nhất 2 lần mỗi ngày</li><li>Dùng chỉ nha khoa</li></ul>
      <table><tr><th>Thao tác</th><th>Tần suất</th></tr><tr><td>Chải răng</td><td>2 lần/ngày</td></tr></table>
      <p>Nếu bạn gặp bất kì vấn đề nào, liên hệ hotline 0941007676 tại 263 – 265 Trần Hưng Đạo.</p>
      <footer class="entry-footer">Tag: nha khoa</footer><!-- .entry-footer -->
    </div>
    </body></html>"""
    p, raw_dir = _write_html(tmp_path, "hcm.html", html)
    doc = parse_bvrhm(p, raw_dir, "https://bvranghammat.com/suc-khoe-rang-mieng/kham-dinh-ky/")
    assert doc.title == "Chăm sóc răng miệng định kỳ"
    kinds = [b.kind for s in doc.sections for b in s.blocks]
    assert "list" in kinds and "table" in kinds and "paragraph" in kinds
    all_text = "\n".join(b.text for s in doc.sections for b in s.blocks)
    assert "0941007676" not in all_text
    assert "Tag: nha khoa" not in all_text
    assert ".entry-footer" not in all_text
    chunks = make_chunks(doc, _FakeTokenizer())
    assert validate_chunk_sources(doc, chunks)


def test_parse_bvrhm_dn_ignores_sidebar_hr_and_share(tmp_path: Path):
    html = """<!doctype html><html><body>
    <h1>Điều trị viêm tủy răng</h1>
    <div class="entry-content">
      <div class="jeg_share_button">Share FB</div>
      <div class="content-inner">
        <p>Viêm tủy răng cần được điều trị nội nha kịp thời.</p>
        <h3>Tin liên quan</h3>
        <p>Thông báo tuyển dụng viên chức</p>
      </div>
    </div>
    <aside><article><h3>Tuyển dụng bác sĩ</h3></article></aside>
    </body></html>"""
    p, raw_dir = _write_html(tmp_path, "dn.html", html)
    doc = parse_bvrhm(p, raw_dir, "https://benhvienranghammatdn.vn/dieu-tri-viem-tuy/")
    all_text = "\n".join(b.text for s in doc.sections for b in s.blocks)
    assert "Viêm tủy răng cần được điều trị nội nha kịp thời." in all_text
    assert "tuyển dụng" not in all_text.lower()
    assert "Share FB" not in all_text


def test_parse_tw_hn_and_cantho_dates_and_containers(tmp_path: Path):
    hn_html = """<!doctype html><html><body>
    <div class="detail-news">
      <h1>RĂNG KHÔN MỌC LỆCH VÀ KHI NÀO PHẢI NHỔ</h1>
      <span class="clock">20/09/2021</span>
      <p>Răng khôn mọc lệch dễ gây viêm lợi trùm và sâu răng kế cận.</p>
      <div class="news-other"><a>Đấu thầu thiết bị</a></div>
    </div>
    </body></html>"""
    p1, r1 = _write_html(tmp_path, "hn.html", hn_html)
    d1 = parse_bvrhm(p1, r1, "https://ranghammat.org.vn/rang-khon-moc-lech")
    assert d1.publication_date == "2021-09-20"
    assert d1.source_metadata["hospital_id"] == "tw_hn"
    assert all("Đấu thầu" not in b.text for s in d1.sections for b in s.blocks)

    ct_html = """<!doctype html><html><body>
    <div id="dnn_ContentPaneMD8BN"><div class="panel">
      <div class="panel-heading">NEWS Hiển thị tin chuyên mục</div>
      <div class="panel-body">
        <div class="cms_divTieuDe">Chứng Hôi Miệng</div>
        <span>[ Cập nhật vào ngày1 (01/11/2017) ]</span>
        <p class="cms_divTomTat">Tóm tắt trùng lặp cần bỏ qua.</p>
        <div class="cssNoiDung">
          <p class="MsoNormal">Hôi miệng thường xuất phát từ mảng bám lưỡi và viêm nha chu.</p>
          <p>Chia sẻ</p>
        </div>
      </div>
    </div></div>
    </body></html>"""
    p2, r2 = _write_html(tmp_path, "ct.html", ct_html)
    d2 = parse_bvrhm(p2, r2, "https://bvmatranghammatcantho.vn/?tabid=5069&NDID=59836&key=Chung_Hoi_Mieng")
    assert d2.title == "Chứng Hôi Miệng"
    assert d2.publication_date == "2017-11-01"
    texts = [b.text for s in d2.sections for b in s.blocks]
    assert texts == ["Hôi miệng thường xuất phát từ mảng bám lưỡi và viêm nha chu."]


def test_robots_and_decode_html():
    session = MagicMock()
    robots_resp = MagicMock(status_code=200, text="User-agent: *\nDisallow: /wp-admin/\nCrawl-delay: 3\n")
    session.get.return_value = robots_resp
    cache = RobotsCache(session)
    assert cache.allowed("https://example.vn/bai-viet/")
    assert not cache.allowed("https://example.vn/wp-admin/admin.php")
    assert cache.crawl_delay("https://example.vn/bai-viet/") == pytest.approx(3.0)

    limiter = HostRateLimiter(min_delay=DEFAULT_DELAY)
    assert limiter.min_delay >= 2.0

    resp = MagicMock(content="Răng hàm mặt".encode("utf-8"), encoding="ISO-8859-1")
    assert decode_html(resp) == "Răng hàm mặt"


def test_parse_bvrhm_table_with_caption_and_colspan(tmp_path: Path):
    html = """<!doctype html><html><body>
    <h1>So sánh phương pháp phục hình</h1>
    <div class="entry-content"><div class="content-inner">
      <table>
        <caption>Bảng so sánh</caption>
        <tr><th colspan="2">Phân loại răng sứ</th></tr>
        <tr><td>Kim loại</td><td>Độ bền cao</td></tr>
      </table>
    </div></div>
    </body></html>"""
    p, raw_dir = _write_html(tmp_path, "dn_table.html", html)
    doc = parse_bvrhm(p, raw_dir, "https://benhvienranghammatdn.vn/so-sanh-rang-su/")
    table_blocks = [b for s in doc.sections for b in s.blocks if b.kind == "table"]
    assert len(table_blocks) == 1
    assert "Phân loại răng sứ" in table_blocks[0].text
    chunks = make_chunks(doc, _FakeTokenizer())
    assert chunks and validate_chunk_sources(doc, chunks)
