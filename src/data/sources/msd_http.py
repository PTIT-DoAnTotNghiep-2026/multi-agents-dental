"""Tải HTML MSD trong phạm vi nha khoa, kiểm tra robots và redirect."""
import time
import unicodedata
from urllib.parse import quote, unquote, urljoin, urlsplit, urlunsplit

from protego import Protego

BASE_URL = "https://www.msdmanuals.com"
SCOPE = "/vi/professional/rối-loạn-nha-khoa"
START_URL = BASE_URL + SCOPE
USER_AGENT = "C20DentalResearch/0.1"

# Các bài Răng Hàm Mặt bổ sung ngoài chương nha khoa (chỉ tiếng Việt /vi/professional).
EXTRA_RHM_PATHS = frozenset(
    unicodedata.normalize("NFC", "/vi/professional/" + slug)
    for slug in (
        # Bệnh ở miệng - họng, tuyến nước bọt, vị giác, khối cổ & u đầu cổ
        "rối-loạn-về-tai-mũi-họng/bệnh-ở-miệng-và-họng/nhiễm-trùng-khoang-dưới-hàm",
        "rối-loạn-về-tai-mũi-họng/bệnh-ở-miệng-và-họng/sỏi-nước-bọt",
        "rối-loạn-về-tai-mũi-họng/bệnh-ở-miệng-và-họng/viêm-tuyến-nước-bọt",
        "rối-loạn-về-tai-mũi-họng/bệnh-ở-miệng-và-họng/suy-giảm-chức-năng-màn-hầu-hầu",
        "rối-loạn-về-tai-mũi-họng/bệnh-ở-miệng-và-họng/áp-xe-cạnh-họng",
        "rối-loạn-về-tai-mũi-họng/các-khối-u-vùng-đầu-cổ/tổng-quan-về-các-khối-u-vùng-đầu-cổ",
        "rối-loạn-về-tai-mũi-họng/các-khối-u-vùng-đầu-cổ/ung-thư-tế-bào-vẩy-khoang-miệng",
        "rối-loạn-về-tai-mũi-họng/các-khối-u-vùng-đầu-cổ/ung-thư-biểu-mô-tế-bào-vẩy-họng-miệng",
        "rối-loạn-về-tai-mũi-họng/các-khối-u-vùng-đầu-cổ/khối-u-hàm",
        "rối-loạn-về-tai-mũi-họng/các-khối-u-vùng-đầu-cổ/các-khối-u-tuyến-nước-bọt",
        "rối-loạn-về-tai-mũi-họng/phương-pháp-tiếp-cận-với-bệnh-nhân-với-triệu-chứng-mũi-họng/tổng-quan-các-bất-thường-về-khứu-giác-và-vị-giác",
        "rối-loạn-về-tai-mũi-họng/phương-pháp-tiếp-cận-với-bệnh-nhân-với-triệu-chứng-mũi-họng/khối-ở-cổ",
        # Chấn thương xương hàm mặt, khí áp răng
        "chấn-thương-ngộ-độc/chấn-thương-vùng-mặt/gãy-xương-hàm-dưới-và-xương-mặt",
        "chấn-thương-ngộ-độc/tổn-thương-khi-lặn-hoặc-làm-việc-trong-môi-trường-khí-nén/chấn-thương-khí-áp-răng-mặt-nạ-và-mắt",
        # Nhi khoa: mọc răng, dị tật sọ mặt / hàm / hở môi hàm ếch
        "khoa-nhi/chăm-sóc-trẻ-sơ-sinh-và-trẻ-nhũ-nhi/mọc-răng",
        "khoa-nhi/dị-tật-sọ-mặt-bẩm-sinh/tổng-quan-về-dị-tật-sọ-mặt-bẩm-sinh",
        "khoa-nhi/dị-tật-sọ-mặt-bẩm-sinh/hở-môi-và-hở-hàm-ếch",
        "khoa-nhi/dị-tật-sọ-mặt-bẩm-sinh/dị-tật-hàm-bẩm-sinh",
        # Thần kinh sọ vùng hàm mặt
        "rối-loạn-thần-kinh/bệnh-lý-thần-kinh-thị-giác-và-dây-thần-kinh-sọ-não/đau-dây-thần-kinh-sinh-ba",
        "rối-loạn-thần-kinh/bệnh-lý-thần-kinh-thị-giác-và-dây-thần-kinh-sọ-não/đau-dây-thần-kinh-thiệt-hầu",
        "rối-loạn-thần-kinh/bệnh-lý-thần-kinh-thị-giác-và-dây-thần-kinh-sọ-não/liệt-thần-kinh-mặt",
        # Bệnh tự miễn / da liễu niêm mạc miệng
        "rối-loạn-mô-cơ-xương-và-mô-liên-kết/bệnh-thấp-khớp-hệ-thống/hội-chứng-sjögren",
        "rối-loạn-da-liễu/bệnh-da-bọng-nước/bệnh-bọng-nước-dạng-pemphigus-niêm-mạc",
        "rối-loạn-da-liễu/bệnh-vẩy-nến-và-các-bệnh-bong-tróc/lichen-phẳng",
        "rối-loạn-da-liễu/các-rối-loạn-quá-mẫn-và-phản-ứng-da/hồng-ban-đa-dạng",
        # Nhiễm trùng vùng miệng - hàm mặt
        "bệnh-truyền-nhiễm/enterovirus/bệnh-tay-chân-miệng-hfmd",
        "bệnh-truyền-nhiễm/enterovirus/viêm-họng-mụn-nước",
        "bệnh-truyền-nhiễm/vi-rút-herpes/nhiễm-virus-herpes-simplex-hsv",
        "bệnh-truyền-nhiễm/nấm/nhiễm-nấm-candida",
        "bệnh-truyền-nhiễm/vi-khuẩn-kỵ-khí/nhiễm-nấm-actinomycosis",
        # Fluor (nhiễm độc và thiếu hụt ảnh hưởng men răng)
        "rối-loạn-dinh-dưỡng/thiếu-hụt-khoáng-chất-và-độc-tính/độc-tố-fluor",
        "rối-loạn-dinh-dưỡng/thiếu-hụt-khoáng-chất-và-độc-tính/thiếu-hụt-flo",
    )
)


class CrawlStopped(RuntimeError):
    pass


def normalize_url(url, base=START_URL):
    """Chuẩn hóa URL và chỉ giữ các trang nha khoa hoặc bài RHM mở rộng đã chọn."""
    parsed = urlsplit(urljoin(base, url))
    if parsed.scheme != "https" or parsed.netloc.lower() != "www.msdmanuals.com":
        return None
    path = unicodedata.normalize("NFC", unquote(parsed.path)).rstrip("/")
    if any(part in [".", ".."] for part in path.split("/")):
        return None
    if path != SCOPE and not path.startswith(SCOPE + "/") and path not in EXTRA_RHM_PATHS:
        return None
    return urlunsplit(("https", "www.msdmanuals.com", quote(path, safe="/"), "", ""))


def is_article_url(url):
    url = normalize_url(url)
    return bool(url and len(urlsplit(url).path.strip("/").split("/")) >= 5)


def load_robots(session):
    response = session.get(BASE_URL + "/robots.txt", timeout=30, allow_redirects=False)
    response.raise_for_status()
    if response.is_redirect:
        raise CrawlStopped("robots.txt bị redirect; cần kiểm tra lại địa chỉ")
    return Protego.parse(response.text)


def get_html(session, robots, url, delay):
    url = normalize_url(url)
    if not url:
        raise ValueError("URL nằm ngoài phạm vi crawl")
    for _ in range(6):
        if not robots.can_fetch(url, USER_AGENT):
            raise ValueError("robots.txt không cho phép crawl URL này")
        time.sleep(delay)
        response = session.get(url, timeout=30, allow_redirects=False)
        if response.status_code in [401, 403, 429]:
            raise CrawlStopped(f"HTTP {response.status_code}; dừng tải, thử lại sau")
        if response.is_redirect:
            location = response.headers.get("Location")
            url = normalize_url(location, url) if location else None
            if not url:
                raise ValueError("Trang bị redirect ra ngoài phạm vi nha khoa")
            continue
        response.raise_for_status()
        if "text/html" not in response.headers.get("Content-Type", ""):
            raise ValueError("Nội dung trả về không phải HTML")
        return response.text, url
    raise ValueError("Quá nhiều redirect")
