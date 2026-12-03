from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from bs4 import BeautifulSoup, Comment, Declaration, Doctype, NavigableString, ProcessingInstruction, Tag

from src.data.public_schema import DocumentBuilder, Locator, Processing, PublicDocument, make_document, save_raw, table_text
from src.data.sources.markup import clean, parse_table

_IGNORED_TEXT_NODES = (Comment, Declaration, Doctype, ProcessingInstruction)

BLOCK_TAGS = frozenset({"div", "section", "article", "blockquote", "main", "p", "ul", "ol", "table", "h1", "h2", "h3", "h4", "h5", "h6"})
HEADING_TAGS = frozenset({"h2", "h3", "h4", "h5", "h6"})
IGNORE_TAGS = frozenset({"script", "style", "noscript", "svg", "iframe", "form", "button", "input", "select", "textarea", "nav", "aside", "figure", "figcaption"})
END_SECTION_TITLES = ("tin liên quan", "bài viết liên quan", "tin cùng chuyên mục", "xem thêm bài viết", "bình luận")


@dataclass(frozen=True)
class HospitalSpec:
    """Configuration for extracting articles from an official specialist dental hospital."""

    hospital_id: str
    hospital_name: str
    domains: tuple[str, ...]
    title_selectors: tuple[str, ...]
    content_selectors: tuple[str, ...]
    decompose_selectors: tuple[str, ...] = ()
    multi_container: bool = False


HOSPITAL_SPECS: tuple[HospitalSpec, ...] = (
    HospitalSpec(
        hospital_id="tw_hcm",
        hospital_name="Bệnh viện Răng Hàm Mặt Trung ương TP.HCM",
        domains=("benhvienranghammat.vn",),
        title_selectors=("h1", "meta[property='og:title']"),
        content_selectors=(".format-content",),
        decompose_selectors=(".news-other", ".related-posts", ".share-social", ".breadcrumb"),
        multi_container=True,
    ),
    HospitalSpec(
        hospital_id="bvrhm_hcm",
        hospital_name="Bệnh viện Răng Hàm Mặt TP.HCM",
        domains=("bvranghammat.com",),
        title_selectors=("h1.entry-title", ".entry-title", "h1"),
        content_selectors=(".entry-content",),
        decompose_selectors=("footer.entry-footer", ".entry-footer", ".sharedaddy", ".jp-relatedposts", ".post-navigation"),
    ),
    HospitalSpec(
        hospital_id="bvrhm_dn",
        hospital_name="Bệnh viện Răng Hàm Mặt TP. Đà Nẵng",
        domains=("benhvienranghammatdn.vn",),
        title_selectors=("h1.jeg_post_title", "h1"),
        content_selectors=(".entry-content .content-inner", ".entry-content"),
        decompose_selectors=(".jeg_share_button", ".jnews_related_post", ".jeg_post_tags", ".jeg_post_meta", ".jeg_ad"),
    ),
    HospitalSpec(
        hospital_id="tw_hn",
        hospital_name="Bệnh viện Răng Hàm Mặt Trung ương Hà Nội",
        domains=("ranghammat.org.vn",),
        title_selectors=(".detail-news h1", "h1"),
        content_selectors=(".detail-news",),
        decompose_selectors=("h1", ".clock", ".news-other", ".share", ".social-share"),
    ),
    HospitalSpec(
        hospital_id="cantho",
        hospital_name="Bệnh viện Mắt - Răng Hàm Mặt TP. Cần Thơ",
        domains=("bvmatranghammatcantho.vn",),
        title_selectors=(".cms_divTieuDe", "h1"),
        content_selectors=(".cssNoiDung", "#dnn_ContentPaneMD8BN .panel-body"),
        decompose_selectors=(".panel-heading", ".cms_divTieuDe", ".cms_divTomTat", ".social", ".share"),
    ),
)

_NOISE_EXACT = frozenset({"chia sẻ", "chia sẻ:", "xem thêm", "tin liên quan", "bài viết liên quan", "*", "-", "–", "—", "..."})
_DATE_DMY = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)")
_DATE_ISO = re.compile(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)")


def detect_hospital(source_url: str, hospital_id: str | None = None) -> HospitalSpec:
    """Resolve the HospitalSpec matching source_url or an explicit hospital_id."""
    if hospital_id:
        for spec in HOSPITAL_SPECS:
            if spec.hospital_id == hospital_id:
                return spec
    host = urlparse(source_url).netloc.lower()
    host = host.removeprefix("www.")
    for spec in HOSPITAL_SPECS:
        if any(host == d or host.endswith("." + d) for d in spec.domains):
            return spec
    raise ValueError(f"Unsupported hospital domain for URL: {source_url}")


def make_document_id(hospital_id: str, source_url: str) -> str:
    """Build a schema-valid deterministic document_id for a hospital article URL."""
    code = re.sub(r"[^A-Za-z0-9]", "", hospital_id.upper())
    digest = hashlib.sha256(source_url.strip().encode("utf-8")).hexdigest()[:10]
    return f"BVRHM-{code}-{digest}"


def _clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    lines = [line for line in lines if line]
    return "\n".join(lines).strip()


def _tag_text_preserve_breaks(tag: Tag) -> str:
    parts: list[str] = []
    for desc in tag.descendants:
        if isinstance(desc, NavigableString) and not isinstance(desc, _IGNORED_TEXT_NODES):
            if getattr(desc, "parent", None) and desc.parent.name in IGNORE_TAGS:
                continue
            parts.append(str(desc))
        elif isinstance(desc, Tag) and desc.name == "br":
            parts.append("\n")
    return _clean_text("".join(parts))


def _is_noise_text(text: str) -> bool:
    low = text.lower().strip()
    if not low or low in _NOISE_EXACT:
        return True
    if re.fullmatch(r"[\W_]+", low):
        return True
    if low.startswith("[ cập nhật") and low.endswith("]"):
        return True
    if len(low) <= 45 and (low.startswith(("nguồn:", "nguồn :", "theo ", "tác giả:", "ảnh:")) or low in ("chia sẻ", "đăng ký ngay")):
        return True
    if len(low) < 420 and (
        "263 – 265 trần hưng đạo" in low
        or "263 - 265 trần hưng đạo" in low
        or "0941007676" in low
        or "hotline:" in low
        or ("bệnh viện răng hàm mặt tp hồ chí minh luôn sẵn sàng" in low and "hotline" in low)
        or "địa chỉ bệnh viện răng hàm mặt" in low
    ):
        return True
    return False


def _is_end_marker(text: str) -> bool:
    low = re.sub(r"[:\s]+$", "", text.lower().strip())
    return any(low == marker or low.startswith(marker + " ") for marker in END_SECTION_TITLES)


def _extract_title(soup: BeautifulSoup, spec: HospitalSpec) -> str:
    for selector in spec.title_selectors:
        tag = soup.select_one(selector)
        if not tag:
            continue
        raw = tag.get("content", "") if tag.name == "meta" else tag.get_text(" ", strip=True)
        title = clean(_clean_text(raw))
        if title:
            return title
    if soup.title and soup.title.string:
        title = clean(_clean_text(soup.title.string))
        title = re.split(r"\s+[|\-–]\s+Bệnh viện", title, maxsplit=1)[0].strip()
        if title:
            return title
    raise ValueError(f"Could not extract title using {spec.title_selectors}")


def _extract_date(soup: BeautifulSoup, spec: HospitalSpec, explicit_date: str | None) -> str | None:
    if explicit_date:
        m_iso = _DATE_ISO.search(explicit_date)
        if m_iso:
            return m_iso.group(0)
        m_dmy = _DATE_DMY.search(explicit_date)
        if m_dmy:
            d, m, y = m_dmy.groups()
            return f"{y}-{int(m):02d}-{int(d):02d}"
    for sel, attr in (
        ("meta[property='article:published_time']", "content"),
        ("meta[name='publish-date']", "content"),
        ("time[datetime]", "datetime"),
    ):
        tag = soup.select_one(sel)
        if tag and tag.get(attr):
            m = _DATE_ISO.search(tag[attr])
            if m:
                return m.group(0)
    date_candidates = []
    if spec.hospital_id == "tw_hn":
        clock = soup.select_one(".detail-news .clock")
        if clock:
            date_candidates.append(clock.get_text(" ", strip=True))
    elif spec.hospital_id == "cantho":
        pane = soup.select_one("#dnn_ContentPaneMD8BN")
        if pane:
            date_candidates.append(pane.get_text(" ", strip=True)[:400])
    for candidate in date_candidates:
        m_dmy = _DATE_DMY.search(candidate)
        if m_dmy:
            d, m, y = m_dmy.groups()
            return f"{y}-{int(m):02d}-{int(d):02d}"
    return None


def _is_bold_heading(tag: Tag, text: str) -> bool:
    if "\n" in text or len(text) < 4 or len(text) > 130 or _is_noise_text(text):
        return False
    strong = tag.find(["strong", "b"])
    if not strong:
        return False
    bold_text = _clean_text("".join(s.get_text(" ", strip=True) for s in tag.find_all(["strong", "b"])))
    if not bold_text or len(bold_text) < 0.85 * len(text):
        return False
    if text.endswith("?"):
        return True
    if re.match(r"^(?:[IVX]+|\d+)(?:\.\d+)*[.)]\s+\S", text) and not text.endswith("."):
        return True
    if re.match(r"^(?:Câu|Bước)\s+\d+\b", text, flags=re.IGNORECASE):
        return True
    if text.endswith((".", ";", "!", ":")):
        return False
    return len(text.split()) <= 18


def _is_layout_table(table: Tag) -> bool:
    if table.find(["table", "h1", "h2", "h3", "div"]):
        return True
    rows = table.find_all("tr")
    if len(rows) <= 1 and len(table.get_text(" ", strip=True)) > 350:
        return True
    return False


def _table_to_text(table_tag: Tag) -> tuple[str, object] | None:
    if _is_layout_table(table_tag):
        return None
    table_data = parse_table(table_tag)
    if not table_data.cells:
        return None
    text = table_text(table_data)
    if not text.strip():
        return None
    return text, table_data


def _css_hint(tag: Tag, base_selector: str) -> str:
    tag_id = tag.get("id")
    if tag_id:
        return f"#{tag_id}"
    return f"{base_selector} > {tag.name}"


def parse_bvrhm(
    path: str | Path,
    raw_dir: str | Path,
    source_url: str,
    retrieved_at: str | None = None,
    *,
    hospital_id: str | None = None,
    category_type: str | None = None,
    publication_date: str | None = None,
) -> PublicDocument:
    """Parse a downloaded Vietnamese dental hospital HTML page into a PublicDocument."""
    html_path = Path(path)
    raw_html = html_path.read_text(encoding="utf-8", errors="replace")
    spec = detect_hospital(source_url, hospital_id=hospital_id)
    soup = BeautifulSoup(raw_html, "html.parser")

    title = _extract_title(soup, spec)
    pub_date = _extract_date(soup, spec, publication_date)
    raw = save_raw(html_path, Path(raw_dir), "text/html", acquisition_url=source_url, retrieved_at=retrieved_at)

    containers: list[tuple[Tag, str]] = []
    for sel in spec.content_selectors:
        found = soup.select(sel) if spec.multi_container else ([soup.select_one(sel)] if soup.select_one(sel) else [])
        for el in found:
            if el is not None:
                containers.append((el, sel))
        if containers:
            break
    if not containers:
        raise ValueError(f"Could not locate content container for {source_url} ({spec.hospital_id})")

    doc_id = make_document_id(spec.hospital_id, source_url)
    builder = DocumentBuilder(doc_id)
    root_section = builder.section(title, Locator(url=source_url, path=containers[0][1]))
    # stack stores (level, Section); root_section stays at level 1.
    stack: list[tuple[int, object]] = [(1, root_section)]
    stop_walking = False

    def push_section(level: int, heading_text: str, locator: Locator) -> None:
        while len(stack) > 1 and stack[-1][0] >= level:
            stack.pop()
        parent = stack[-1][1]
        sec = builder.section(heading_text, locator, parent=parent)
        stack.append((level, sec))

    def current_section():
        return stack[-1][1]

    def emit_paragraph(text: str, locator: Locator) -> None:
        text = _clean_text(text)
        if not text or _is_noise_text(text):
            return
        if text.lower().strip() == title.lower().strip():
            return
        builder.block(current_section(), "paragraph", text, locator)

    def flush_inline(buf: list[str], locator: Locator) -> None:
        if not buf:
            return
        text = _clean_text("".join(buf))
        buf.clear()
        emit_paragraph(text, locator)

    def walk(node: Tag, base_sel: str) -> None:
        nonlocal stop_walking
        if stop_walking or node.name in IGNORE_TAGS:
            return

        if node.name in HEADING_TAGS:
            heading_text = clean(_clean_text(node.get_text(" ", strip=True)))
            if heading_text and _is_end_marker(heading_text):
                stop_walking = True
                return
            if heading_text and not _is_noise_text(heading_text) and heading_text.lower() != title.lower():
                level = int(node.name[1])
                push_section(level, heading_text, Locator(url=source_url, path=_css_hint(node, base_sel)))
            return

        if node.name == "p":
            text = _tag_text_preserve_breaks(node)
            if not text:
                return
            if _is_end_marker(text):
                stop_walking = True
                return
            if _is_bold_heading(node, text):
                push_section(2, text, Locator(url=source_url, path=_css_hint(node, base_sel)))
                return
            emit_paragraph(text, Locator(url=source_url, path=_css_hint(node, base_sel)))
            return

        if node.name in ("ul", "ol"):
            li_tags = node.find_all("li", recursive=False) or node.find_all("li")
            items = []
            for li in li_tags:
                txt = _clean_text(li.get_text(" ", strip=True))
                if txt and not _is_noise_text(txt):
                    items.append(txt)
            if items:
                joined = "\n".join(f"- {item}" for item in items)
                builder.block(current_section(), "list", joined, Locator(url=source_url, path=_css_hint(node, base_sel)), list_items=items)
            return

        if node.name == "table":
            parsed = _table_to_text(node)
            if parsed is not None:
                table_text, table_data = parsed
                builder.block(current_section(), "table", table_text, Locator(url=source_url, path=_css_hint(node, base_sel)), table=table_data)
                return
            for td in node.find_all(["td", "th"], recursive=True):
                walk(td, base_sel)
            return

        has_block_children = any(isinstance(c, Tag) and c.name in BLOCK_TAGS for c in node.children)
        if not has_block_children and node.name in ("div", "section", "article", "blockquote", "td", "th", "dd", "dt"):
            text = _tag_text_preserve_breaks(node)
            if text:
                if _is_end_marker(text):
                    stop_walking = True
                    return
                if _is_bold_heading(node, text):
                    push_section(2, text, Locator(url=source_url, path=_css_hint(node, base_sel)))
                    return
                emit_paragraph(text, Locator(url=source_url, path=_css_hint(node, base_sel)))
            return

        inline_buf: list[str] = []
        base_loc = Locator(url=source_url, path=base_sel)
        for child in node.children:
            if stop_walking:
                break
            if isinstance(child, NavigableString) and not isinstance(child, _IGNORED_TEXT_NODES):
                inline_buf.append(str(child))
            elif isinstance(child, Tag):
                if child.name in IGNORE_TAGS:
                    continue
                if child.name == "br":
                    inline_buf.append("\n")
                elif child.name in BLOCK_TAGS:
                    flush_inline(inline_buf, base_loc)
                    walk(child, base_sel)
                else:
                    inline_buf.append(child.get_text())
        flush_inline(inline_buf, base_loc)

    for container, sel in containers:
        if stop_walking:
            break
        for bad_sel in spec.decompose_selectors:
            for bad in container.select(bad_sel):
                bad.decompose()
        for ig in container.find_all(list(IGNORE_TAGS)):
            ig.decompose()
        for comment in container.find_all(string=lambda s: isinstance(s, _IGNORED_TEXT_NODES)):
            comment.extract()
        walk(container, sel)

    sections = builder.finish_sections()
    if not sections or not any(sec.blocks for sec in sections):
        raise ValueError(f"Extracted 0 content blocks from {source_url}")

    inferred_type = category_type or ("faq" if "?" in title or "hỏi" in title.lower() else "gdsk")
    topic_label = f"{spec.hospital_name} — {'Hỏi đáp bệnh nhân' if inferred_type == 'faq' else 'Giáo dục sức khỏe'}"
    processing = Processing(
        parser="bvrhm_html",
        method="curated_hospital_gdsk_faq",
        quality_flags=[],
    )
    return make_document(
        document_id=doc_id,
        title=title,
        source="bvrhm",
        language="vi",
        source_url=source_url,
        content_type="full_text",
        content_scope="full_document",
        publication_date=pub_date,
        source_metadata={
            "hospital_id": spec.hospital_id,
            "hospital_name": spec.hospital_name,
            "category_type": inferred_type,
            "collection_topic": topic_label,
        },
        raw=raw,
        processing=processing,
        sections=sections,
    )
