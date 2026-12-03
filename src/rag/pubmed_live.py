"""Tìm kiếm PubMed trực tuyến theo thời gian thực cho Nguồn 2 của Kho công khai (Agent 3)."""
from dataclasses import dataclass
from html import unescape
import json
import logging
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

from src.rag.base import DentalDocument

logger = logging.getLogger(__name__)

NCBI_ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
NCBI_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
EUROPEPMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
USER_AGENT = "DentalMultiAgentRAG/1.0 (PubMedLiveRetriever)"

_VIETNAMESE_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ"
    r"ÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ]"
)
_QUERY_STOPWORDS = {
    "a", "about", "after", "alleviate", "alleviating", "an", "and", "any", "are", "around",
    "as", "at", "be", "before", "between", "blocks", "both", "by", "can", "cause", "causes",
    "comparative", "compare", "comparison", "content", "difference", "different",
    "do", "does", "during", "effect", "effective", "effectiveness", "either", "for", "from",
    "give", "gives", "good", "guideline", "guidelines", "had", "has", "have", "help", "helps",
    "helping", "how", "improve", "improves", "improving", "in", "incidence", "inhibitory",
    "into", "is", "it", "kind", "kinds", "large", "lead", "leads", "make", "makes", "many",
    "material", "materials", "meta", "more", "most", "much", "need", "needs", "of", "on", "or",
    "other", "others", "outcome", "outcomes", "patient", "patients", "people", "person",
    "prevent", "preventing", "prevention", "rate", "recent", "reduce", "reduces", "reducing",
    "relieve", "relieves", "relieving", "result", "results", "review", "reviews", "role",
    "same", "say", "says", "tell", "tells", "should", "some", "study", "studies", "such", "supplemental", "systematic", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "through", "to", "type", "types", "under", "use", "used", "using", "very",
    "was", "well", "what", "when", "where", "which", "who", "why", "with", "work", "working",
    "works", "would",
    "advantage", "advantages", "benefit", "benefits", "care", "characteristic", "characteristics",
    "con", "cons", "daily", "disadvantage", "disadvantages", "drawback", "drawbacks", "efficacy",
    "feature", "features", "limitation", "limitations", "method", "methods", "pro", "pros",
    "solution", "way", "ways",
}
_HIGH_EVIDENCE_CLAUSE = (
    '("Practice Guideline"[Publication Type] OR "Guideline"[Publication Type] '
    'OR "Consensus Development Conference"[Publication Type] '
    'OR "Systematic Review"[Publication Type] OR "Meta-Analysis"[Publication Type] '
    'OR "Review"[Publication Type])'
)
_DENTAL_SCOPE_CLAUSE = (
    '("Dentistry"[MeSH Terms] OR "Stomatognathic Diseases"[MeSH Terms] OR '
    'dental[Title/Abstract] OR oral[Title/Abstract] OR tooth[Title/Abstract] OR '
    'teeth[Title/Abstract] OR caries[Title/Abstract] OR periodontal[Title/Abstract] OR '
    'peri-implant[Title/Abstract] OR periimplantitis[Title/Abstract] OR '
    'endodontic[Title/Abstract] OR orthodontic[Title/Abstract] OR '
    'gingival[Title/Abstract] OR pulp[Title/Abstract] OR enamel[Title/Abstract])'
)
_EXCLUDED_PUB_TYPES = {
    "retracted publication",
    "retraction of publication",
    "published erratum",
    "erratum",
    "editorial",
    "letter",
    "comment",
}
# Khong dung "canine" vi trong nha khoa "canine" la rang nanh o nguoi.
_NON_HUMAN_ANIMAL_TITLE_RE = re.compile(
    r"\b(?:cats?|feline|dogs?|beagles?|equine|horses?|rats?|wistar|sprague-dawley|mice|mouse|murine|"
    r"porcine|pigs?|swine|bovine|cattle|ovine|rabbits?|sheep|goats?|monkeys?|macaques?|zebrafish|"
    r"veterinary|animal\s+stud(?:y|ies)|animal\s+models?|in\s+animals?)\b",
    re.IGNORECASE,
)
_HUMAN_CLINICAL_SIGNAL_RE = re.compile(
    r"\b(?:humans?|patients?|children|adolescents?|adults?|participants?|subjects?|clinical\s+trials?|"
    r"randomized|randomised|cohort|case-control|meta-analysis|systematic\s+review)\b",
    re.IGNORECASE,
)
_PRIORITY_LABELS = {
    "clinical_guideline": "Clinical Guideline",
    "systematic_review": "Systematic Review",
    "review": "Review",
    "clinical_trial": "Clinical Trial",
    "article": "PubMed Article",
}


@dataclass(frozen=True)
class PubMedArticle:
    """Bản ghi bài báo PubMed (Title + Abstract + metadata phân tầng)."""

    pmid: str
    title: str
    abstract: str
    journal: str = ""
    publication_year: int | None = None
    publication_date: str = ""
    publication_types: tuple[str, ...] = ()
    doi: str = ""
    pmcid: str = ""
    provider: str = "ncbi"


def has_vietnamese(text: str) -> bool:
    return bool(_VIETNAMESE_RE.search(text or ""))


def classify_priority(pub_types: tuple[str, ...] | list[str], title: str = "") -> tuple[str, float]:
    """Phân loại độ ưu tiên chứng cứ y khoa: Guideline > Systematic Review > Review > Trial > Article."""
    normalized = {pt.strip().lower() for pt in pub_types if pt}
    title_l = (title or "").lower()
    if normalized & {"practice guideline", "guideline", "consensus development conference"} or "clinical guideline" in title_l or "practice guideline" in title_l:
        return "clinical_guideline", 4.0
    if normalized & {"systematic review", "meta-analysis", "network meta-analysis"} or "systematic review" in title_l or "meta-analysis" in title_l:
        return "systematic_review", 3.2
    if "review" in normalized or "scoping review" in normalized or title_l.endswith("review") or ": a review" in title_l:
        return "review", 2.4
    if normalized & {"randomized controlled trial", "clinical trial", "controlled clinical trial"}:
        return "clinical_trial", 1.2
    return "article", 0.0


def is_excluded_article(pub_types: tuple[str, ...] | list[str], title: str = "", abstract: str = "") -> bool:
    """Loại bài rút lại, thư trao đổi, erratum, nghiên cứu động vật/thú y hoặc tóm tắt quá ngắn."""
    normalized = {pt.strip().lower() for pt in pub_types if pt}
    if normalized & _EXCLUDED_PUB_TYPES:
        return True
    title_l = (title or "").strip().lower()
    if title_l.startswith(("retraction:", "retracted:", "erratum:", "corrigendum:")):
        return True
    if _NON_HUMAN_ANIMAL_TITLE_RE.search(title_l):
        return True
    abs_text = " ".join((abstract or "").split())
    if len(abs_text) < 40:
        return True
    if _NON_HUMAN_ANIMAL_TITLE_RE.search(abs_text) and not _HUMAN_CLINICAL_SIGNAL_RE.search(title_l):
        return True
    return False


def score_article_priority(article: PubMedArticle, reference_year: int | None = None) -> float:
    """Chấm điểm ưu tiên kết hợp loại nghiên cứu (Review/Systematic Review/Guideline) và độ mới."""
    _, tier_score = classify_priority(article.publication_types, article.title)
    now_year = reference_year or datetime.now(timezone.utc).year
    year = article.publication_year
    if year and 1980 <= year <= now_year + 1:
        age = max(0, now_year - year)
        recency = max(0.0, 1.0 - min(age, 20) / 20.0)
    else:
        recency = 0.0
    return tier_score + 0.8 * recency


def _extract_preserved_tokens(text: str) -> list[str]:
    """Giữ các mã viết tắt y khoa (MIH, SDF, MTA...) hoặc thuật ngữ ASCII nguyên bản từ câu hỏi gốc."""
    tokens = []
    seen = set()
    for match in re.findall(r"\b[A-Za-z][A-Za-z0-9-]{1,}\b", text or ""):
        # Chỉ giữ viết tắt in hoa/lẫn số hoặc từ ASCII dài trong câu tiếng Việt (tránh giữ tên tiếng Việt không dấu).
        is_acronym = bool(re.search(r"[A-Z]{2,}|[A-Z]\d", match))
        lowered = match.lower()
        if is_acronym and lowered not in seen:
            seen.add(lowered)
            tokens.append(match)
    return tokens


def clean_search_terms(text: str, max_terms: int = 6) -> list[str]:
    """Rút gọn câu hỏi tiếng Anh thành các từ khóa tìm kiếm PubMed gọn, tránh quá chặt."""
    cleaned = re.sub(r"[^\w\s-]", " ", (text or "").strip())
    tokens = []
    seen = set()
    acronyms = []
    regular = []
    for token in cleaned.split():
        lowered = token.lower()
        if len(lowered) < 2 or lowered in _QUERY_STOPWORDS or lowered in seen:
            continue
        if token.isdigit():
            continue
        seen.add(lowered)
        if re.search(r"[A-Z]{2,}", token):
            acronyms.append(token)
        else:
            regular.append(token)
    for token in [*acronyms, *regular]:
        tokens.append(token)
        if len(tokens) >= max_terms:
            break
    return tokens


def _default_http_get(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _resolve_translator(translator):
    if translator is None:
        return None
    if hasattr(translator, "translate_vi_to_en"):
        return translator.translate_vi_to_en
    inner = getattr(translator, "translator", None)
    if callable(translator) and inner is not None and hasattr(translator, "protect_terms"):
        def _bilingual_translate(text: str) -> str:
            result = translator(text)
            if isinstance(result, dict):
                en_item = next(
                    (item.get("text") for item in result.get("queries", []) if item.get("language") == "en"),
                    None,
                )
                if en_item:
                    return str(en_item)
            protected, _ = translator.protect_terms(text)
            if hasattr(inner, "translate"):
                return inner.translate(protected, "vi", "en")
            return ""
        return _bilingual_translate
    if inner is not None:
        if hasattr(inner, "translate_vi_to_en"):
            return inner.translate_vi_to_en
        if hasattr(inner, "translate"):
            return lambda text: inner.translate(text, "vi", "en")
    if hasattr(translator, "translate"):
        return lambda text: translator.translate(text, "vi", "en")
    if callable(translator):
        return translator
    return None


def _strip_tags(text: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", text or "")
    return " ".join(unescape(no_tags).split())


def _extract_year(raw: str | None) -> int | None:
    if not raw:
        return None
    match = re.search(r"(19|20)\d{2}", raw)
    return int(match.group(0)) if match else None


def parse_ncbi_efetch_xml(xml_bytes: bytes) -> list[PubMedArticle]:
    """Phân tích XML từ NCBI efetch.fcgi sang danh sách PubMedArticle."""
    root = ET.fromstring(xml_bytes)
    articles = []
    for node in root.findall(".//PubmedArticle"):
        pmid = (node.findtext(".//MedlineCitation/PMID") or "").strip()
        title_el = node.find(".//Article/ArticleTitle")
        title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
        if not pmid or not title:
            continue
        abs_parts = []
        for abs_el in node.findall(".//Article/Abstract/AbstractText"):
            chunk_text = " ".join("".join(abs_el.itertext()).split())
            if not chunk_text:
                continue
            label = (abs_el.attrib.get("Label") or "").strip()
            abs_parts.append(f"{label}: {chunk_text}" if label and not chunk_text.upper().startswith(f"{label.upper()}:") else chunk_text)
        abstract = "\n".join(abs_parts).strip()
        pub_types = tuple(
            pt.text.strip()
            for pt in node.findall(".//Article/PublicationTypeList/PublicationType")
            if pt.text and pt.text.strip()
        )
        journal = (
            node.findtext(".//Article/Journal/ISOAbbreviation")
            or node.findtext(".//Article/Journal/Title")
            or ""
        ).strip()
        pub_date_node = node.find(".//Article/Journal/JournalIssue/PubDate")
        year_text = None
        month_text = ""
        day_text = ""
        if pub_date_node is not None:
            year_text = pub_date_node.findtext("Year") or pub_date_node.findtext("MedlineDate")
            month_text = (pub_date_node.findtext("Month") or "").strip()
            day_text = (pub_date_node.findtext("Day") or "").strip()
        year = _extract_year(year_text)
        pub_date = "-".join(part for part in (str(year) if year else "", month_text, day_text) if part)
        doi = ""
        pmcid = ""
        for aid in node.findall(".//PubmedData/ArticleIdList/ArticleId"):
            kind = aid.attrib.get("IdType")
            val = (aid.text or "").strip()
            if kind == "doi" and val:
                doi = val
            elif kind == "pmc" and val:
                pmcid = val
        if is_excluded_article(pub_types, title, abstract):
            continue
        articles.append(
            PubMedArticle(
                pmid=pmid,
                title=title.rstrip("."),
                abstract=abstract,
                journal=journal,
                publication_year=year,
                publication_date=pub_date,
                publication_types=pub_types,
                doi=doi,
                pmcid=pmcid,
                provider="ncbi",
            )
        )
    return articles


def parse_europepmc_json(payload: dict) -> list[PubMedArticle]:
    """Phân tích JSON từ Europe PMC REST API sang danh sách PubMedArticle."""
    articles = []
    for item in payload.get("resultList", {}).get("result", []):
        pmid = str(item.get("pmid") or "").strip()
        pmcid = str(item.get("pmcid") or "").strip()
        ident = pmid or pmcid or str(item.get("id") or "").strip()
        title = _strip_tags(item.get("title") or "").rstrip(".")
        abstract = _strip_tags(item.get("abstractText") or "")
        pub_types = tuple(
            str(pt).strip()
            for pt in (item.get("pubTypeList") or {}).get("pubType", [])
            if str(pt).strip()
        )
        if not ident or not title or is_excluded_article(pub_types, title, abstract):
            continue
        year = _extract_year(str(item.get("pubYear") or item.get("firstPublicationDate") or ""))
        journal = str(
            (item.get("journalInfo") or {}).get("journal", {}).get("medlineAbbreviation")
            or (item.get("journalInfo") or {}).get("journal", {}).get("title")
            or item.get("journalTitle")
            or ""
        ).strip()
        articles.append(
            PubMedArticle(
                pmid=pmid or ident,
                title=title,
                abstract=abstract,
                journal=journal,
                publication_year=year,
                publication_date=str(item.get("firstPublicationDate") or year or ""),
                publication_types=pub_types,
                doi=str(item.get("doi") or "").strip(),
                pmcid=pmcid,
                provider="europepmc",
            )
        )
    return articles


def _split_abstract_pieces(text: str, max_words: int = 220) -> list[str]:
    """Chia abstract dài thành các đoạn dưới ngưỡng token của E5/NLI mà vẫn giữ nguyên ngữ cảnh."""
    words = text.split()
    if len(words) <= max_words:
        return [text.strip()]
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    pieces = []
    current = []
    current_words = 0
    for sentence in sentences:
        w_count = len(sentence.split())
        if w_count > max_words:
            if current:
                pieces.append(" ".join(current))
                current = []
                current_words = 0
            s_words = sentence.split()
            for idx in range(0, len(s_words), max_words):
                pieces.append(" ".join(s_words[idx : idx + max_words]))
        elif current and current_words + w_count > max_words:
            pieces.append(" ".join(current))
            current = [sentence]
            current_words = w_count
        else:
            current.append(sentence)
            current_words += w_count
    if current:
        pieces.append(" ".join(current))
    return [piece for piece in pieces if piece.strip()]


def article_to_documents(article: PubMedArticle, max_words_per_chunk: int = 220) -> list[DentalDocument]:
    """Chuyển một PubMedArticle thành danh sách DentalDocument tương thích VerificationAgent & evidence_review."""
    tier, _ = classify_priority(article.publication_types, article.title)
    tier_label = _PRIORITY_LABELS.get(tier, "PubMed Article")
    venue = f"{article.journal} ({article.publication_year})" if article.journal and article.publication_year else (
        article.journal or (str(article.publication_year) if article.publication_year else "PubMed")
    )
    heading_path = [tier_label, venue, "Abstract"]
    prefix = f"{article.title}\n{' > '.join(heading_path)}\n"
    if article.pmid.isdigit():
        source_url = f"https://pubmed.ncbi.nlm.nih.gov/{article.pmid}/"
        document_id = f"PMID-{article.pmid}"
    else:
        source_url = f"https://europepmc.org/article/MED/{article.pmid}"
        document_id = f"PUBMED-{re.sub(r'[^A-Za-z0-9._-]', '_', article.pmid)}"

    pieces = _split_abstract_pieces(article.abstract, max_words=max_words_per_chunk)
    documents = []
    for index, piece in enumerate(pieces, 1):
        chunk_id = f"pubmed-{document_id.lower()}" if len(pieces) == 1 else f"pubmed-{document_id.lower()}-p{index}"
        metadata = {
            "warehouse": "public",
            "source_type": "public",
            "source": "pubmed",
            "source_name": "PubMed",
            "source_url": source_url,
            "document_id": document_id,
            "chunk_id": chunk_id,
            "heading_path": heading_path,
            "language": "en",
            "pmid": article.pmid,
            "pmcid": article.pmcid or None,
            "doi": article.doi or None,
            "journal": article.journal or None,
            "publication_year": article.publication_year,
            "publication_date": article.publication_date or None,
            "publication_types": list(article.publication_types),
            "priority_tier": tier,
            "priority_score": round(score_article_priority(article), 3),
            "provider": article.provider,
            "retrieval_tier": "pubmed_live",
            "full_abstract": article.abstract,
        }
        documents.append(
            DentalDocument(
                id=chunk_id,
                title=article.title,
                content=prefix + piece,
                category="pubmed",
                score=0.0,
                metadata=metadata,
            )
        )
    return documents


class PubMedLiveSearcher:
    """Client tìm PubMed trực tuyến lúc hỏi (NCBI E-utilities chính thức + fallback Europe PMC)."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 4.0,
        max_candidates: int = 10,
        recent_years: int = 10,
        use_europepmc_fallback: bool = True,
        query_translator=None,
        api_key: str | None = None,
        email: str | None = None,
        http_get=None,
    ):
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds phải dương")
        if max_candidates < 1:
            raise ValueError("max_candidates phải >= 1")
        self.timeout_seconds = float(timeout_seconds)
        self.max_candidates = int(max_candidates)
        self.recent_years = int(recent_years)
        self.use_europepmc_fallback = bool(use_europepmc_fallback)
        self.query_translator = query_translator
        self.api_key = api_key
        self.email = email
        self._http_get = http_get or _default_http_get
        self._last_ncbi_call = 0.0
        self.last_trace: dict | None = None

    def to_english_query(self, query: str) -> str:
        """Dịch câu hỏi tiếng Việt sang tiếng Anh (nếu có translator) và giữ nguyên câu tiếng Anh."""
        cleaned = " ".join((query or "").split())
        if not cleaned:
            return ""
        if not has_vietnamese(cleaned):
            return cleaned
        fn = _resolve_translator(self.query_translator)
        if fn is None:
            return cleaned
        try:
            words = cleaned.split()
            short_query = " ".join(words[:60])
            result = fn(short_query)
            if isinstance(result, tuple):
                result = result[0]
            if isinstance(result, list):
                result = next((item for item in result if isinstance(item, str) and not has_vietnamese(item)), "")
            elif isinstance(result, dict):
                result = (
                    next((item.get("text") for item in result.get("queries", []) if item.get("language") == "en"), None)
                    or result.get("en")
                    or result.get("english")
                    or result.get("translated")
                    or ""
                )
            translated = " ".join(str(result or "").split())
            if not translated:
                return cleaned
            # Khôi phục chữ viết tắt y khoa (MIH, SDF...) nếu NLLB vô tình bỏ sót khi dịch.
            lower_translated = translated.lower()
            missing = [tok for tok in _extract_preserved_tokens(short_query) if tok.lower() not in lower_translated]
            return f"{translated} {' '.join(missing)}".strip() if missing else translated
        except Exception as exc:
            logger.warning("Không dịch được truy vấn sang tiếng Anh cho PubMed: %s", exc)
            return cleaned

    def _ncbi_params(self, extra: dict) -> dict:
        params = dict(extra)
        if self.api_key:
            params["api_key"] = self.api_key
        if self.email:
            params["email"] = self.email
        params["tool"] = "dental_multi_agent"
        return params

    def _ncbi_get(self, url: str, timeout: float) -> bytes:
        """Giữ nhịp gọi NCBI <= ~3 req/s khi không có api_key và thử lại 1 lần nếu gặp HTTP 429."""
        if self._http_get is _default_http_get and not self.api_key:
            elapsed = time.monotonic() - self._last_ncbi_call
            gap = 0.36 - elapsed
            if gap > 0 and timeout > gap + 0.3:
                time.sleep(gap)
        try:
            self._last_ncbi_call = time.monotonic()
            return self._http_get(url, max(0.1, timeout))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and timeout > 1.2:
                backoff = min(0.9, max(0.35, timeout * 0.25))
                time.sleep(backoff)
                self._last_ncbi_call = time.monotonic()
                return self._http_get(url, max(0.1, timeout - backoff))
            raise

    def _esearch(self, term: str, *, retmax: int, sort: str, timeout: float) -> list[str]:
        url = f"{NCBI_ESEARCH_URL}?{urllib.parse.urlencode(self._ncbi_params({'db': 'pubmed', 'term': term, 'retmode': 'json', 'retmax': str(retmax), 'sort': sort}))}"
        raw = self._ncbi_get(url, timeout)
        data = json.loads(raw.decode("utf-8"))
        return [str(item).strip() for item in data.get("esearchresult", {}).get("idlist", []) if str(item).strip()]

    def _efetch(self, pmids: list[str], *, timeout: float) -> list[PubMedArticle]:
        if not pmids:
            return []
        url = f"{NCBI_EFETCH_URL}?{urllib.parse.urlencode(self._ncbi_params({'db': 'pubmed', 'id': ','.join(pmids), 'retmode': 'xml'}))}"
        raw = self._ncbi_get(url, timeout)
        return parse_ncbi_efetch_xml(raw)

    def _search_ncbi(self, english_query: str, deadline: float) -> list[PubMedArticle]:
        terms = clean_search_terms(english_query, max_terms=6)
        if not terms:
            return []
        natural_clause = " ".join(terms)
        current_year = datetime.now(timezone.utc).year
        min_year = max(1990, current_year - self.recent_years)
        date_clause = f'("{min_year}/01/01"[Date - Publication] : "{current_year + 1}/12/31"[Date - Publication])'

        collected_ids: list[str] = []
        seen: set[str] = set()

        def _add(ids: list[str]) -> None:
            for pmid in ids:
                if pmid not in seen:
                    seen.add(pmid)
                    collected_ids.append(pmid)

        # Ưu tiên 1: Guideline / Systematic Review / Review gần đây trong phạm vi Nha khoa / RHM trên người.
        human_clause = 'NOT ("Animals"[MeSH Terms] NOT "Humans"[MeSH Terms])'
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            raise TimeoutError("Hết thời gian chờ PubMed trước esearch")
        priority_term = f"({natural_clause}) AND {_DENTAL_SCOPE_CLAUSE} AND {_HIGH_EVIDENCE_CLAUSE} {human_clause} AND {date_clause} AND hasabstract[text]"
        _add(self._esearch(priority_term, retmax=self.max_candidates, sort="relevance", timeout=rem))

        # Ưu tiên 2: Mở rộng ngoài Review/Guideline hoặc rút gọn từ khóa nhưng vẫn giữ ngữ cảnh Nha khoa trên người.
        if len(collected_ids) < min(3, self.max_candidates):
            rem = deadline - time.monotonic()
            if rem > 0.6:
                broad_clause = " ".join(terms[:3]) if not collected_ids and len(terms) > 3 else natural_clause
                broad_term = f"({broad_clause}) AND {_DENTAL_SCOPE_CLAUSE} {human_clause} AND hasabstract[text]"
                _add(self._esearch(broad_term, retmax=self.max_candidates, sort="relevance", timeout=rem))

        # Ưu tiên 3: Chỉ bỏ bộ lọc Nha khoa nếu cả hai bước trên đều không ra kết quả (vẫn loại nghiên cứu thuần động vật).
        if not collected_ids:
            rem = deadline - time.monotonic()
            if rem > 0.6:
                fallback_clause = " ".join(terms[:3]) if len(terms) > 3 else natural_clause
                _add(self._esearch(f"({fallback_clause}) {human_clause} AND hasabstract[text]", retmax=self.max_candidates, sort="relevance", timeout=rem))

        if not collected_ids:
            return []
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            raise TimeoutError("Hết thời gian chờ PubMed trước efetch")
        return self._efetch(collected_ids[: self.max_candidates], timeout=rem)

    def _search_europepmc(self, english_query: str, deadline: float) -> list[PubMedArticle]:
        terms = clean_search_terms(english_query)
        if not terms:
            return []
        rem = deadline - time.monotonic()
        if rem <= 0.05:
            raise TimeoutError("Hết thời gian chờ Europe PMC")
        query_expr = f"({' AND '.join(terms)}) AND SRC:MED AND HAS_ABSTRACT:y"
        url = f"{EUROPEPMC_SEARCH_URL}?{urllib.parse.urlencode({'query': query_expr, 'format': 'json', 'resultType': 'core', 'pageSize': str(self.max_candidates)})}"
        raw = self._http_get(url, rem)
        return parse_europepmc_json(json.loads(raw.decode("utf-8")))

    def search_articles(self, query: str, *, limit: int | None = None) -> list[PubMedArticle]:
        """Tìm bài PubMed theo câu hỏi, ưu tiên Review/Systematic Review/Clinical Guideline mới, an toàn timeout."""
        start = time.perf_counter()
        english_query = self.to_english_query(query)
        translation_ms = round((time.perf_counter() - start) * 1000.0, 2)
        http_start = time.perf_counter()
        deadline = time.monotonic() + self.timeout_seconds
        trace = {
            "raw_query": query,
            "english_query": english_query,
            "translation_ms": translation_ms,
            "providers_tried": [],
            "errors": [],
            "timed_out": False,
            "returned_articles": 0,
            "elapsed_ms": 0.0,
        }
        if not english_query or not clean_search_terms(english_query):
            self.last_trace = trace
            return []

        articles: list[PubMedArticle] = []
        ncbi_deadline = (
            min(deadline, time.monotonic() + max(1.0, self.timeout_seconds * 0.72))
            if (self.use_europepmc_fallback and self.timeout_seconds >= 3.0)
            else deadline
        )
        try:
            trace["providers_tried"].append("ncbi")
            articles = self._search_ncbi(english_query, ncbi_deadline)
        except (TimeoutError, urllib.error.URLError, OSError, ET.ParseError, ValueError) as exc:
            trace["errors"].append(f"ncbi: {type(exc).__name__}: {exc}")
            trace["timed_out"] = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
            logger.warning("PubMed NCBI live search lỗi/timeout: %s", exc)

        if not articles and self.use_europepmc_fallback and (deadline - time.monotonic()) > 0.5:
            try:
                trace["providers_tried"].append("europepmc")
                articles = self._search_europepmc(english_query, deadline)
            except (TimeoutError, urllib.error.URLError, OSError, ValueError) as exc:
                trace["errors"].append(f"europepmc: {type(exc).__name__}: {exc}")
                if isinstance(exc, TimeoutError) or "timed out" in str(exc).lower():
                    trace["timed_out"] = True
                logger.warning("Europe PMC fallback lỗi/timeout: %s", exc)

        ranked = sorted(articles, key=score_article_priority, reverse=True)
        capped = ranked[: (limit or self.max_candidates)]
        trace["returned_articles"] = len(capped)
        trace["http_elapsed_ms"] = round((time.perf_counter() - http_start) * 1000.0, 2)
        trace["elapsed_ms"] = round((time.perf_counter() - start) * 1000.0, 2)
        self.last_trace = trace
        return capped

    def search_documents(self, query: str, *, limit: int | None = None) -> list[DentalDocument]:
        """Tìm PubMed và trả về danh sách DentalDocument đã gắn metadata chuẩn để kiểm chứng."""
        articles = self.search_articles(query, limit=limit)
        docs = []
        for article in articles:
            docs.extend(article_to_documents(article))
        return docs
