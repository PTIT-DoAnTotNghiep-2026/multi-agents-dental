"""Deterministic multi-aspect & comparative sub-query decomposition for broad Vietnamese dental queries."""
from __future__ import annotations

import re

# Non-overlapping clinical aspect axes. Closely coupled clinical sections (e.g., chỉ định + chống chỉ định,
# triệu chứng + chẩn đoán) intentionally share one axis so narrow single-section queries are never over-split.
_ASPECT_SPECS: tuple[tuple[str, str, str], ...] = (
    (
        "definition",
        r"\b(?:là\s+gì|định\s+nghĩa|khái\s+niệm|bản\s+chất(?:\s+của)?)\b",
        "{topic} là gì định nghĩa",
    ),
    (
        "cause",
        r"\b(?:nguyên\s+nhân|cơ\s+chế(?:\s+bệnh\s+sinh)?|tác\s+nhân|yếu\s+tố\s+nguy\s+cơ|tại\s+sao(?:\s+lại)?\s+bị|vì\s+sao\s+bị)\b",
        "Nguyên nhân {topic}",
    ),
    (
        "classification",
        r"\b(?:phân\s+loại|các\s+loại|các\s+thể|giai\s+đoạn|mức\s+độ)\b",
        "Phân loại {topic}",
    ),
    (
        "symptoms",
        r"\b(?:triệu\s+chứng|dấu\s+hiệu(?:\s+nhận\s+biết)?|biểu\s+hiện|chẩn\s+đoán(?:\s+xác\s+định|\s+phân\s+biệt)?|lâm\s+sàng)\b",
        "Triệu chứng chẩn đoán {topic}",
    ),
    (
        "indication",
        r"\b(?:chống\s+chỉ\s+định|chỉ\s+định)\b",
        "Chỉ định và chống chỉ định {topic}",
    ),
    (
        "complication",
        r"\b(?:biến\s+chứng|tiên\s+lượng|tiến\s+triển|hậu\s+quả|nguy\s+hiểm(?:\s+không|\s+như\s+thế\s+nào)?)\b",
        "Biến chứng tiến triển {topic}",
    ),
    (
        "treatment",
        r"\b(?:(?:hướng|cách|phương\s+pháp|phác\s+đồ|nguyên\s+tắc)\s+)?(?:điều\s+trị|xử\s+trí|chữa\s+trị|chữa)\b",
        "Điều trị xử trí {topic}",
    ),
    (
        "care",
        r"\b(?:(?:cách\s+)?chăm\s+sóc(?:\s+sau(?:\s+nhổ|\s+phẫu\s+thuật|\s+khi\s+\S+)?)?|lưu\s+ý\s+sau|kiêng\s+(?:gì|ăn)|vệ\s+sinh\s+sau)\b",
        "Chăm sóc {topic}",
    ),
    (
        "prevention",
        r"\b(?:(?:cách\s+)?(?:phòng\s+ngừa|dự\s+phòng|phòng\s+tránh|phòng\s+bệnh|ngăn\s+ngừa))\b",
        "Phòng ngừa dự phòng {topic}",
    ),
)

_COMPILED_ASPECTS = tuple((key, re.compile(pat, re.IGNORECASE), tpl) for key, pat, tpl in _ASPECT_SPECS)

_COMPARE_RE = re.compile(
    r"^(?:hãy\s+|xin\s+|cho\s+(?:tôi|mình|em)\s+(?:hỏi|biết)\s+)?"
    r"(?P<verb>so\s+sánh|phân\s+biệt|(?:sự\s+)?khác\s+(?:nhau|biệt)\s+giữa)\s+"
    r"(?P<body>.+?)"
    r"(?:\s+(?:như\s+thế\s+nào|thế\s+nào|ra\s+sao|là\s+gì|có\s+gì\s+khác(?:\s+nhau)?|ở\s+điểm\s+nào))?[\?\.\!\s]*$",
    re.IGNORECASE,
)

_COMPARE_SHARED_ASPECT_RE = re.compile(
    r"^(?P<prefix>(?:cách\s+)?điều\s+trị|triệu\s+chứng|dấu\s+hiệu|nguyên\s+nhân|chẩn\s+đoán|phòng\s+ngừa|chỉ\s+định)\s+(?:của\s+)?(?P<rest>.+)$",
    re.IGNORECASE,
)

_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:hãy|xin|vui\s+lòng|cho\s+(?:tôi|mình|em)\s+(?:hỏi|biết)|giải\s+thích|trình\s+bày|nêu|mô\s+tả|tư\s+vấn|tìm\s+hiểu|"
    r"cách|hướng\s+dẫn|biện\s+pháp|phương\s+pháp|các|những|nên|cần)(?:\s+về)?(?:\s+|$))+",
    re.IGNORECASE,
)

_TRAILING_FILLER_RE = re.compile(
    r"(?:(?:^|\s+)(?:có\s+những|có\s+các|có|gồm(?:\s+những)?|bao\s+gồm|với|là\s+gì|là|như\s+thế\s+nào|thế\s+nào|ra\s+sao|nào|gì|không|nhé|ạ|vậy|thì|cần|nên|được|hiệu\s+quả|tốt\s+nhất))+$",
    re.IGNORECASE,
)

_POST_TOPIC_PREFIX_RE = re.compile(r"^(?:của|cho|về|ở\s+người|ở\s+bệnh\s+nhân|đối\s+với|khi\s+bị|khi)\s+", re.IGNORECASE)

_PROCEDURE_TOPIC_RE = re.compile(
    r"^(?:nhổ|phẫu\s+thuật|cắm|cấy|bọc|trám|hàn|lấy\s+tủy|điều\s+trị|niềng|chỉnh\s+nha|tẩy\s+trắng|cạo\s+vôi|lấy\s+cao)\b",
    re.IGNORECASE,
)

_PURE_ASPECT_ENTITY_RE = re.compile(
    r"^(?:nguyên\s+nhân|triệu\s+chứng|dấu\s+hiệu|biểu\s+hiện|chẩn\s+đoán|điều\s+trị|xử\s+trí|phòng\s+ngừa|dự\s+phòng|biến\s+chứng|chăm\s+sóc|chỉ\s+định|chống\s+chỉ\s+định|lâm\s+sàng|cận\s+lâm\s+sàng)$",
    re.IGNORECASE,
)

_STOP_TOPICS = frozenset({
    "bệnh", "răng", "miệng", "răng miệng", "nha khoa", "là gì", "thế nào",
    "như thế nào", "ra sao", "bệnh lý", "tình trạng", "vấn đề", "nó", "cái này", "thứ này",
    "cách", "hướng dẫn", "cách hướng dẫn", "biện pháp", "phương pháp", "hiệu quả",
})

_ASPECT_PRIORITY = (
    "treatment",
    "symptoms",
    "cause",
    "complication",
    "prevention",
    "care",
    "indication",
    "classification",
    "definition",
)


def _clean_topic(text: str) -> str:
    cleaned = re.sub(r"[\?\.\!,;:()\"']+", " ", text or "")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _LEADING_FILLER_RE.sub("", cleaned).strip()
        cleaned = _POST_TOPIC_PREFIX_RE.sub("", cleaned).strip()
        cleaned = _TRAILING_FILLER_RE.sub("", cleaned).strip()
    return cleaned


def _valid_topic(topic: str) -> bool:
    if not topic or len(topic) < 4 or len(topic) > 90:
        return False
    low = topic.casefold()
    if low in _STOP_TOPICS or _PURE_ASPECT_ENTITY_RE.fullmatch(low):
        return False
    # Require either >= 2 words or a known multi-character clinical single word (e.g. implant, veneer, fluor).
    words = topic.split()
    return len(words) >= 2 or len(topic) >= 5


def _try_split_comparison(raw: str, max_subqueries: int) -> list[str] | None:
    match = _COMPARE_RE.match(raw)
    if not match:
        return None
    body = match.group("body").strip()
    body = re.sub(r"^giữa\s+", "", body, flags=re.IGNORECASE).strip()

    shared_prefix = ""
    pref_match = _COMPARE_SHARED_ASPECT_RE.match(body)
    if pref_match:
        shared_prefix = pref_match.group("prefix").strip()
        body = pref_match.group("rest").strip()

    parts = re.split(r"\s*(?:,|;|\bvà\b|\bvới\b|\bhay\b)\s*", body, flags=re.IGNORECASE)
    entities: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = _clean_topic(part)
        if not _valid_topic(cleaned) or len(cleaned) > 65:
            return None
        key = cleaned.casefold()
        if key not in seen:
            seen.add(key)
            entities.append(cleaned)

    if len(entities) < 2 or len(entities) > max_subqueries:
        return None

    return [f"{shared_prefix} {e}".strip() if shared_prefix else e for e in entities]


def split_broad_subqueries_with_topics(query: str, *, max_subqueries: int = 3) -> list[tuple[str, str]]:
    """Split a broad Vietnamese dental query into (subquery, core_topic) pairs.

    Returns ``[(query.strip(), "")]`` for narrow, single-aspect, or multi-line queries.
    """
    raw = (query or "").strip()
    if not raw:
        return []
    if max_subqueries <= 1 or len(raw) < 18 or "\n" in raw:
        return [(raw, "")]

    # 1) Comparative / differential questions: "So sánh A, B và C" / "Phân biệt A và B".
    comp = _try_split_comparison(raw, max_subqueries)
    if comp:
        # Extract the entity itself as topic for heading alignment.
        out = []
        for sq in comp:
            m = _COMPARE_SHARED_ASPECT_RE.match(sq)
            topic = m.group("rest").strip() if m else sq
            out.append((sq, topic))
        return out

    # 2) Single-topic multi-aspect questions: detect distinct clinical axes.
    matches: list[tuple[int, int, str, str]] = []
    for key, regex, tpl in _COMPILED_ASPECTS:
        m = regex.search(raw)
        if m:
            matches.append((m.start(), m.end(), key, tpl))

    if len(matches) < 2:
        return [(raw, "")]

    matches.sort(key=lambda item: item[0])

    # Guard: "là gì" used as a question ending after another aspect (e.g. "nguyên nhân là gì",
    # "triệu chứng sâu răng là gì") is NOT a standalone definition request.
    other_aspect_before = [m for m in matches if m[2] != "definition"]
    filtered: list[tuple[int, int, str, str]] = []
    for start, end, key, tpl in matches:
        if key == "definition":
            matched_text = raw[start:end].casefold().strip()
            if matched_text == "là gì" and any(o[0] < start for o in other_aspect_before):
                continue
        filtered.append((start, end, key, tpl))

    if len(filtered) < 2:
        return [(raw, "")]

    # Extract core dental topic from either prefix before earliest aspect or suffix after last aspect.
    first_start = filtered[0][0]
    last_end = max(m[1] for m in filtered)
    prefix_topic = _clean_topic(raw[:first_start])
    suffix_topic = _clean_topic(raw[last_end:])

    from src.agents.question_context import extract_dental_topic

    prefix_valid = _valid_topic(prefix_topic)
    suffix_valid = _valid_topic(suffix_topic)
    if prefix_valid and suffix_valid:
        if extract_dental_topic(suffix_topic) and not extract_dental_topic(prefix_topic):
            topic = suffix_topic
        else:
            topic = prefix_topic
    elif prefix_valid:
        topic = prefix_topic
    elif suffix_valid:
        topic = suffix_topic
    else:
        return [(raw, "")]

    # Compress to <= max_subqueries while preserving clinical coverage.
    aspect_keys = [m[2] for m in filtered]
    tpl_map = {key: tpl for key, _, tpl in _COMPILED_ASPECTS}

    merged_def_symptoms = False
    if len(aspect_keys) > max_subqueries and "definition" in aspect_keys and "symptoms" in aspect_keys:
        aspect_keys = [k for k in aspect_keys if k != "definition"]
        merged_def_symptoms = True

    if len(aspect_keys) > max_subqueries:
        priority_rank = {k: idx for idx, k in enumerate(_ASPECT_PRIORITY)}
        kept = set(sorted(aspect_keys, key=lambda k: priority_rank.get(k, 99))[:max_subqueries])
        aspect_keys = [k for k in aspect_keys if k in kept]

    has_after_cue = bool(re.search(r"\bsau\b", raw, flags=re.IGNORECASE)) or bool(_PROCEDURE_TOPIC_RE.search(topic))

    subqueries: list[tuple[str, str]] = []
    seen_sq: set[str] = set()
    for key in aspect_keys:
        if key == "symptoms" and merged_def_symptoms:
            sq = f"{topic} là gì triệu chứng chẩn đoán"
        elif key == "care":
            sq = f"Chăm sóc sau {topic}" if has_after_cue else f"Chăm sóc {topic}"
        else:
            sq = tpl_map[key].format(topic=topic)
        sq = re.sub(r"\s+", " ", sq).strip()
        if sq.casefold() not in seen_sq:
            seen_sq.add(sq.casefold())
            subqueries.append((sq, topic))

    return subqueries if len(subqueries) >= 2 else [(raw, "")]


def split_broad_subqueries(query: str, *, max_subqueries: int = 3) -> list[str]:
    """Split a broad multi-aspect or comparative Vietnamese dental query into 2-3 focused sub-queries.

    Returns ``[query.strip()]`` unchanged for narrow, single-aspect, or multi-line queries so
    standard retrieval incurs zero extra latency or recall regression.
    """
    return [sq for sq, _ in split_broad_subqueries_with_topics(query, max_subqueries=max_subqueries)]


_BYT_HEADING_RE = re.compile(r"\b\d+\.\s+([^>\n]{3,120}?)\s*>")


def heading_alignment_bonus(doc, topic_variants: list[str]) -> float:
    """Return a small ranking bonus when a chunk's section heading or Line-1 title matches the requested clinical topic.

    Used strictly as a post-filter ordering tie-breaker favoring higher title-coverage matches so
    documents whose chapter/section heading directly matches the requested topic rank ahead of
    tangential or narrower sub-topic hits. Never alters raw rerank logits.
    """
    if not topic_variants:
        return 0.0
    content = doc.content or ""
    m = _BYT_HEADING_RE.search(content)
    if m:
        headings = [m.group(1).casefold().strip()]
    else:
        first_line = next((ln.strip() for ln in content.splitlines() if ln.strip()), "")
        headings = [h for h in (first_line.casefold().strip(), (doc.title or "").casefold().strip()) if h]
    if not headings:
        return 0.0
    best = 0.0
    for heading in headings:
        for variant in topic_variants:
            v = (variant or "").casefold().strip()
            if len(v) < 4:
                continue
            if re.search(rf"(?<!\w){re.escape(v)}(?!\w)", heading):
                coverage = min(1.0, len(v) / max(len(heading), 1))
                best = max(best, 1.0 + coverage)
    return best


def merge_round_robin(
    branch_lists: list[list],
    top_k: int,
    *,
    max_web_articles: int | None = None,
) -> list:
    """Select diverse top-k unique documents across sub-query ranked lists (round-robin pass 0, then best score)."""
    selected: list = []
    deferred_web: list = []
    seen_ids: set[str] = set()
    web_count = 0

    def _try_add(doc) -> bool:
        nonlocal web_count
        if doc.id in seen_ids:
            return False
        seen_ids.add(doc.id)
        is_web = doc.metadata.get("source") == "bvrhm"
        if is_web and max_web_articles is not None and web_count >= max_web_articles:
            deferred_web.append(doc)
            return False
        if is_web:
            web_count += 1
        selected.append(doc)
        return True

    # Pass 0: pick the highest-ranked eligible unique chunk from each sub-query branch first.
    for docs in branch_lists:
        if len(selected) >= top_k:
            break
        for doc in docs:
            if _try_add(doc):
                break

    # Remaining slots: fill by highest score across all branches (still respecting max_web_articles).
    if len(selected) < top_k:
        remaining = [doc for docs in branch_lists for doc in docs if doc.id not in seen_ids]
        remaining.sort(key=lambda d: (-d.score, d.id))
        for doc in remaining:
            if len(selected) >= top_k:
                break
            _try_add(doc)

    # Final fallback if non-web pool was smaller than top_k.
    if len(selected) < top_k and deferred_web:
        deferred_web.sort(key=lambda d: (-d.score, d.id))
        selected.extend(deferred_web[: top_k - len(selected)])

    return selected[:top_k]
