"""Làm rõ câu nối ngắn từ câu hỏi của người dùng, giữ nguyên đầu vào gốc."""
from copy import deepcopy
import re
import unicodedata

from src.agents.definition_drafting import definition_subject


def plain(text):
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c))).strip().rstrip("?!. ")


ASPECTS = {
    "treatment": ("Điều trị {topic} như thế nào?", {"chua the nao", "chua nhu the nao", "dieu tri the nao", "dieu tri ra sao", "dieu tri nhu the nao", "chua ra sao", "xu tri the nao", "xu tri ra sao"}),
    "cause": ("Nguyên nhân {topic} là gì?", {"nguyen nhan la gi", "nguyen nhan do dau", "tai sao lai bi", "vi sao bi", "do dau ma bi"}),
    "symptoms": ("Triệu chứng {topic} là gì?", {"trieu chung la gi", "bieu hien the nao", "bieu hien ra sao", "co bieu hien gi", "dau hieu la gi", "dau hieu nhan biet la gi"}),
    "diagnosis": ("Chẩn đoán {topic} như thế nào?", {"chan doan the nao", "chan doan nhu the nao", "chan doan ra sao"}),
    "prevention": ("Phòng ngừa {topic} như thế nào?", {"phong ngua the nao", "phong ngua nhu the nao", "phong tranh the nao", "ngan ngua ra sao", "phong benh the nao"}),
    "complication": ("Biến chứng của {topic} là gì?", {"bien chung la gi", "bien chung gi", "co bien chung gi", "co nguy hiem khong", "nguy hiem khong", "hau qua la gi"}),
    "contraindication": ("Chống chỉ định của {topic} là gì?", {"chong chi dinh la gi", "chong chi dinh", "ai khong nen lam", "doi tuong nao khong duoc lam"}),
    "indication": ("Chỉ định của {topic} là gì?", {"chi dinh cho ai", "dung cho ai", "chi dinh la gi"}),
    "care": ("Chăm sóc sau {topic} như thế nào?", {"cham soc the nao", "cham soc ra sao", "cham soc sau do the nao", "can kieng gi", "kieng gi", "luu y gi"}),
    "classification": ("Phân loại {topic} gồm những loại nào?", {"phan loai the nao", "co may loai", "co nhung loai nao", "gom nhung loai nao", "cac loai nao"}),
    "duration": ("Thời gian điều trị hoặc hồi phục {topic} mất bao lâu?", {"mat bao lau", "bao lau thi khoi", "bao lau thi lanh", "thoi gian bao lau"}),
}

_DENTAL_TOPIC_PATTERNS = (
    r"viêm\s+(?:tủy(?:\s+răng)?(?:\s+(?:sữa|có\s+hồi\s+phục|không\s+hồi\s+phục))?|quanh\s+(?:cuống|chóp)(?:\s+răng)?|quanh\s+răng(?:\s+tiến\s+triển\s+chậm)?|nha\s+chu|lợi(?:\s+loét\s+hoại\s+tử\s+cấp)?|nướu|quanh\s+implant|tuyến\s+dưới\s+hàm)",
    r"sâu\s+răng(?:\s+(?:sữa|ở\s+trẻ\s+em|trẻ\s+em|sớm))?",
    r"(?:phẫu\s+thuật\s+)?nhổ\s+răng\s+(?:khôn|số\s*8)(?:\s+hàm\s+(?:dưới|trên))?(?:\s+mọc\s+lệch)?",
    r"răng\s+(?:khôn|số\s*8)(?:\s+hàm\s+(?:dưới|trên))?(?:\s+mọc\s+lệch)?",
    r"cấy\s+ghép\s+implant|trồng\s+răng\s+implant|implant\s+nha\s+khoa|implant",
    r"gây\s+tê(?:\s+(?:nha\s+khoa|nhổ\s+răng|dây\s+chằng|tại\s+chỗ|vùng))?|nhổ\s+răng(?:\s+(?:vĩnh\s+viễn|sữa|thường))?",
    r"niềng\s+răng(?:\s+(?:mắc\s+cài|trong\s+suốt))?|chỉnh\s+nha",
    r"máng\s+nhai(?:\s+thư\s+giãn)?|rối\s+loạn\s+khớp\s+thái\s+dương\s+hàm",
    r"tẩy\s+trắng\s+răng(?:\s+(?:bằng\s+máng|tại\s+nhà|tại\s+ghế))?",
    r"bọc\s+răng\s+sứ|mặt\s+dán\s+sứ\s+veneer|veneer|endocrown",
    r"hàm\s+giả\s+tháo\s+lắp(?:\s+(?:nền\s+nhựa|khung\s+kim\s+loại|nhựa\s+dẻo))?|cầu\s+răng\s+cố\s+định",
    r"điều\s+trị\s+nội\s+nha|chữa\s+tủy|lấy\s+tủy|trám\s+bít\s+ống\s+tủy|hàn\s+răng(?:\s+không\s+sang\s+chấn)?(?:\s+bằng\s+(?:gic|composite))?|trám\s+răng(?:\s+không\s+sang\s+chấn)?(?:\s+bằng\s+(?:gic|composite))?",
    r"áp\s+xe\s+(?:vùng\s+má|vùng\s+dưới\s+hàm|răng|quanh\s+chóp)|nang\s+thân\s+răng",
    r"lấy\s+cao\s+răng|cạo\s+vôi\s+răng|tụt\s+(?:lợi|nướu)|nhiệt\s+miệng|loét\s+áp-tơ|ê\s+buốt\s+răng|mòn\s+cổ\s+răng|sai\s+khớp\s+cắn(?:\s+loại\s+[iI]+)?|cắn\s+hở",
)

_DENTAL_TOPIC_RE = re.compile("|".join(_DENTAL_TOPIC_PATTERNS), re.IGNORECASE)

_FOLLOWUP_ANAPHORA_RE = re.compile(
    r"(?:^|\b)(?:nó|cái\s+này|cái\s+đó|thứ\s+này|thứ\s+đó|bệnh\s+này|bệnh\s+đó|"
    r"tình\s+trạng\s+(?:này|đó|trên)|vấn\s+đề\s+(?:này|đó|trên)|"
    r"triệu\s+chứng\s+(?:này|đó|trên)|biểu\s+hiện\s+(?:này|đó|trên)|dấu\s+hiệu\s+(?:này|đó|trên)|"
    r"cách\s+(?:này|đó|trên|đầu\s+tiên|thứ\s+\w+)|phương\s+pháp\s+(?:này|đó|trên|đầu\s+tiên|thứ\s+\w+)|"
    r"loại\s+(?:này|đó|trên|đầu\s+tiên|thứ\s+\w+)|vật\s+liệu\s+(?:này|đó|trên|vừa\s+\w+)|"
    r"thể\s+(?:này|đó|đầu\s+tiên|thứ\s+\w+)|"
    r"kỹ\s+thuật\s+(?:này|đó|trên)|trường\s+hợp\s+(?:này|đó)|bước\s+(?:này|đó|trên)|"
    r"vừa\s+(?:nêu|nói|nhắc|đề\s+cập|rồi)|lúc\s+nãy|ban\s+đầu|ở\s+trên|"
    r"còn\s+(?:trẻ\s+em|bà\s+bầu|phụ\s+nữ|người\s+già|biến\s+chứng|chống\s+chỉ\s+định|cách|phòng\s+ngừa|chăm\s+sóc|triệu\s+chứng|nguyên\s+nhân|điều\s+trị)|"
    r"so\s+với\s+các\s+(?:loại|phương\s+pháp|cách|kỹ\s+thuật|bệnh)\s+.{1,30}?\s+khác|"
    r"thế\s+còn|vậy\s+còn|^\s*còn(?=\s)|so\s+với\s+(?:bệnh|cách|loại|cái)\s+(?:trên|vừa|lúc\s+nãy|đầu))(?:$|\b)",
    re.IGNORECASE,
)

_HINT_BUREAUCRATIC_PREFIX_RE = re.compile(
    r"^(?:(?:tìm|tra\s+cứu|tìm\s+hiểu)\s+(?:thêm\s+)?(?:thông\s+tin|tài\s+liệu|kiến\s+thức)(?:\s+cơ\s+bản|\s+chuyên\s+môn)?(?:\s+về)?\s+|"
    r"(?:giải\s+thích|trình\s+bày|hỏi)\s+(?:khái\s+niệm|kiến\s+thức|thông\s+tin)(?:\s+về)?\s+)",
    re.IGNORECASE,
)

_FOLLOWUP_INTENT_GUARDS: tuple[tuple[str, re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        "procedure",
        re.compile(
            r"\b(?:thực hiện(?:\s+cụ\s+thể)?(?:\s+ra\s+sao|\s+như\s+thế\s+nào)?|quy\s+trình|các\s+bước|"
            r"tiến\s+hành\s+(?:ra\s+sao|như\s+thế\s+nào)|làm\s+(?:cụ\s+thể\s+)?(?:ra\s+sao|như\s+thế\s+nào))\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:thực hiện|quy\s+trình|các\s+bước|tiến\s+hành|cách\s+làm|kỹ\s+thuật\s+thực\s+hiện)\b", re.IGNORECASE),
        "và thực hiện cụ thể ra sao",
    ),
    (
        "indication_timing",
        re.compile(
            r"\b(?:áp\s+dụng\s+khi\s+nào|khi\s+nào\s+(?:áp\s+dụng|cần|nên|dùng)|chỉ\s+định(?:\s+khi\s+nào)?|trường\s+hợp\s+nào)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:áp\s+dụng|khi\s+nào|chỉ\s+định|trường\s+hợp)\b", re.IGNORECASE),
        "và áp dụng khi nào",
    ),
    (
        "contraindication",
        re.compile(r"\b(?:chống\s+chỉ\s+định|ai\s+không\s+nên|trường\s+hợp\s+không\s+được)\b", re.IGNORECASE),
        re.compile(r"\b(?:chống\s+chỉ\s+định|không\s+nên|không\s+được)\b", re.IGNORECASE),
        "và chống chỉ định là gì",
    ),
    (
        "complication",
        re.compile(r"\b(?:biến\s+chứng|tác\s+dụng\s+phụ|nguy\s+hiểm|nhược\s+điểm|rủi\s+ro)\b", re.IGNORECASE),
        re.compile(r"\b(?:biến\s+chứng|tác\s+dụng\s+phụ|nguy\s+hiểm|nhược\s+điểm|rủi\s+ro)\b", re.IGNORECASE),
        "và có biến chứng hay nhược điểm gì",
    ),
    (
        "care",
        re.compile(r"\b(?:chăm\s+sóc(?:\s+sau)?|kiêng\s+(?:gì|ăn)|lưu\s+ý\s+sau)\b", re.IGNORECASE),
        re.compile(r"\b(?:chăm\s+sóc|kiêng|lưu\s+ý)\b", re.IGNORECASE),
        "và cần chăm sóc, lưu ý gì",
    ),
)

_VN_STOPWORDS = frozenset(plain(w) for w in (
    "là", "gì", "của", "và", "với", "cho", "có", "không", "như", "thế", "nào", "ra", "sao",
    "được", "các", "những", "này", "đó", "nó", "ở", "khi", "thì", "về", "từ", "đến", "một",
    "bạn", "mình", "em", "tôi", "ạ", "nhé", "vậy", "còn", "hay", "hoặc", "bị", "làm", "cần",
    "nên", "tìm", "hiểu", "thông", "tin", "tài", "liệu", "kiến", "thức", "hỏi", "trả", "lời",
))


def extract_dental_topics(text):
    """Extract all distinct recognizable Vietnamese dental topics in appearance order."""
    seen = set()
    topics = []
    for m in _DENTAL_TOPIC_RE.finditer(text or ""):
        cand = re.sub(r"\s+", " ", m.group(0)).strip()
        key = plain(cand)
        if key and key not in seen:
            seen.add(key)
            topics.append(cand)
    return topics


def extract_dental_topic(text):
    """Extract a recognizable Vietnamese dental topic from natural conversational text."""
    m = _DENTAL_TOPIC_RE.search(text or "")
    return re.sub(r"\s+", " ", m.group(0)).strip() if m else None


_GENERIC_ASPECT_WORDS = frozenset(plain(w) for w in (
    "nhận", "biết", "chẩn", "đoán", "triệu", "chứng", "biểu", "hiện", "dấu", "hiệu", "nguyên", "nhân",
    "điều", "trị", "chữa", "phòng", "ngừa", "tránh", "biến", "chăm", "sóc", "phân", "loại", "chỉ", "định",
    "chống", "cách", "phương", "pháp", "lâm", "sàng", "bệnh", "cụ", "thể", "dùng", "sớm", "muộn", "nặng", "nhẹ",
    "tác", "dụng", "phụ", "thường", "gặp", "tình", "trạng", "vấn", "đề", "kiêng", "ăn", "uống", "gây", "ra",
    "quy", "trình", "bước", "lưu", "ý", "tai", "nhược", "ưu", "điểm", "hiệu", "quả", "khác", "nhau", "biệt",
    "thời", "gian", "bao", "lâu",
))

_SECONDARY_ASPECT_TAIL_RE = re.compile(
    r"\s+(?:và|hay|hoặc)\s+(?:biểu hiện|triệu chứng|dấu hiệu|nguyên nhân|điều trị|chữa|phòng ngừa|phòng tránh|"
    r"biến chứng|chẩn đoán|chăm sóc|phân loại|chỉ định|chống chỉ định)\b.*$",
    re.IGNORECASE,
)


def _is_valid_parsed_topic(candidate):
    if not candidate or _FOLLOWUP_ANAPHORA_RE.search(candidate):
        return False
    if extract_dental_topic(candidate):
        return True
    tokens = {t for t in re.findall(r"[a-z0-9]+", plain(candidate)) if len(t) >= 2}
    return bool(tokens - (_VN_STOPWORDS | _GENERIC_ASPECT_WORDS))


def _content_tokens(text):
    tokens = re.findall(r"[a-z0-9]+", plain(text))
    return {t for t in tokens if len(t) >= 2 and t not in _VN_STOPWORDS}


def is_contextual_followup(message, history):
    """Return True when the current message depends on prior conversation turns."""
    if not history or not (message or "").strip():
        return False
    if short_aspect(message):
        return True
    if _FOLLOWUP_ANAPHORA_RE.search(message):
        return True
    # Short message with no explicit standalone dental topic or parseable request
    if not parse_request(message)[0] and not extract_dental_topic(message) and len(message.split()) <= 16:
        return True
    return False


def resolve_followup_query(raw_question, routing_hint, history):
    """Safely promote A1's resolved_request to a standalone RAG/LLM query when raw_question is a contextual follow-up.

    Guardrails:
    - Only triggers when history is non-empty AND raw_question is genuinely contextual (pronoun/short follow-up).
    - Rejects any corrupted/hallucinated hint that shares zero content tokens with history + raw_question.
    - Rejects any hint that drops an explicit dental topic already present in raw_question.
    - Strips bureaucratic lead-ins ('Tìm thông tin về ...') so RAG receives a clean clinical query.
    """
    if not routing_hint or not isinstance(routing_hint, str):
        return None
    if not is_contextual_followup(raw_question, history):
        return None

    cleaned = re.sub(r"\s+", " ", routing_hint).strip()
    cleaned = _HINT_BUREAUCRATIC_PREFIX_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"\b(\S+(?:\s+\S+){0,2})\s+\1\b", r"\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned or len(cleaned) < 6 or len(cleaned) > 240:
        return None
    if plain(cleaned) == plain(raw_question):
        return None

    # Guardrail 1: hint must be grounded in actual history tokens (the whole point of contextual resolution).
    history_text = " ".join(t.get("content", "") for t in history if isinstance(t, dict))
    history_tokens = _content_tokens(history_text)
    hint_tokens = _content_tokens(cleaned)
    if not (hint_tokens & history_tokens):
        return None

    # Guardrail 2: preserve any explicit dental topic already named in raw_question.
    raw_topic = extract_dental_topic(raw_question)
    if raw_topic and plain(raw_topic) not in plain(cleaned):
        return None

    # Guardrail 2b: reject stale hint when raw_question introduces a new specific patient group/condition dropped by hint.
    _followup_filler = _VN_STOPWORDS | _GENERIC_ASPECT_WORDS | frozenset({
        "con", "the", "vay", "sao", "thi", "benh", "nhan", "nguoi", "truong", "hop",
        "loai", "khac", "nua", "khong", "dau", "tien", "thu", "hai", "ba", "vua",
        "noi", "neu", "nhac", "tren", "duoi", "nay", "do", "no", "khi", "sau", "truoc",
    })
    new_raw_tokens = _content_tokens(raw_question) - history_tokens - _followup_filler
    significant_new = {t for t in new_raw_tokens if len(t) >= 3}
    if (len(new_raw_tokens) >= 2 or (len(significant_new) == 1 and len(next(iter(significant_new))) >= 4)) and not (new_raw_tokens & hint_tokens):
        return None

    # Guardrail 3: preserve dropped clinical intents on multi-part follow-up questions.
    raw_intents = [(name, hint_re, restore) for name, raw_re, hint_re, restore in _FOLLOWUP_INTENT_GUARDS if raw_re.search(raw_question)]
    if len(raw_intents) >= 2:
        missing_clauses = [restore for _, hint_re, restore in raw_intents if not hint_re.search(cleaned)]
        if missing_clauses:
            has_qmark = cleaned.endswith("?") or raw_question.rstrip().endswith("?")
            stem = cleaned.rstrip("?.! ").strip()
            candidate = stem + " " + " ".join(missing_clauses) + ("?" if has_qmark else "")
            if len(candidate) <= 240:
                cleaned = candidate

    return cleaned


def short_aspect(question):
    value = plain(question)
    return next((key for key, (_, forms) in ASPECTS.items() if value in forms), None)


def parse_request(question):
    text = re.sub(r"\s+", " ", question).strip().rstrip("?!. ")
    for aspect, prefix in [("treatment", r"(?:cách\s+)?(?:điều trị|chữa)"),
                           ("cause", r"nguyên nhân(?:\s+gây)?"),
                           ("symptoms", r"(?:triệu chứng|biểu hiện)(?:\s+của)?"),
                           ("prevention", r"(?:cách\s+)?(?:phòng ngừa|phòng tránh|ngăn ngừa)")]:
        match = re.fullmatch(prefix + r"\s+(.{2,120}?)(?:\s+(?:như thế nào|thế nào|ra sao|là gì))?", text, re.I)
        if match:
            candidate = _SECONDARY_ASPECT_TAIL_RE.sub("", match[1]).strip()
            if not re.match(r"^(?:nào|thế\s+nào|ra\s+sao|gì)\b", candidate, re.I) and _is_valid_parsed_topic(candidate):
                return candidate, aspect
    topic = definition_subject(question)
    if topic and _is_valid_parsed_topic(topic):
        return topic, "definition"
    return None, None


def _clip_words(text, limit):
    s = re.sub(r"\s+", " ", (text or "")).strip()
    if len(s) <= limit:
        return s
    cut = s[: max(1, limit - 1)].rsplit(" ", 1)[0].strip()
    if not cut:
        cut = s[: max(1, limit - 1)].strip()
    return cut.rstrip(" ,;:") + "…"


def _summarize_long_assistant(text, max_chars=520):
    clean = (text or "").strip()
    if len(clean) <= max_chars:
        return clean
    heading_re = re.compile(r"^\s*(?:#{1,4}\s+.+|\*\*[^*\n]{2,120}\*\*:?)\s*$")
    bullet_re = re.compile(r"^\s*(?:[-*•]|\d+[\.\)])\s+(.+)$")
    bold_title_re = re.compile(r"^\*\*([^*]+?)\*\*:?\s*(.*)$")

    outline = []
    for raw_line in clean.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if heading_re.match(line):
            outline.append(line)
            continue
        bm = bullet_re.match(line)
        if bm:
            body = bm.group(1).strip()
            tm = bold_title_re.match(body)
            if tm:
                title, rest = tm.group(1).strip().rstrip(":"), tm.group(2).strip()
                snippet = _clip_words(rest, 55) if rest else ""
                outline.append(f"- {title}: {snippet}".rstrip(": "))
            else:
                outline.append("- " + _clip_words(body, 85))

    if outline:
        kept, total = [], 0
        for item in outline:
            add_len = len(item) + (1 if kept else 0)
            if total + add_len > max_chars:
                if not kept:
                    kept.append(_clip_words(item, max_chars))
                break
            kept.append(item)
            total += add_len
        return "\n".join(kept)

    sents = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", clean) if s.strip()]
    picked, total = [], 0
    for s in sents[:2]:
        add_len = len(s) + (1 if picked else 0)
        if total + add_len > max_chars:
            if not picked:
                picked.append(_clip_words(s, max_chars))
            break
        picked.append(s)
        total += add_len
    return " ".join(picked) if picked else _clip_words(clean, max_chars)


def compact_history(history, *, max_assistant_chars=520):
    result = deepcopy(history)
    for turn in result:
        if turn["role"] != "assistant":
            continue
        lines = turn["content"].splitlines()
        bib_removed = False
        for i, line in enumerate(lines):
            if line.strip() not in ("Nguồn công khai:", "Nguồn tham khảo:", "Nguồn tài liệu:"):
                continue
            tail = [s for s in lines[i + 1:] if s.strip()]
            if tail and all(re.match(r"^(?:-\s*)?`?\[(?:I|P)?\d+\]`?\s+", s) for s in tail):
                # Chỉ bỏ danh mục nguồn do ứng dụng sinh; không rút gọn nội dung khi còn ngắn.
                content = "\n".join(lines[:i]).strip()
                turn["content"] = re.sub(
                    r"(?:\s*\[(?:I|P)?\d+(?:\s*,\s*(?:I|P)?\d+)*\])+(?:\s*,\s*\[(?:I|P)?\d+(?:\s*,\s*(?:I|P)?\d+)*\])*",
                    "",
                    content,
                )
                bib_removed = True
                break
        if (bib_removed or len(turn["content"]) > max_assistant_chars) and len(turn["content"]) > max_assistant_chars:
            turn["content"] = _summarize_long_assistant(turn["content"], max_chars=max_assistant_chars)
    return result


def prepare_routing_context(context):
    projected = deepcopy(context)
    compacted = compact_history(context["history"])
    history_trimmed = len(compacted) > 6
    projected["history"] = compacted[-6:] if history_trimmed else compacted
    detail = {"original_question": context["message"], "resolved_question": context["message"],
              "strategy": "current_user", "bibliography_removed": compacted != context["history"],
              "history_trimmed": history_trimmed}
    aspect = short_aspect(context["message"])
    if aspect and not context["attachments"]:
        for turn in reversed(context["history"]):
            if turn["role"] != "user":
                continue
            topics = extract_dental_topics(turn["content"])
            if len(topics) >= 2:
                # Ambiguous multi-entity turn (e.g. "So sánh viêm lợi và viêm nha chu"): do not lock onto only the 1st entity.
                break
            topic = topics[0] if topics else None
            if not topic:
                topic, _ = parse_request(turn["content"])
            if topic:
                projected["message"] = ASPECTS[aspect][0].format(topic=topic)
                detail.update(resolved_question=projected["message"], strategy="previous_user_topic",
                              source_user_question=turn["content"])
                break
            if not short_aspect(turn["content"]):
                break
    return projected, detail


def verification_question(question, claim):
    topic, aspect = parse_request(question)
    if not topic or aspect != "definition" or claim.casefold().startswith(topic.casefold() + " là "):
        return question
    for key, expression in [("cause", r"vi khuẩn.*(?:axit|acid)|(?:hủy|mất) khoáng|nguyên nhân"),
                            ("symptoms", r"triệu chứng|biểu hiện"),
                            ("treatment", r"điều trị|phục hồi|trám|hàn răng"),
                            ("prevention", r"phòng ngừa|ngăn ngừa")]:
        if re.search(expression, claim, re.I):
            return ASPECTS[key][0].format(topic=topic)
    return question
