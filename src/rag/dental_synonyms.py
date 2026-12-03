"""Lightweight Vietnamese dental synonym expansion & BM25 repeated-title deduplication."""
from __future__ import annotations

import re

# High-precision bidirectional / clinical <-> patient-language Vietnamese dental synonym groups.
# Each group applies at most one direction per query so bidirectional pairs never ping-pong,
# while independent pairs (e.g. "dự phòng" + "sâu răng cho trẻ em") compose cleanly together.
# Applied only to retrieval queries; never alters source evidence text or citations.
_SYNONYM_GROUPS: tuple[tuple[tuple[str, str], ...], ...] = (
    (
        (r"\bviêm nha chu\b", "viêm quanh răng"),
        (r"\bviêm quanh răng\b", "viêm nha chu"),
    ),
    (
        (r"\bbệnh nha chu\b", "bệnh quanh răng"),
        (r"\bbệnh quanh răng\b", "bệnh nha chu"),
    ),
    (
        (r"\bsâu răng cho trẻ em\b", "sâu răng sữa"),
        (r"\bsâu răng ở trẻ em\b", "sâu răng sữa"),
        (r"\bsâu răng trẻ em\b", "sâu răng sữa"),
        (r"\bsâu răng cho trẻ\b", "sâu răng sữa"),
        (r"\bsâu răng sữa\b", "sâu răng ở trẻ em"),
    ),
    (
        (r"\bdự phòng\b", "phòng ngừa"),
        (r"\bphòng ngừa\b", "dự phòng"),
    ),
    (
        (r"\bviêm nướu\b", "viêm lợi"),
        (r"\bviêm lợi\b", "viêm nướu"),
    ),
    (
        (r"\btụt nướu\b", "tụt lợi"),
        (r"\btụt lợi\b", "tụt nướu"),
    ),
    (
        (r"\brăng khôn\b", "răng số 8"),
        (r"\brăng số 8\b", "răng khôn"),
    ),
    (
        (r"\bvôi răng\b", "cao răng"),
        (r"\bcao răng\b", "vôi răng"),
    ),
    (
        (r"\blấy tủy\b", "điều trị nội nha"),
        (r"\bchữa tủy\b", "điều trị nội nha"),
    ),
    (
        (r"\bviêm quanh chóp\b", "viêm quanh cuống"),
        (r"\bviêm quanh cuống\b", "viêm quanh chóp"),
    ),
    (
        (r"\bnhiệt miệng\b", "loét áp-tơ"),
        (r"\bloét áp-tơ\b", "nhiệt miệng"),
    ),
    (
        (r"\btrám răng\b", "hàn răng"),
        (r"\bhàn răng\b", "trám răng"),
    ),
    (
        (r"\bniềng răng\b", "chỉnh nha"),
        (r"\bchỉnh nha\b", "niềng răng"),
    ),
)

_SYNONYM_RULES: tuple[tuple[str, str], ...] = tuple(rule for group in _SYNONYM_GROUPS for rule in group)


def expand_dental_synonyms(query: str, *, max_variants: int = 2) -> list[str]:
    """Return [original_query] plus up to one canonical Vietnamese dental synonym rewrite."""
    orig = (query or "").strip()
    if not orig:
        return []
    variants = [orig]
    if max_variants <= 1:
        return variants
    rewritten = orig
    changed = False
    for group in _SYNONYM_GROUPS:
        for pattern, replacement in group:
            if re.search(pattern, rewritten, flags=re.IGNORECASE):
                candidate = re.sub(pattern, replacement, rewritten, flags=re.IGNORECASE)
                if candidate.casefold() != rewritten.casefold():
                    rewritten = candidate
                    changed = True
                break
    if changed and rewritten.casefold() != orig.casefold() and rewritten not in variants:
        variants.append(rewritten)
    return variants[:max_variants]


def dedup_repeated_title(title: str | None, text: str) -> str:
    """Collapse leading duplicated title strings before BM25 indexing (never mutates stored evidence)."""
    clean_title = (title or "").strip()
    if not clean_title or len(clean_title) < 8:
        return text
    esc = re.escape(clean_title)
    # Collapse 2+ adjacent repetitions of title separated by whitespace/newlines (e.g. 'Title\nTitle Title > ...').
    collapsed = re.sub(rf"(?:{esc}\s*){{2,}}", clean_title + " ", text, count=1, flags=re.IGNORECASE)
    return collapsed
