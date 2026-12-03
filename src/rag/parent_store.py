"""ParentStore for Parent-Child hierarchical RAG retrieval.

Child Chunks (<= 380 E5 tokens) are indexed in DenseIndex + BM25 for high-precision matching
and BGE-reranker-v2-m3 scoring. Ranked Child hits are deduplicated by ``parent_id`` and
expanded to complete Parent units under a strict E5-token evidence budget.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.rag.base import DentalDocument


def _category_for(row: dict[str, Any]) -> str:
    warehouse = row.get("warehouse", "internal")
    if warehouse == "public" or row.get("source") == "byt":
        return "byt"
    book = str(row.get("book") or "")
    doc_id = str(row.get("document_id") or "")
    mapping = {
        "RHM1": "Cắn khớp học & TMJ",
        "YHUE": "Giáo trình Răng Hàm Mặt tổng quát",
        "HVQY": "Bệnh học Răng - Miệng",
        "TAP1": "Chữa răng & Nội nha - Tập 1",
        "TAP2": "Chữa răng & Nội nha - Tập 2",
        "YDS1": "Phẫu thuật Miệng - Gây tê & Nhổ răng",
        "BVRHM": "Hỏi đáp Bệnh viện RHM",
    }
    if book in mapping:
        return mapping[book]
    for prefix, cat in mapping.items():
        if doc_id.startswith(prefix):
            return cat
    return "Nội bộ Răng Hàm Mặt"


def parent_id_of(doc: DentalDocument) -> str:
    meta = getattr(doc, "metadata", None) or {}
    pid = meta.get("parent_id")
    if pid:
        return str(pid)
    chunking = meta.get("chunking")
    if isinstance(chunking, dict) and chunking.get("parent_id"):
        return str(chunking["parent_id"])
    sec = meta.get("section_id")
    if sec:
        return str(sec)
    return str(doc.id)


class ParentStore:
    """In-memory catalog of complete Parent DentalDocuments loaded from ``parents.jsonl``."""

    def __init__(self, parents: list[DentalDocument]):
        self.parents: dict[str, DentalDocument] = {p.id: p for p in parents}

    @classmethod
    def from_directory(cls, directory: Path | str) -> ParentStore | None:
        path = Path(directory) / "parents.jsonl"
        if not path.is_file():
            return None
        docs: list[DentalDocument] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            warehouse = row.get("warehouse", "public" if row.get("source") == "byt" else "internal")
            meta = {
                "parent_id": row["parent_id"],
                "document_id": row["document_id"],
                "book": row.get("book", ""),
                "book_title": row.get("book_title", ""),
                "chapter_id": row.get("chapter_id", ""),
                "pages": row.get("pages", ""),
                "locators": row.get("locators", []),
                "heading_path": row.get("heading_path", [row["title"]]),
                "source": row.get("source", "internal"),
                "source_url": row.get("source_url", ""),
                "warehouse": warehouse,
                "source_type": warehouse,
                "language": "vi",
                "token_count": int(row["e5_tokens"]),
                "content_includes_title": True,
                "is_parent": True,
            }
            docs.append(
                DentalDocument(
                    id=row["parent_id"],
                    title=row.get("display_title") or row["title"],
                    content=row["content"],
                    category=_category_for(row),
                    metadata=meta,
                )
            )
        return cls(docs)

    def make_parent_hit(self, child: DentalDocument) -> DentalDocument:
        """Promote a Child hit (or keep an already-expanded Parent) using the canonical Parent record."""
        pid = parent_id_of(child)
        parent = self.parents.get(pid)
        if parent is None:
            return child.model_copy(deep=True)
        child_ret = (child.metadata.get("retrieval") or {}).copy()
        if not child_ret.get("parent_expanded"):
            child_ret.update(
                parent_expanded=True,
                matched_child_id=child.id,
                matched_child_score=float(child.score),
                parent_e5_tokens=int(parent.metadata.get("token_count", 0)),
            )
        hit = parent.model_copy(deep=True, update={"score": float(child.score)})
        hit.metadata["retrieval"] = child_ret
        return hit

    def apply_budget(
        self,
        ranked_parents: list[DentalDocument],
        *,
        top_k: int = 3,
        max_evidence_tokens: int = 3000,
        max_web_articles: int | None = None,
    ) -> list[DentalDocument]:
        """Deduplicate Parents, enforce optional BVRHM web cap, and enforce a hard E5-token budget.

        Always admits the #1 ranked Parent (even if it approaches ~1,440t); subsequent Parents
        are admitted only if ``used_tokens + tok <= max_evidence_tokens`` so smaller high-value
        Parents fit cleanly inside LLM context budgets.
        """
        if top_k < 1:
            return []
        unique: list[DentalDocument] = []
        seen_pids: set[str] = set()
        for doc in ranked_parents:
            pid = parent_id_of(doc)
            if pid in seen_pids:
                continue
            seen_pids.add(pid)
            unique.append(self.make_parent_hit(doc))

        # First pass respecting max_web_articles + token budget; defer excess web hits for optional backfill.
        selected: list[DentalDocument] = []
        deferred_web: list[DentalDocument] = []
        used_tokens = 0
        web_count = 0

        for parent in unique:
            tok = int(parent.metadata.get("token_count") or 0)
            is_web = parent.metadata.get("source") == "bvrhm"
            if max_web_articles is not None and is_web and web_count >= max_web_articles:
                deferred_web.append(parent)
                continue
            if selected and max_evidence_tokens > 0 and used_tokens + tok > max_evidence_tokens:
                continue
            selected.append(parent)
            used_tokens += tok
            if is_web:
                web_count += 1
            if len(selected) >= top_k:
                break

        if len(selected) < top_k and deferred_web:
            for parent in deferred_web:
                tok = int(parent.metadata.get("token_count") or 0)
                if selected and max_evidence_tokens > 0 and used_tokens + tok > max_evidence_tokens:
                    continue
                selected.append(parent)
                used_tokens += tok
                if len(selected) >= top_k:
                    break

        return selected

    def expand_to_parents(
        self,
        ranked_children: list[DentalDocument],
        *,
        top_k: int = 3,
        max_evidence_tokens: int = 3000,
        max_web_articles: int | None = None,
    ) -> list[DentalDocument]:
        """Deduplicate ranked Child hits by parent_id and expand under web-cap + token budget."""
        expanded = [self.make_parent_hit(c) for c in ranked_children]
        return self.apply_budget(
            expanded,
            top_k=top_k,
            max_evidence_tokens=max_evidence_tokens,
            max_web_articles=max_web_articles,
        )
