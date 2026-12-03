"""Bộ truy xuất Kho công khai hai tầng: (1) 3 tài liệu Bộ Y tế cục bộ -> (2) PubMed trực tuyến khi BYT không có."""
import time
from collections import OrderedDict

from src.rag.base import DentalDocument
from src.rag.pubmed_live import PubMedLiveSearcher
from src.rag.reranker import RetrievalQueryTooLong


def _rerank_logits(reranker, query: str, docs: list[DentalDocument]) -> list[float]:
    if not docs:
        return []
    if hasattr(reranker, "rerank"):
        try:
            ranked = reranker.rerank(query, docs, top_k=len(docs))
        except RetrievalQueryTooLong:
            short_query = " ".join(query.split()[:60]).strip()
            ranked = reranker.rerank(short_query or query[:240], docs, top_k=len(docs))
        by_id = {doc.id: float(doc.score) for doc in ranked}
        return [by_id.get(doc.id, float("-inf")) for doc in docs]
    if hasattr(reranker, "score"):
        return [float(x) for x in reranker.score(query, docs)]
    return [float(doc.metadata.get("priority_score", 0.0)) for doc in docs]


class TwoSourcePublicRetriever:
    """Kết hợp Nguồn 1 (BYT cục bộ ngoại tuyến) và Nguồn 2 (PubMed trực tuyến sau khi BYT không có)."""

    def __init__(
        self,
        local_retriever,
        pubmed_searcher: PubMedLiveSearcher | None = None,
        *,
        min_rerank_logit: float | None = None,
        pubmed_min_rerank_logit: float | None = -6.0,
        priority_weight: float = 0.35,
        cache_size: int = 128,
        cache_ttl_seconds: float = 300.0,
    ):
        self.local_retriever = local_retriever
        self.pubmed_searcher = pubmed_searcher
        self.min_rerank_logit = min_rerank_logit
        self.pubmed_min_rerank_logit = pubmed_min_rerank_logit
        self.priority_weight = float(priority_weight)
        self.cache_size = max(16, int(cache_size))
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        if min_rerank_logit is not None and hasattr(local_retriever, "min_rerank_logit"):
            local_retriever.min_rerank_logit = min_rerank_logit
        self.live_documents: OrderedDict[str, DentalDocument] = OrderedDict()
        self._query_cache: OrderedDict[str, tuple[float, list[DentalDocument], dict | None]] = OrderedDict()
        self.last_trace: dict | None = None

    @property
    def retriever(self):
        return getattr(self.local_retriever, "retriever", self.local_retriever)

    @property
    def reranker(self):
        return getattr(self.local_retriever, "reranker", None)

    @property
    def documents(self):
        docs = getattr(self.local_retriever, "documents", None)
        if docs is not None:
            return docs
        return getattr(self.retriever, "documents", [])

    def document_catalog(self) -> dict[str, DentalDocument]:
        """Từ điển chunk bất biến (BYT tĩnh + Parent BYT + các PubMed document vừa truy xuất trực tuyến)."""
        if hasattr(self.local_retriever, "document_catalog"):
            catalog = dict(self.local_retriever.document_catalog())
        else:
            catalog = {doc.id: doc for doc in self.documents}
        catalog.update(self.live_documents)
        return catalog

    def _remember_live_docs(self, docs: list[DentalDocument]) -> None:
        max_docs = self.cache_size * 8
        for doc in docs:
            snapshot = doc.model_copy(deep=True)
            self.live_documents[doc.id] = snapshot
            self.live_documents.move_to_end(doc.id)
            while len(self.live_documents) > max_docs:
                self.live_documents.popitem(last=False)

    def _filter_local_hits(self, hits: list[DentalDocument]) -> list[DentalDocument]:
        if self.min_rerank_logit is None:
            return hits
        kept = []
        for hit in hits:
            logit = hit.metadata.get("retrieval", {}).get("rerank_logit", hit.score)
            if logit >= self.min_rerank_logit:
                kept.append(hit)
        return kept

    def search_local(self, query: str, top_k: int = 2, **exclude_options) -> list[DentalDocument]:
        """Chỉ tìm ở Nguồn 1 (3 tài liệu Bộ Y tế cục bộ)."""
        self.last_trace = None
        if "sources" in exclude_options and "byt" in (exclude_options["sources"] or ()):
            return []
        if exclude_options and hasattr(self.local_retriever, "retrieve_excluding"):
            hits = self.local_retriever.retrieve_excluding(query, top_k=top_k, **exclude_options)
        else:
            hits = self.local_retriever.retrieve(query, top_k=top_k)
        return self._filter_local_hits(hits)[:top_k]

    def _score_pubmed_candidates(self, query: str, english_query: str, docs: list[DentalDocument]) -> list[DentalDocument]:
        self.last_pubmed_candidates = []
        if not docs:
            return []
        reranker = self.reranker
        deduped_docs: list[DentalDocument] = []
        seen_chunk_ids: set[str] = set()
        for doc in docs:
            if doc.id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(doc.id)
            deduped_docs.append(doc.model_copy(deep=True))
        scored = deduped_docs
        if reranker is None:
            scored.sort(key=lambda doc: float(doc.metadata.get("priority_score", 0.0)), reverse=True)
            for doc in scored:
                doc.score = float(doc.metadata.get("priority_score", 0.0))
            return scored

        score_queries = [english_query] if (english_query and english_query.strip()) else [query]

        # Lấy điểm semantic tốt nhất giữa truy vấn gốc và truy vấn tiếng Anh trước khi cộng ưu tiên Review/Guideline.
        per_doc_logits = [float("-inf")] * len(scored)
        for q_text in dict.fromkeys(q for q in score_queries if q and q.strip()):
            logits = _rerank_logits(reranker, q_text, scored)
            for idx, logit in enumerate(logits):
                if logit > per_doc_logits[idx]:
                    per_doc_logits[idx] = float(logit)

        kept = []
        self.last_pubmed_candidates = [dict(chunk_id=d.id, title=d.title, semantic_logit=score)
                                       for d,score in zip(scored,per_doc_logits)]
        for doc, semantic_logit in zip(scored, per_doc_logits):
            if self.pubmed_min_rerank_logit is not None and semantic_logit < self.pubmed_min_rerank_logit:
                continue
            priority = float(doc.metadata.get("priority_score", 0.0))
            doc.metadata["semantic_rerank_logit"] = round(semantic_logit, 4)
            doc.score = semantic_logit + self.priority_weight * priority
            kept.append(doc)
        kept.sort(key=lambda doc: doc.score, reverse=True)
        # Giữ tối đa 1 chunk tốt nhất cho mỗi bài báo (tránh 1 abstract dài chiếm hết top-k).
        unique_articles = []
        seen_doc_ids = set()
        for doc in kept:
            doc_id = doc.metadata.get("document_id") or doc.id
            if doc_id in seen_doc_ids:
                continue
            seen_doc_ids.add(doc_id)
            unique_articles.append(doc)
        return unique_articles

    def search_pubmed(
        self,
        queries: str | list[str] | tuple[str, ...],
        top_k: int = 2,
        *,
        ranking_query: str | None = None,
        document_ids: tuple[str, ...] = (),
        sources: tuple[str, ...] = (),
    ) -> list[DentalDocument]:
        """Chỉ tìm ở Nguồn 2 (PubMed trực tuyến) — chỉ được gọi sau khi Nguồn 1 BYT không có kết quả."""
        if self.pubmed_searcher is None or "pubmed" in sources:
            self.last_trace = {
                "source_tier": "none",
                "local_hits": 0,
                "pubmed_triggered": False,
                "pubmed_hits": 0,
                "pubmed_trace": None,
            }
            return []

        query_list = [queries] if isinstance(queries, str) else [q for q in queries if q and q.strip()]
        if not query_list:
            return []
        primary_query = ranking_query or query_list[0]
        english_query = self.pubmed_searcher.to_english_query(primary_query)
        cache_key = " ".join(english_query.lower().split())

        raw_docs: list[DentalDocument] = []
        pubmed_trace: dict | None = None
        cached = self._query_cache.get(cache_key)
        now = time.monotonic()
        if cached and (now - cached[0]) <= self.cache_ttl_seconds:
            _, raw_docs, pubmed_trace = cached
            self._query_cache.move_to_end(cache_key)
        else:
            raw_docs = self.pubmed_searcher.search_documents(english_query or primary_query)
            pubmed_trace = self.pubmed_searcher.last_trace
            had_transport_failure = bool(
                not raw_docs
                and isinstance(pubmed_trace, dict)
                and (pubmed_trace.get("timed_out") or pubmed_trace.get("errors"))
            )
            if not had_transport_failure:
                self._query_cache[cache_key] = (now, [d.model_copy(deep=True) for d in raw_docs], pubmed_trace)
                while len(self._query_cache) > self.cache_size:
                    self._query_cache.popitem(last=False)

        excluded_ids = set(document_ids)
        filtered = [
            doc for doc in raw_docs
            if doc.metadata.get("document_id") not in excluded_ids and doc.id not in excluded_ids
        ]
        ranked = self._score_pubmed_candidates(primary_query, english_query, filtered)
        selected = ranked[:top_k]
        self._remember_live_docs(selected)
        self.last_trace = {
            "source_tier": "pubmed_live" if selected else "none",
            "candidates": getattr(self,'last_pubmed_candidates',[]),
            "local_hits": 0,
            "pubmed_triggered": True,
            "pubmed_hits": len(selected),
            "pubmed_trace": pubmed_trace,
        }
        return selected

    def rank_candidates(self, query: str, candidates: list[DentalDocument], top_k: int = 2) -> list[DentalDocument]:
        """Xếp hạng lại ứng viên từ BYT hoặc từ PubMed (kết hợp điểm semantic + ưu tiên PubMed)."""
        if not candidates:
            return []
        if all(doc.metadata.get("source") == "pubmed" for doc in candidates):
            english_query = self.pubmed_searcher.to_english_query(query) if self.pubmed_searcher else query
            return self._score_pubmed_candidates(query, english_query, candidates)[:top_k]
        if hasattr(self.local_retriever, "rank_candidates"):
            ranked = self.local_retriever.rank_candidates(query, candidates, top_k=top_k)
        else:
            ranked = sorted(candidates, key=lambda doc: doc.score, reverse=True)[:top_k]
        return self._filter_local_hits(ranked)

    def retrieve(self, query: str, top_k: int = 2) -> list[DentalDocument]:
        """Tìm 3 tài liệu BYT trước; nếu không có kết quả đạt ngưỡng mới tìm PubMed trực tuyến."""
        local_hits = self.search_local(query, top_k=top_k)
        if local_hits:
            self.last_trace = {
                "source_tier": "byt_local",
                "local_hits": len(local_hits),
                "pubmed_triggered": False,
                "pubmed_hits": 0,
                "pubmed_trace": None,
            }
            return local_hits
        return self.search_pubmed(query, top_k=top_k, ranking_query=query)

    def retrieve_excluding(
        self,
        query: str,
        top_k: int = 2,
        *,
        document_ids: tuple[str, ...] = (),
        sources: tuple[str, ...] = (),
    ) -> list[DentalDocument]:
        """Biến thể loại trừ nguồn/tài liệu: ưu tiên BYT trước, chỉ sang PubMed khi BYT không có."""
        local_hits = self.search_local(query, top_k=top_k, document_ids=document_ids, sources=sources)
        if local_hits:
            self.last_trace = {
                "source_tier": "byt_local",
                "local_hits": len(local_hits),
                "pubmed_triggered": False,
                "pubmed_hits": 0,
                "pubmed_trace": None,
            }
            return local_hits
        return self.search_pubmed(
            query,
            top_k=top_k,
            ranking_query=query,
            document_ids=document_ids,
            sources=sources,
        )
