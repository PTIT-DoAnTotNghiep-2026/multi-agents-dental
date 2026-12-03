"""Closed internal retrieval: BM25 (deduped titles) + multilingual E5 RRF + optional shared reranker & textbook diversity."""
import re
import time

from src.rag.bm25_retriever import BM25Retriever
from src.rag.dental_synonyms import expand_dental_synonyms
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.parent_store import ParentStore
from src.rag.query_decomposition import merge_round_robin, split_broad_subqueries
from src.rag.vector_store import DenseVectorRetriever

_SYLLABUS_OBJECTIVES_RE = re.compile(
    r"(?:MỤC\s+TIÊU(?:\s+HỌC\s+TẬP|\s+BÀI\s+HỌC)?\s*(?:\n|\s)+1\.\s*(?:Trình\s+bày|Nêu|Mô\s+tả|Phân\s+tích|Kể\s+tên|Giải\s+thích))",
    re.IGNORECASE,
)


def _chunk_quality_adjustment(doc) -> float:
    """Lightly penalize textbook syllabus objective pages and ultra-short stub headings
    so substantive clinical sections rank ahead of stub intros and learning-goal lists.
    """
    content = (getattr(doc, "content", "") or "").strip()
    if not content:
        return 0.0
    adj = 0.0
    if _SYLLABUS_OBJECTIVES_RE.search(content):
        adj -= 2.5
    if len(content) < 260:
        adj -= 1.2
    return adj


class InternalHybridRetriever(HybridRetriever):
    def __init__(
        self,
        documents,
        dense_retriever,
        candidate_k=30,
        rrf_k=60,
        *,
        reranker=None,
        rerank_candidates=12,
        max_web_articles=None,
        dedup_titles=True,
        use_synonyms=False,
        multi_aspect=False,
        parent_store=None,
        max_evidence_tokens=3000,
        min_rerank_logit=None,
        score_drop_margin=None,
    ):
        if any(d.metadata.get("warehouse") != "internal" for d in documents):
            raise ValueError("A2 chỉ nhận index nội bộ")
        super().__init__(
            documents,
            dense_retriever,
            BM25Retriever(documents, literal_query=True, dedup_titles=dedup_titles),
            dense_weight=0.5,
            sparse_weight=0.5,
            rrf_k=rrf_k,
            candidate_k=candidate_k,
        )
        self.reranker = reranker
        self.rerank_candidates = max(3, int(rerank_candidates))
        self.max_web_articles = max_web_articles
        self.dedup_titles = dedup_titles
        self.use_synonyms = use_synonyms
        self.multi_aspect = multi_aspect
        self.parent_store = parent_store
        self.max_evidence_tokens = int(max_evidence_tokens)
        self.min_rerank_logit = min_rerank_logit
        self.score_drop_margin = score_drop_margin
        self._read_only = True
        self.last_run = {}

    def document_catalog(self):
        catalog = {doc.id: doc for doc in self.documents}
        if self.parent_store is not None:
            catalog.update(self.parent_store.parents)
        return catalog

    @classmethod
    def from_disk(cls, directory, encoder=None, enable_parent_child=True, **kwargs):
        dense = DenseVectorRetriever.from_disk(directory, encoder=encoder)
        if enable_parent_child and "parent_store" not in kwargs:
            kwargs["parent_store"] = ParentStore.from_directory(directory)
        return cls(dense.documents, dense, **kwargs)

    def _apply_web_cap(self, ordered_docs, top_k):
        """Ensure shallow patient-web articles (source='bvrhm') never crowd out university textbooks."""
        cap = self.max_web_articles
        if cap is None or len(ordered_docs) <= top_k:
            return ordered_docs[:top_k]
        selected, deferred_web, web_count = [], [], 0
        for doc in ordered_docs:
            is_web = doc.metadata.get("source") == "bvrhm"
            if is_web:
                if web_count < cap:
                    selected.append(doc)
                    web_count += 1
                else:
                    deferred_web.append(doc)
            else:
                selected.append(doc)
            if len(selected) == top_k:
                break
        if len(selected) < top_k:
            selected.extend(deferred_web[: top_k - len(selected)])
        return selected

    def _rerank_with_variants(self, variants, candidates):
        """Score candidates across query variants, taking the best semantic logit per chunk."""
        from src.rag.reranker import RetrievalQueryTooLong

        best_by_id = {}
        for v_idx, q_text in enumerate(variants):
            target_cands = candidates if v_idx == 0 else [
                doc for doc in candidates if best_by_id[doc.id].score < 3.0
            ]
            if not target_cands:
                continue
            try:
                ranked = self.reranker.rerank(q_text, target_cands, top_k=len(target_cands))
            except RetrievalQueryTooLong:
                short_q = " ".join(q_text.split()[:60]).strip() or q_text[:240]
                ranked = self.reranker.rerank(short_q, target_cands, top_k=len(target_cands))
            for doc in ranked:
                prev = best_by_id.get(doc.id)
                if prev is None or doc.score > prev.score:
                    best_by_id[doc.id] = doc
        ordered = list(best_by_id.values())
        if len(ordered) > 3:
            for doc in ordered:
                adj = _chunk_quality_adjustment(doc)
                if adj != 0.0:
                    doc.metadata.setdefault("retrieval", {})["quality_adj"] = adj
            ordered.sort(key=lambda d: (-(d.score + _chunk_quality_adjustment(d)), d.id))
        else:
            ordered.sort(key=lambda d: (-d.score, d.id))
        return ordered

    def _retrieve_ranked_branch(self, query_text, pool_size, source=None, language=None):
        variants = expand_dental_synonyms(query_text) if self.use_synonyms else [query_text.strip()]
        options = dict(top_k=self.candidate_k, source=source, language=language)

        scores, originals, ranks = {}, {}, {}
        dense_ids, bm25_ids = [], []
        for v_idx, q_text in enumerate(variants):
            # Primary query gets full weight 1.0; synonym variant gets 0.85 to boost recall without overpowering exact terms.
            v_weight = 1.0 if v_idx == 0 else 0.85
            dense = self.dense_retriever.retrieve(q_text, **options)
            sparse = self.sparse_retriever.retrieve(q_text, **options)
            if v_idx == 0:
                dense_ids = [d.id for d in dense]
                bm25_ids = [d.id for d in sparse]
            for branch, hits in (("dense", dense), ("bm25", sparse)):
                seen = set()
                for rank, doc in enumerate(hits, 1):
                    if doc.id in seen:
                        continue
                    seen.add(doc.id)
                    originals[doc.id] = doc
                    scores[doc.id] = scores.get(doc.id, 0.0) + v_weight * (0.5 / (self.rrf_k + rank))
                    if v_idx == 0:
                        ranks.setdefault(doc.id, {}).update({branch + "_rank": rank, branch + "_score": doc.score})

        all_ranked_keys = sorted(scores, key=lambda key: (-scores[key], key))
        if self.max_web_articles is not None and len(all_ranked_keys) > pool_size:
            # Reserve at least half of the rerank pool for textbook (non-bvrhm) chunks so SEO web articles
            # never crowd textbooks out before reranking.
            min_non_web = max(3, pool_size // 2)
            non_web = [k for k in all_ranked_keys if originals[k].metadata.get("source") != "bvrhm"]
            web = [k for k in all_ranked_keys if originals[k].metadata.get("source") == "bvrhm"]
            selected_keys = non_web[:min_non_web]
            selected_set = set(selected_keys)
            for k in all_ranked_keys:
                if len(selected_keys) >= pool_size:
                    break
                if k not in selected_set:
                    selected_keys.append(k)
                    selected_set.add(k)
            pool_keys = sorted(selected_keys, key=lambda key: (-scores[key], key))[:pool_size]
        else:
            pool_keys = all_ranked_keys[:pool_size]
        pool_docs = []
        for rank, key in enumerate(pool_keys, 1):
            doc = originals[key].model_copy(deep=True, update={"score": scores[key]})
            doc.metadata["retrieval"] = dict(
                method="internal_hybrid_rrf_v1",
                rrf_k=self.rrf_k,
                dense_weight=0.5,
                bm25_weight=0.5,
                candidate_k=self.candidate_k,
                rrf_rank=rank,
                rrf_score=scores[key],
                **ranks.get(key, {}),
            )
            pool_docs.append(doc)

        used_reranker = self.reranker is not None and bool(pool_docs)
        ranked_docs = self._rerank_with_variants(variants, pool_docs) if used_reranker else pool_docs
        if used_reranker and ranked_docs:
            if self.min_rerank_logit is not None:
                ranked_docs = [doc for doc in ranked_docs if float(doc.score) >= self.min_rerank_logit]
            if self.score_drop_margin is not None and ranked_docs:
                top_score = max(float(doc.score) for doc in ranked_docs)
                ranked_docs = [doc for doc in ranked_docs if float(doc.score) >= top_score - self.score_drop_margin]
        return ranked_docs, variants, dense_ids, bm25_ids, used_reranker

    def retrieve(self, query, top_k=3, source=None, language=None):
        if not query.strip() or not 1 <= top_k <= 3:
            raise ValueError("A2 cần câu hỏi không rỗng và top_k trong 1–3")
        started = time.perf_counter()
        subqueries = split_broad_subqueries(query) if self.multi_aspect else [query.strip()]

        if len(subqueries) > 1:
            per_sq_pool = max(
                top_k + 3,
                (self.rerank_candidates // len(subqueries)) + 2
                if self.reranker is not None
                else top_k * 4,
            )
            branch_lists, all_variants, used_reranker = [], [], False
            first_dense, first_bm25 = [], []
            for idx, sq in enumerate(subqueries):
                ranked_docs, variants, dense_ids, bm25_ids, branch_reranked = self._retrieve_ranked_branch(
                    sq, per_sq_pool, source=source, language=language
                )
                used_reranker = used_reranker or branch_reranked
                all_variants.extend(variants)
                if idx == 0:
                    first_dense, first_bm25 = dense_ids, bm25_ids
                for doc in ranked_docs:
                    doc.metadata.setdefault("retrieval", {})["subquery"] = sq
                if self.parent_store is not None:
                    ranked_docs = self.parent_store.expand_to_parents(
                        ranked_docs,
                        top_k=max(top_k * 2, 6),
                        max_evidence_tokens=0,
                        max_web_articles=None,
                    )
                branch_lists.append(ranked_docs)

            if self.parent_store is not None:
                merged = merge_round_robin(branch_lists, max(top_k * 3, 9), max_web_articles=None)
                results = self.parent_store.apply_budget(
                    merged,
                    top_k=top_k,
                    max_evidence_tokens=self.max_evidence_tokens,
                    max_web_articles=self.max_web_articles,
                )
            else:
                results = merge_round_robin(branch_lists, top_k, max_web_articles=self.max_web_articles)
            self.last_run = dict(
                strategy="internal_multi_aspect_rerank_v1" if used_reranker else "internal_multi_aspect_rrf_v1",
                query=query,
                subqueries=subqueries,
                query_variants=list(dict.fromkeys(all_variants)),
                candidate_k_per_branch=self.candidate_k,
                dense_ids=first_dense,
                bm25_ids=first_bm25,
                selected_ids=[d.id for d in results],
                top_k=top_k,
                reranker=used_reranker,
                max_web_articles=self.max_web_articles,
                min_rerank_logit=self.min_rerank_logit,
                score_drop_margin=self.score_drop_margin,
                selected_scores=[round(float(d.score), 3) for d in results],
                parent_child_enabled=self.parent_store is not None,
                selected_parent_tokens=[int(d.metadata.get("token_count", 0)) for d in results],
                total_evidence_tokens=sum(int(d.metadata.get("token_count", 0)) for d in results),
                context_neighbors=0,
                milliseconds=(time.perf_counter() - started) * 1000,
            )
            return results

        pool_size = max(top_k, self.rerank_candidates if self.reranker is not None else (top_k * 4 if self.max_web_articles is not None else top_k))
        ranked_docs, variants, dense_ids, bm25_ids, used_reranker = self._retrieve_ranked_branch(
            query, pool_size, source=source, language=language
        )
        if self.parent_store is not None:
            results = self.parent_store.expand_to_parents(
                ranked_docs,
                top_k=top_k,
                max_evidence_tokens=self.max_evidence_tokens,
                max_web_articles=self.max_web_articles,
            )
        else:
            results = self._apply_web_cap(ranked_docs, top_k)

        self.last_run = dict(
            strategy="internal_hybrid_rerank_v2" if used_reranker else "internal_hybrid_rrf_v1",
            query=query,
            subqueries=subqueries,
            query_variants=variants,
            candidate_k_per_branch=self.candidate_k,
            dense_ids=dense_ids,
            bm25_ids=bm25_ids,
            selected_ids=[d.id for d in results],
            top_k=top_k,
            reranker=used_reranker,
            max_web_articles=self.max_web_articles,
            min_rerank_logit=self.min_rerank_logit,
            score_drop_margin=self.score_drop_margin,
            selected_scores=[round(float(d.score), 3) for d in results],
            parent_child_enabled=self.parent_store is not None,
            selected_parent_tokens=[int(d.metadata.get("token_count", 0)) for d in results],
            total_evidence_tokens=sum(int(d.metadata.get("token_count", 0)) for d in results),
            context_neighbors=0,
            milliseconds=(time.perf_counter() - started) * 1000,
        )
        return results
