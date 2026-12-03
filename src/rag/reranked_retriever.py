"""Dùng chung một reranker cho hai kho; giữ nguyên bộ lọc của HybridRetriever."""
from src.rag.base import BaseRetriever
from src.rag.dental_synonyms import expand_dental_synonyms
from src.rag.hybrid_retriever import HybridRetriever
from src.rag.parent_store import ParentStore
from src.rag.query_decomposition import heading_alignment_bonus, merge_round_robin, split_broad_subqueries_with_topics
from src.rag.source_scope import scoped_to_topic


class RerankedRetriever(BaseRetriever):
    @property
    def documents(self):
        return self.retriever.documents

    def document_catalog(self):
        catalog = {doc.id: doc for doc in self.documents}
        if self.parent_store is not None:
            catalog.update(self.parent_store.parents)
        return catalog

    def __init__(self, retriever, reranker, candidate_k=30, query_expander=None, use_synonyms=False, multi_aspect=False, parent_store=None, max_evidence_tokens=3000):
        if candidate_k < 1:
            raise ValueError("candidate_k phải dương")
        self.retriever, self.reranker, self.candidate_k = retriever, reranker, candidate_k
        self.query_expander = query_expander
        self.use_synonyms = use_synonyms
        self.multi_aspect = multi_aspect
        self.parent_store = parent_store
        self.max_evidence_tokens = int(max_evidence_tokens)
        self.last_run = {}
        self.context_neighbors = 0
        self.min_rerank_logit = None

    def _filter_relevance(self, documents):
        if self.min_rerank_logit is None:
            return documents
        kept, dropped = [], []
        for doc in documents:
            logit = doc.metadata.get('retrieval',{}).get('rerank_logit',doc.score)
            if logit >= self.min_rerank_logit:
                kept.append(doc)
            else:
                dropped.append({'chunk_id':doc.id,'rerank_logit':logit})
        self.last_run.setdefault('relevance_filter',{'minimum_logit':self.min_rerank_logit,'dropped':[]})['dropped'].extend(dropped)
        return kept

    def expand_context(self, hits):
        if not self.context_neighbors:
            return hits
        from src.rag.adjacent_context import expand_adjacent
        expanded = expand_adjacent(self.retriever.documents, hits, self.context_neighbors)
        self.last_run['context_ids'] = [d.id for d in expanded]
        return expanded

    @classmethod
    def from_disk(cls, directory, reranker, encoder=None, candidate_k=30, use_synonyms=False, multi_aspect=False, enable_parent_child=True, max_evidence_tokens=3000):
        parent_store = ParentStore.from_directory(directory) if enable_parent_child else None
        return cls(
            HybridRetriever.from_disk(directory, encoder=encoder, candidate_k=candidate_k),
            reranker,
            candidate_k,
            use_synonyms=use_synonyms,
            multi_aspect=multi_aspect,
            parent_store=parent_store,
            max_evidence_tokens=max_evidence_tokens,
        )

    def add_documents(self, documents):
        raise ValueError("Index lưu trên đĩa chỉ đọc")

    def _retrieve_single_branch(self, query_text, branch_k, source=None, language=None, *, rerank_pool=None, topic=""):
        variants = expand_dental_synonyms(query_text) if self.use_synonyms else [query_text.strip()]
        rrf_scores, by_id = {}, {}
        for v_idx, q_text in enumerate(variants):
            v_weight = 1.0 if v_idx == 0 else 0.95
            hits = self.retriever.retrieve(q_text, top_k=branch_k, source=source, language=language)
            for rank, doc in enumerate(hits, 1):
                by_id.setdefault(doc.id, doc)
                rrf_scores[doc.id] = rrf_scores.get(doc.id, 0.0) + v_weight / (60.0 + rank)
        if not by_id:
            return [], variants, 0
        ordered_ids = sorted(rrf_scores, key=lambda cid: (-rrf_scores[cid], cid))
        if rerank_pool is not None and len(ordered_ids) > rerank_pool:
            ordered_ids = ordered_ids[:rerank_pool]
        candidates = [by_id[cid] for cid in ordered_ids]

        best_by_id = {}
        for v_idx, q_text in enumerate(variants):
            target_cands = candidates if v_idx == 0 else [
                doc for doc in candidates if best_by_id[doc.id].score < 3.0
            ]
            if not target_cands:
                continue
            ranked = self.reranker.rerank(q_text, target_cands, top_k=len(target_cands))
            for doc in ranked:
                prev = best_by_id.get(doc.id)
                if prev is None or doc.score > prev.score:
                    best_by_id[doc.id] = doc
        merged = sorted(best_by_id.values(), key=lambda d: (-d.score, d.id))
        kept = self._filter_relevance(merged)
        effective_topic = topic
        if not effective_topic:
            from src.agents.question_context import extract_dental_topic
            effective_topic = extract_dental_topic(query_text) or ""
        if effective_topic and kept:
            topic_variants = expand_dental_synonyms(effective_topic) if self.use_synonyms else [effective_topic]
            kept.sort(key=lambda d: (-(d.score + heading_alignment_bonus(d, topic_variants)), d.id))
        return kept, variants, len(candidates)

    def retrieve(self, query, top_k=5, source=None, language=None):
        if top_k < 1 or top_k > self.candidate_k:
            raise ValueError("Cần 1 <= top_k <= candidate_k")
        if self.query_expander is not None:
            return self._bilingual(query, top_k, self.candidate_k, source=source, language=language)

        if self.multi_aspect:
            sq_pairs = split_broad_subqueries_with_topics(query)
            if len(sq_pairs) > 1:
                self.last_run = {}
                # Keep full candidate_k for fast hybrid recall, but bound cross-encoder pairs per sub-query
                # so multi-aspect latency stays compact on CPU without losing BYT section recall.
                per_sq_rerank = min(self.candidate_k, max(top_k + 8, 12))
                branch_lists, all_variants, total_candidates = [], [], 0
                subqueries = [sq for sq, _ in sq_pairs]
                for sq, topic in sq_pairs:
                    kept, variants, cand_count = self._retrieve_single_branch(
                        sq, self.candidate_k, source=source, language=language,
                        rerank_pool=per_sq_rerank, topic=topic,
                    )
                    all_variants.extend(variants)
                    total_candidates += cand_count
                    for doc in kept:
                        doc.metadata.setdefault("retrieval", {})["subquery"] = sq
                    if self.parent_store is not None:
                        kept = self.parent_store.expand_to_parents(
                            kept, top_k=max(top_k * 2, 6), max_evidence_tokens=0
                        )
                    branch_lists.append(kept)
                if self.parent_store is not None:
                    merged = merge_round_robin(branch_lists, max(top_k * 3, 9))
                    selected = self.parent_store.apply_budget(
                        merged, top_k=top_k, max_evidence_tokens=self.max_evidence_tokens
                    )
                else:
                    selected = merge_round_robin(branch_lists, top_k)
                self.last_run.update(
                    strategy="multi_aspect_rerank_v1",
                    subqueries=subqueries,
                    query_variants=list(dict.fromkeys(all_variants)),
                    candidate_count=total_candidates,
                    parent_child_enabled=self.parent_store is not None,
                    selected_ids=[d.id for d in selected],
                )
                return selected

        if not self.use_synonyms:
            documents = self.retriever.retrieve(query, top_k=self.candidate_k, source=source, language=language)
            if self.parent_store is not None:
                ranked = self._filter_relevance(self.reranker.rerank(query, documents, top_k=len(documents)))
                return self.parent_store.expand_to_parents(ranked, top_k=top_k, max_evidence_tokens=self.max_evidence_tokens)
            return self._filter_relevance(self.reranker.rerank(query, documents, top_k=top_k))

        self.last_run = {}
        kept, variants, cand_count = self._retrieve_single_branch(query, self.candidate_k, source=source, language=language)
        selected = (
            self.parent_store.expand_to_parents(kept, top_k=top_k, max_evidence_tokens=self.max_evidence_tokens)
            if self.parent_store is not None
            else kept[:top_k]
        )
        self.last_run.update(
            query_variants=variants,
            candidate_count=cand_count,
            parent_child_enabled=self.parent_store is not None,
            selected_ids=[d.id for d in selected],
        )
        return selected

    def _variants(self, query):
        expanded = self.query_expander(query)
        queries, seen, errors = [], set(), []
        for variant in expanded['queries'][:2]:
            text = variant['text'].strip()
            if text in seen:
                continue
            if len(self.reranker.tokenizer(text, add_special_tokens=False)['input_ids']) > 128:
                errors.append('Bỏ truy vấn dịch vượt 128 token reranker')
                continue
            seen.add(text)
            queries.append({'text': text, 'language': variant['language']})
        if not queries or queries[0]['text'] != query.strip():
            from src.rag.reranker import RetrievalQueryTooLong
            raise RetrievalQueryTooLong('Truy vấn gốc vượt giới hạn reranker')
        self.last_run = {'query_expansion': expanded, 'translation_warnings': errors}
        return queries

    def _rank_languages(self, queries, documents, top_k):
        """Rank each document with a query in its language; never compare cross-query logits."""
        groups = [[] for _ in queries]
        for doc in documents:
            lang = doc.metadata.get('language')
            branch = next((i for i,q in enumerate(queries) if q['language'] == lang), 0)
            groups[branch].append(doc)
        combined = []
        for branch, docs in enumerate(groups):
            if not docs:
                continue
            previous = {d.id: d.metadata.get('retrieval', {}).copy() for d in docs}
            ranked = self._filter_relevance(self.reranker.rerank(queries[branch]['text'], docs, top_k=len(docs)))
            for rank, doc in enumerate(ranked, 1):
                # RRF here fuses within-language ranks; logits are diagnostic values only.
                score = 1. / (60 + rank)
                doc.metadata['retrieval'].update({k:v for k,v in previous[doc.id].items() if k in ('rrf_rank','rrf_score')})
                doc.metadata['retrieval'].update(method='bilingual_hybrid_rerank_v1',
                    query_variants=queries, rerank_query=queries[branch]['text'], language_rank=rank,
                    candidate_k_per_query=self.candidate_k, language_rank_score=score)
                doc.score = score
                combined.append((rank, branch, doc))
        combined.sort(key=lambda item: (item[0], item[1], item[2].id))
        return [doc for _,_,doc in combined[:top_k]]

    def _bilingual(self, query, top_k, candidate_k, *, source=None, language=None,
                   document_ids=(), sources=(), topic=None):
        queries = self._variants(query)
        documents, seen, branches = [], set(), []
        for variant in queries:
            hits = self.retriever.retrieve(variant['text'], top_k=candidate_k, source=source, language=language)
            hits = [doc for doc in hits
                    if (doc.metadata.get('document_id') or doc.metadata.get('parent_id')) not in document_ids
                    and doc.metadata.get('source') not in sources
                    and (not topic or scoped_to_topic(doc,topic))]
            branches.append({'query':variant, 'candidate_ids':[d.id for d in hits]})
            for doc in hits:
                if doc.id not in seen:
                    seen.add(doc.id)
                    documents.append(doc)
        selected = self._rank_languages(queries, documents, top_k)
        self.last_run.update(strategy='bilingual_hybrid_rerank_v1', branches=branches,
            candidate_count=len(documents), selected_ids=[d.id for d in selected])
        return selected

    def rank_candidates(self, query, documents, top_k=2):
        """Xếp hạng tập ứng viên nhiều truy vấn theo cùng một câu hỏi."""
        if top_k < 1:
            raise ValueError('top_k phải dương')
        if self.query_expander is not None:
            return self._rank_languages(self._variants(query), documents, top_k)
        previous = {doc.id: doc.metadata.get("retrieval", {}).copy() for doc in documents}
        ranked = self.reranker.rerank(query, documents, top_k=len(documents))
        for doc in ranked:
            # Đầu vào đã rerank: không ghi nhầm logit cũ thành điểm RRF.
            for key in ("rrf_score", "rrf_rank"):
                if key in previous[doc.id]:
                    doc.metadata["retrieval"][key] = previous[doc.id][key]
            doc.metadata["retrieval"]["multi_query_rerank"] = True
        from src.agents.question_context import extract_dental_topic
        topic = extract_dental_topic(query) or ""
        if topic and ranked:
            topic_variants = expand_dental_synonyms(topic) if self.use_synonyms else [topic]
            ranked.sort(key=lambda d: (-(d.score + heading_alignment_bonus(d, topic_variants)), d.id))
        return ranked[:top_k]

    def retrieve_excluding(self, query, top_k=2, *, document_ids=(), sources=(), topic=None):
        # Tập tìm mở rộng có giới hạn. Lọc trước rerank, không lấy chính nguồn
        # soạn nháp (hoặc chunk khác của cùng nhà cung cấp) để tự kiểm chứng.
        if top_k < 1:
            raise ValueError('top_k phải dương')
        if self.query_expander is not None:
            return self._bilingual(query, top_k, max(50,self.candidate_k),
                document_ids=document_ids, sources=sources, topic=topic)
        documents = self.retriever.retrieve(query, top_k=max(50, self.candidate_k))
        documents = [doc for doc in documents
                     if (doc.metadata.get("document_id") or doc.metadata.get("parent_id")) not in document_ids
                     and doc.metadata.get("source") not in sources
                     and (not topic or scoped_to_topic(doc,topic))]
        return self.reranker.rerank(query, documents, top_k=top_k)
