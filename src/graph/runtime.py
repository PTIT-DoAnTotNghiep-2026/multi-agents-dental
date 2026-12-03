"""Nạp model một lần, dùng chung cho chạy một câu hoặc một lô câu hỏi."""
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.core.llm import get_llm
from src.graph.knowledge_pipeline import create_knowledge_pipeline
from src.rag.local_embeddings import LocalE5Embeddings, file_sha256
from src.rag.reranked_retriever import RerankedRetriever
from src.rag.reranker import LocalReranker
from src.rag.entailment import LocalEntailment


def index_paths(index_dir, internal_index=None, public_index=None, internal_only=False):
    paths = {"internal": Path(internal_index) if internal_index else Path(index_dir) / "internal",
             "public": Path(public_index) if public_index else Path(index_dir) / "public"}
    if internal_only:
        paths.pop("public")
    for name, path in paths.items():
        for filename in ("manifest.json", "records.jsonl", "vectors.npy"):
            if not (path / filename).is_file():
                raise ValueError(f"Index {name} thiếu {filename}: {path}")
    return {name: path.resolve() for name, path in paths.items()}


@dataclass
class KnowledgeRuntime:
    pipeline: Any
    internal: Any
    public: Any
    llm: Any
    entailment: Any
    reranker: Any
    encoder: Any
    indices: dict
    verification_llm: Any = None

    @property
    def models(self):
        planner=getattr(self.internal,'query_expander',None)
        return {"embedding": self.encoder.identity, "reranker": getattr(self.reranker, "identity", None),
                "query_translation": getattr(getattr(planner,'translator',None),'identity',None),
                "llm": getattr(self.llm, "identity", {"type": self.llm._llm_type}),
                "verification_llm": getattr(self.verification_llm, "identity", None),
                "entailment": getattr(self.entailment, "identity", None), "nli_threshold": getattr(self.entailment, "threshold", None)}


def load_runtime(paths, candidate_k=10, provider="huggingface", draft_llm=None, verification_llm=None,
                 prefer_model=False,verification_quote_selection=False,query_expander=None,context_neighbors=0,
                 internal_min_rerank_logit=None, draft_sentence_selection=False,
                 public_min_rerank_logit=None, pubmed_live=None, workflow=None, supplementation_llm=None, open_config=None,
                 a2_protocol=None, a3_protocol=None):
    if candidate_k < 3:
        raise ValueError("candidate-k phải >= 3")
    if workflow == "internal_answer_v1":
        from src.rag.internal_hybrid import InternalHybridRetriever
        from src.graph.internal_answer_pipeline import create_internal_answer_pipeline
        from src.agents.internal_answer import PROTOCOL as DEFAULT_A2_PROTOCOL
        open_cfg = open_config or {}
        encoder = LocalE5Embeddings()
        shared_reranker = LocalReranker() if (supplementation_llm is not None or open_cfg.get("internal_rerank", False)) else None
        internal = InternalHybridRetriever.from_disk(
            paths["internal"],
            encoder=encoder,
            candidate_k=candidate_k,
            reranker=shared_reranker if open_cfg.get("internal_rerank", False) else None,
            rerank_candidates=int(open_cfg.get("internal_rerank_candidates", 12)),
            max_web_articles=open_cfg.get("internal_max_web_articles"),
            use_synonyms=bool(open_cfg.get("dental_synonyms", False)),
            multi_aspect=bool(open_cfg.get("multi_aspect_retrieval", False)),
            enable_parent_child=bool(open_cfg.get("parent_child_retrieval", True)),
            max_evidence_tokens=int(open_cfg.get("internal_max_evidence_tokens", open_cfg.get("max_evidence_tokens", 3000))),
            min_rerank_logit=open_cfg.get("internal_min_rerank_logit"),
            score_drop_margin=open_cfg.get("internal_score_drop_margin"),
        )
        internal.dense_retriever._disk_index.encoder
        root = Path(__file__).resolve().parents[2]
        for relative, checksum in internal.dense_retriever._disk_index.manifest["source_files"].items():
            if file_sha256(root / relative.replace("\\", "/")) != checksum:
                raise ValueError("Corpus nội bộ đã đổi; cần tạo lại index A2: " + relative)
        llm = draft_llm if draft_llm is not None else get_llm(streaming=False, override_provider=provider)
        indices = {"internal": {"path": str(paths["internal"]), "sha256": {
            filename: file_sha256(paths["internal"] / filename) for filename in ("manifest.json", "records.jsonl", "vectors.npy")}}}
        public, supplement = None, None
        if supplementation_llm is not None:
            from src.rag.open_public import build_public
            from src.agents.open_supplement import OpenSupplementAgent
            public = build_public(paths['public'], encoder, open_cfg, root, reranker=shared_reranker)
            pubmed_translator = None
            trans_cfg = open_cfg.get('pubmed_translation') or {}
            if trans_cfg.get('enabled', False):
                from src.rag.pubmed_translator import PubMedViTranslator
                cache_rel = trans_cfg.get('cache_path') or 'data/cache/pubmed_en2vi_cache.json'
                pubmed_translator = PubMedViTranslator(
                    cache_path=root / cache_rel,
                    model=trans_cfg.get('model', 'gemini-3-8-flash'),
                    fallback_model=trans_cfg.get('fallback_model', 'deepseek-v4-1-flash-1017'),
                    timeout=float(trans_cfg.get('timeout_seconds', 45.0)),
                    rpm_per_key=int(trans_cfg.get('rpm_per_key', 8)),
                )
            supplement = OpenSupplementAgent(
                public, supplementation_llm, local_first=True,
                protocol=a3_protocol or "a3_supplement_v1",
                pubmed_translator=pubmed_translator,
            )
            indices['public'] = {'path': str(paths['public']), 'sha256': {
                f: file_sha256(paths['public']/f) for f in ('manifest.json','records.jsonl','vectors.npy')}}
        return KnowledgeRuntime(
            create_internal_answer_pipeline(
                internal, llm, supplement,
                protocol=a2_protocol or DEFAULT_A2_PROTOCOL,
                parallel_a3=bool(open_cfg.get("parallel_a2_a3", False)),
            ),
            internal, public, llm, None, shared_reranker, encoder, indices, supplementation_llm,
        )
    encoder, reranker = LocalE5Embeddings(), LocalReranker()
    internal = RerankedRetriever.from_disk(paths["internal"], reranker, encoder, candidate_k)
    public = RerankedRetriever.from_disk(paths["public"], reranker, encoder, candidate_k)
    internal.query_expander = query_expander
    internal.context_neighbors = context_neighbors
    internal.min_rerank_logit = internal_min_rerank_logit
    if public_min_rerank_logit is not None:
        public.min_rerank_logit = public_min_rerank_logit
    # Kiểm tra model/index trước khi sinh nội dung.
    for retriever in (internal, public):
        retriever.retriever.dense_retriever._disk_index.encoder
    pubmed_cfg = pubmed_live if isinstance(pubmed_live, dict) else {}
    if pubmed_cfg.get("enabled", True):
        from src.rag.public_retriever import TwoSourcePublicRetriever
        from src.rag.pubmed_live import PubMedLiveSearcher

        searcher = PubMedLiveSearcher(
            timeout_seconds=pubmed_cfg.get("timeout_seconds", 4.0),
            max_candidates=pubmed_cfg.get("max_candidates", 10),
            recent_years=pubmed_cfg.get("recent_years", 10),
            use_europepmc_fallback=pubmed_cfg.get("use_europepmc_fallback", True),
            query_translator=query_expander,
        )
        public = TwoSourcePublicRetriever(
            public,
            searcher,
            min_rerank_logit=public_min_rerank_logit,
            pubmed_min_rerank_logit=pubmed_cfg.get("min_rerank_logit", -6.0),
            priority_weight=pubmed_cfg.get("priority_weight", 0.35),
        )
    llm = draft_llm if draft_llm is not None else get_llm(streaming=False, override_provider=provider)
    entailment = LocalEntailment()
    indices = {name: {"path": str(path), "sha256": {filename: file_sha256(path / filename)
               for filename in ("manifest.json", "records.jsonl", "vectors.npy")}} for name, path in paths.items()}
    graph = create_knowledge_pipeline(internal, public, llm, entailment=entailment,
        verification_llm=verification_llm, prefer_model=prefer_model,
        verification_quote_selection=verification_quote_selection, draft_sentence_selection=draft_sentence_selection)
    return KnowledgeRuntime(graph, internal, public, llm, entailment, reranker, encoder, indices, verification_llm)
