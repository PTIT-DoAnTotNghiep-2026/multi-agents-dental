"""Build A3's BYT hybrid index and on-demand PubMed search."""
import threading
from pathlib import Path
from src.rag.reranked_retriever import RerankedRetriever
from src.rag.public_retriever import TwoSourcePublicRetriever
from src.rag.pubmed_live import PubMedLiveSearcher


class LazyQueryTranslator:
    def __init__(self, directory):
        self.directory, self.planner = directory, None
        self._lock = threading.RLock()

    def __call__(self, text):
        with self._lock:
            if self.planner is None:
                from src.rag.bilingual_queries import BilingualQueries, NllbTranslator
                self.planner = BilingualQueries(NllbTranslator(self.directory))
        result = self.planner(text)
        english = next((q['text'] for q in result['queries'] if q['language'] == 'en'), None)
        if not english:
            raise ValueError('Không dịch được câu hỏi sang tiếng Anh để tìm PubMed')
        return english


def build_public(directory, encoder, config, root, *, reranker=None):
    from src.rag.reranker import LocalReranker
    if reranker is None:
        reranker = LocalReranker()
    local = RerankedRetriever.from_disk(
        directory,
        reranker,
        encoder,
        config.get('public_candidate_k', 8),
        use_synonyms=bool(config.get('dental_synonyms', False)),
        multi_aspect=bool(config.get('multi_aspect_retrieval', False)),
        enable_parent_child=bool(config.get('parent_child_retrieval', True)),
        max_evidence_tokens=int(config.get('max_evidence_tokens', 3000)),
    )
    index = local.retriever.dense_retriever._disk_index
    index.encoder
    from src.rag.local_embeddings import file_sha256
    for path, sha in index.manifest['source_files'].items():
        if file_sha256(Path(root)/path.replace("\\", "/")) != sha:
            raise ValueError('Kho Bộ Y tế khác index: ' + path)
    if any(d.metadata.get('source') != 'byt' or d.metadata.get('warehouse') != 'public' for d in local.documents):
        raise ValueError('A3 BYT index chứa nguồn ngoài Bộ Y tế')
    cfg = config.get('pubmed_live', {})
    translator = LazyQueryTranslator(Path(root)/config['query_translation_dir'])
    searcher = PubMedLiveSearcher(timeout_seconds=cfg.get('timeout_seconds',12),
        max_candidates=cfg.get('max_candidates',5), query_translator=translator,
        recent_years=cfg.get('recent_years',10), use_europepmc_fallback=cfg.get('use_europepmc_fallback',True)) if cfg.get('enabled',True) else None
    return TwoSourcePublicRetriever(local, searcher,
        min_rerank_logit=config.get('public_min_rerank_logit',.4),
        pubmed_min_rerank_logit=cfg.get('min_rerank_logit',0.0),
        priority_weight=float(cfg.get('priority_weight', 0.35)))
