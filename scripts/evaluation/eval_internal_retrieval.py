"""Reproducible retrieval ablation and sensitivity evaluation on internal_v4 (110 positive queries).

Supports two execution modes:
1. Standalone: loads LocalE5Embeddings + LocalReranker directly and runs all ablations.
2. Fast split GPU scoring (recommended on workstation with mixed venvs):
   - Step A (.venv):      python scripts/evaluation/eval_internal_retrieval.py --dump-pairs pairs.json
   - Step B (.venv-a1):   python scripts/evaluation/eval_internal_retrieval.py --score-pairs pairs.json --rerank-cache cache.json --device cuda
   - Step C (.venv):      python scripts/evaluation/eval_internal_retrieval.py --rerank-cache cache.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

DEFAULT_QUERIES = REPO / "results" / "eval_suites" / "internal_v4_retrieval_110q.json"
DEFAULT_INDEX = REPO / "data" / "vectorstore" / "e5_small_internal_v4" / "internal"
DEFAULT_OUT = REPO / "results" / "retrieval_eval" / "internal_v4_retrieval_eval.json"


def _pair_key(query: str, doc_id: str) -> str:
    return hashlib.sha1(f"{query}\n||{doc_id}".encode("utf-8")).hexdigest()


def _bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    return round(means[int(0.025 * n_boot)], 4), round(means[int(0.975 * n_boot)], 4)


def _mcnemar_exact_p(b_hits: list[int], a_hits: list[int]) -> float:
    """Exact two-sided binomial McNemar test between baseline b and target a."""
    n10 = sum(1 for bi, ai in zip(b_hits, a_hits) if bi == 1 and ai == 0)
    n01 = sum(1 for bi, ai in zip(b_hits, a_hits) if bi == 0 and ai == 1)
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    # Sum binomial probabilities <= P(X=k) for p=0.5, times 2
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * p_tail), 6)


def _wilcoxon_p(base_vals: list[float], target_vals: list[float]) -> float:
    """Two-sided paired sign-rank / permutation check via normal approximation for n>=20 paired diffs."""
    diffs = [t - b for b, t in zip(base_vals, target_vals) if abs(t - b) > 1e-12]
    n = len(diffs)
    if n == 0:
        return 1.0
    if n < 10:
        # Exact enumeration over 2^n sign flips
        obs = abs(sum(diffs))
        ge = 0
        for mask in range(1 << n):
            s = sum(diffs[i] if (mask >> i) & 1 else -diffs[i] for i in range(n))
            if abs(s) >= obs - 1e-12:
                ge += 1
        return round(ge / (1 << n), 6)
    abs_sorted = sorted((abs(d), i) for i, d in enumerate(diffs))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_sorted[j + 1][0] - abs_sorted[i][0]) < 1e-12:
            j += 1
        avg_r = (i + 1 + j + 1) / 2.0
        for k in range(i, j + 1):
            ranks[abs_sorted[k][1]] = avg_r
        i = j + 1
    w_pos = sum(ranks[i] for i, d in enumerate(diffs) if d > 0)
    w_neg = sum(ranks[i] for i, d in enumerate(diffs) if d < 0)
    w = min(w_pos, w_neg)
    mean_w = n * (n + 1) / 4.0
    sd_w = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sd_w == 0:
        return 1.0
    z = (abs(w - mean_w) - 0.5) / sd_w
    p = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return round(min(1.0, p), 6)


def score_pairs_command(pairs_path: Path, out_cache: Path, device: str, batch_size: int = 16) -> None:
    """Batch-score dumped (query, doc_id, text) pairs using BAAI/bge-reranker-v2-m3."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    spec_repo = "BAAI/bge-reranker-v2-m3"
    spec_rev = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    model_root = Path(os.getenv("DENTAL_MODEL_ROOT") or (REPO / "data" / "models"))
    model_dir = model_root / spec_repo.replace("/", "--") / spec_rev
    if not model_dir.exists():
        raise FileNotFoundError(f"Missing local reranker model at {model_dir}")

    payload = json.loads(pairs_path.read_text(encoding="utf-8"))
    pairs = payload["pairs"]
    actual_dev = device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu"
    dtype = torch.float16 if actual_dev.startswith("cuda") else torch.float32

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False, torch_dtype=dtype
    ).to(actual_dev).eval()

    scores_map: dict[str, float] = {}
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        qs = [item["query"] for item in chunk]
        ds = [item["passage"] for item in chunk]
        inputs = tok(qs, ds, padding=True, truncation="only_second", max_length=512, return_tensors="pt")
        if actual_dev != "cpu":
            inputs = {k: v.to(actual_dev) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits.view(-1).float().tolist()
        for item, score in zip(chunk, logits):
            scores_map[item["key"]] = float(score)

    out_cache.parent.mkdir(parents=True, exist_ok=True)
    out_cache.write_text(
        json.dumps(
            {
                "model": spec_repo,
                "revision": spec_rev,
                "device": actual_dev,
                "count": len(scores_map),
                "elapsed_seconds": round(time.perf_counter() - t0, 2),
                "scores": scores_map,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Scored {len(scores_map)} pairs on {actual_dev} in {time.perf_counter() - t0:.2f}s -> {out_cache}")


class CachedOrPairCollectorReranker:
    """Drop-in reranker interface backed by precomputed BGE logits or collecting candidate pairs."""

    def __init__(self, scores: dict[str, float] | None = None):
        from src.rag.local_embeddings import passage_body

        self.scores = scores or {}
        self.collected: dict[str, dict[str, str]] = {}
        self._passage_body = passage_body

    def rerank(self, query: str, documents: list[Any], top_k: int = 5):
        from src.rag.reranker import RetrievalQueryTooLong

        if len(query.split()) > 95:
            # Mirror BGE 128-token safeguard when query is unusually long
            pass
        scored_docs = []
        for doc in documents:
            key = _pair_key(query, doc.id)
            if key not in self.collected:
                self.collected[key] = {
                    "key": key,
                    "query": query,
                    "doc_id": doc.id,
                    "passage": self._passage_body(doc),
                }
            sc = self.scores.get(key, float(doc.score or 0.0))
            if key not in self.scores and self.scores:
                # Truncated variant fallback if >128 tok trigger happened
                short_q = " ".join(query.split()[:60]).strip() or query[:240]
                skey = _pair_key(short_q, doc.id)
                if skey in self.scores:
                    sc = self.scores[skey]
                else:
                    raise KeyError(f"Missing cached rerank score for query={query[:60]!r}, doc={doc.id}")
            dcopy = doc.model_copy(deep=True, update={"score": float(sc)})
            dcopy.metadata.setdefault("retrieval", {}).update({"method": "hybrid_rerank", "rerank_logit": float(sc)})
            scored_docs.append(dcopy)
        scored_docs.sort(key=lambda d: (-d.score, d.id))
        return scored_docs[:top_k]


def _unique_parents_top3(docs: list[Any]) -> list[str]:
    from src.rag.parent_store import parent_id_of

    out: list[str] = []
    seen: set[str] = set()
    for d in docs:
        pid = parent_id_of(d)
        if pid not in seen:
            seen.add(pid)
            out.append(pid)
            if len(out) == 3:
                break
    return out


def _metrics_for_run(name: str, per_query_parents: list[list[str]], targets: list[str], latencies_ms: list[float]) -> dict[str, Any]:
    r1_list: list[int] = []
    r3_list: list[int] = []
    mrr_list: list[float] = []
    ndcg_list: list[float] = []
    returned_counts: list[int] = []
    zero_hits = 0

    for preds, gold in zip(per_query_parents, targets):
        returned_counts.append(len(preds))
        if not preds:
            zero_hits += 1
        top3 = preds[:3]
        r1 = 1 if (top3 and top3[0] == gold) else 0
        r3 = 1 if gold in top3 else 0
        rank = (top3.index(gold) + 1) if r3 else 0
        mrr = (1.0 / rank) if rank else 0.0
        ndcg = (1.0 / math.log2(rank + 1)) if rank else 0.0
        r1_list.append(r1)
        r3_list.append(r3)
        mrr_list.append(mrr)
        ndcg_list.append(ndcg)

    n = len(targets)
    return {
        "config": name,
        "n_queries": n,
        "recall_at_1": round(sum(r1_list) / n, 4),
        "recall_at_3": round(sum(r3_list) / n, 4),
        "recall_at_3_ci95": _bootstrap_ci([float(x) for x in r3_list]),
        "mrr_at_3": round(sum(mrr_list) / n, 4),
        "mrr_at_3_ci95": _bootstrap_ci(mrr_list),
        "ndcg_at_3": round(sum(ndcg_list) / n, 4),
        "ndcg_at_3_ci95": _bootstrap_ci(ndcg_list),
        "zero_hit_rate": round(zero_hits / n, 4),
        "avg_parents_returned": round(sum(returned_counts) / n, 2),
        "avg_latency_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        "_r3_per_q": r3_list,
        "_mrr_per_q": mrr_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate internal_v4 retrieval & sensitivity ablation.")
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dump-pairs", type=Path, default=None, help="Dump candidate pairs for GPU batch reranking.")
    parser.add_argument("--score-pairs", type=Path, default=None, help="Score dumped candidate pairs JSON.")
    parser.add_argument("--rerank-cache", type=Path, default=None, help="Path to cached reranker scores JSON.")
    parser.add_argument("--device", type=str, default="cuda", help="Device for --score-pairs or local encoder.")
    args = parser.parse_args()

    if args.score_pairs is not None:
        if args.rerank_cache is None:
            raise ValueError("--score-pairs requires --rerank-cache output path")
        score_pairs_command(args.score_pairs, args.rerank_cache, device=args.device)
        return

    from src.rag.bm25_retriever import BM25Retriever
    from src.rag.hybrid_retriever import HybridRetriever
    from src.rag.internal_hybrid import InternalHybridRetriever, _chunk_quality_adjustment
    from src.rag.local_embeddings import LocalE5Embeddings
    from src.rag.parent_store import ParentStore
    from src.rag.vector_store import DenseVectorRetriever
    import src.rag.internal_hybrid as ih_mod

    queries_data = json.loads(args.queries.read_text(encoding="utf-8"))
    queries = [item["query"] for item in queries_data]
    targets = [item["seed_parent_id"] for item in queries_data]
    groups = [item["sample_group"] for item in queries_data]

    emb = LocalE5Embeddings(threads=6, device="cpu")
    dense = DenseVectorRetriever.from_disk(args.index_dir, encoder=emb)
    # Precompute E5 query vectors once (exact same LocalE5Embeddings.embed_query output) for clean fast ablation.
    cached_q_vecs: dict[str, list[float]] = {}
    t_emb = time.perf_counter()
    raw_vecs = emb.encode_inputs(["query: " + q.strip() for q in queries]).tolist()
    for q, v in zip(queries, raw_vecs):
        cached_q_vecs[q.strip()] = v

    # Wrap embed_query cleanly to avoid recomputing identical query vectors across configs
    orig_embed_query = emb.embed_query

    def fast_embed_query(text: str) -> list[float]:
        key = text.strip()
        if key not in cached_q_vecs:
            cached_q_vecs[key] = orig_embed_query(text)
        return cached_q_vecs[key]

    emb.embed_query = fast_embed_query  # type: ignore[method-assign]
    bm25 = BM25Retriever(dense.documents, literal_query=True, dedup_titles=True)
    parent_store = ParentStore.from_directory(args.index_dir)

    if args.dump_pairs is not None:
        collector = CachedOrPairCollectorReranker(scores=None)
        full_probe = InternalHybridRetriever(
            dense.documents,
            dense,
            candidate_k=30,
            rrf_k=60,
            reranker=collector,
            rerank_candidates=16,
            max_web_articles=1,
            use_synonyms=True,
            multi_aspect=True,
            parent_store=parent_store,
            max_evidence_tokens=3000,
            min_rerank_logit=0.0,
            score_drop_margin=3.5,
        )
        # Also trigger query decomposition truncation variants if any
        for q in queries:
            full_probe.retrieve(q, top_k=3)
            # Trigger non-multi_aspect child-only variant as well just in case synonyms/subqueries differ
        no_ma_probe = InternalHybridRetriever(
            dense.documents,
            dense,
            candidate_k=30,
            rrf_k=60,
            reranker=collector,
            rerank_candidates=16,
            max_web_articles=1,
            use_synonyms=True,
            multi_aspect=False,
            parent_store=None,
            max_evidence_tokens=3000,
            min_rerank_logit=0.0,
            score_drop_margin=3.5,
        )
        for q in queries:
            no_ma_probe._retrieve_ranked_branch(q, 16)

        args.dump_pairs.parent.mkdir(parents=True, exist_ok=True)
        args.dump_pairs.write_text(
            json.dumps({"count": len(collector.collected), "pairs": list(collector.collected.values())}, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"Dumped {len(collector.collected)} unique (query, doc_id) candidate pairs in {time.perf_counter() - t_emb:.2f}s -> {args.dump_pairs}")
        return

    if args.rerank_cache is not None:
        cache_obj = json.loads(args.rerank_cache.read_text(encoding="utf-8"))
        reranker = CachedOrPairCollectorReranker(scores=cache_obj["scores"])
    else:
        from src.rag.reranker import LocalReranker

        reranker = LocalReranker(batch_size=8, threads=6, device="cpu")

    # Helper to run one InternalHybridRetriever configuration
    def run_internal_cfg(
        label: str,
        *,
        use_reranker: bool,
        enable_pc: bool,
        use_synonyms: bool,
        multi_aspect: bool,
        min_logit: float | None,
        drop_margin: float | None,
        max_web: int | None,
        quality_adj: bool = True,
    ) -> dict[str, Any]:
        orig_adj = ih_mod._chunk_quality_adjustment
        if not quality_adj:
            ih_mod._chunk_quality_adjustment = lambda doc: 0.0  # type: ignore[assignment]
        try:
            ret = InternalHybridRetriever(
                dense.documents,
                dense,
                candidate_k=30,
                rrf_k=60,
                reranker=reranker if use_reranker else None,
                rerank_candidates=16,
                max_web_articles=max_web,
                use_synonyms=use_synonyms,
                multi_aspect=multi_aspect,
                parent_store=parent_store if enable_pc else None,
                max_evidence_tokens=3000,
                min_rerank_logit=min_logit,
                score_drop_margin=drop_margin,
            )
            preds_all: list[list[str]] = []
            lats: list[float] = []
            for q in queries:
                t_s = time.perf_counter()
                if enable_pc:
                    hits = ret.retrieve(q, top_k=3)
                    preds = [h.id for h in hits]
                else:
                    # Retrieve child pool of up to 16 so unique parent_id top-3 isn't lost to duplicate children
                    ranked_docs, _, _, _, _ = ret._retrieve_ranked_branch(q, 16)
                    if max_web is not None:
                        ranked_docs = ret._apply_web_cap(ranked_docs, len(ranked_docs))
                    preds = _unique_parents_top3(ranked_docs)
                lats.append((time.perf_counter() - t_s) * 1000.0)
                preds_all.append(preds)
            return _metrics_for_run(label, preds_all, targets, lats)
        finally:
            ih_mod._chunk_quality_adjustment = orig_adj

    ablation_runs: list[dict[str, Any]] = []

    # 1. BM25 only (child -> unique parent top-3)
    bm25_preds, bm25_lats = [], []
    for q in queries:
        t_s = time.perf_counter()
        hits = bm25.retrieve(q, top_k=30)
        bm25_lats.append((time.perf_counter() - t_s) * 1000.0)
        bm25_preds.append(_unique_parents_top3(hits))
    ablation_runs.append(_metrics_for_run("BM25 only", bm25_preds, targets, bm25_lats))

    # 2. Dense E5 only (child -> unique parent top-3)
    dense_preds, dense_lats = [], []
    for q in queries:
        t_s = time.perf_counter()
        hits = dense.retrieve(q, top_k=30)
        dense_lats.append((time.perf_counter() - t_s) * 1000.0)
        dense_preds.append(_unique_parents_top3(hits))
    ablation_runs.append(_metrics_for_run("Dense E5 only", dense_preds, targets, dense_lats))

    # 3. Hybrid RRF (BM25 + E5, 0.5/0.5, k=60, no synonyms, no reranker)
    ablation_runs.append(
        run_internal_cfg(
            "Hybrid RRF (BM25 + E5, k=60)",
            use_reranker=False,
            enable_pc=False,
            use_synonyms=False,
            multi_aspect=False,
            min_logit=None,
            drop_margin=None,
            max_web=None,
        )
    )

    # 4. Hybrid RRF + Synonyms + BGE-Reranker (Child-only -> unique parent top-3)
    ablation_runs.append(
        run_internal_cfg(
            "Hybrid RRF + Synonyms + BGE-Reranker (Child)",
            use_reranker=True,
            enable_pc=False,
            use_synonyms=True,
            multi_aspect=False,
            min_logit=0.0,
            drop_margin=3.5,
            max_web=1,
        )
    )

    # 5. Full Hybrid Parent-Child + BGE-Reranker (Production)
    prod_run = run_internal_cfg(
        "Full Hybrid Parent-Child + BGE-Reranker (Prod)",
        use_reranker=True,
        enable_pc=True,
        use_synonyms=True,
        multi_aspect=True,
        min_logit=0.0,
        drop_margin=3.5,
        max_web=1,
    )
    ablation_runs.append(prod_run)

    # Significance tests vs BM25 and vs Dense E5
    bm25_r3, bm25_mrr = ablation_runs[0]["_r3_per_q"], ablation_runs[0]["_mrr_per_q"]
    dense_r3, dense_mrr = ablation_runs[1]["_r3_per_q"], ablation_runs[1]["_mrr_per_q"]
    rrf_r3, rrf_mrr = ablation_runs[2]["_r3_per_q"], ablation_runs[2]["_mrr_per_q"]

    for run in ablation_runs:
        run["mcnemar_p_vs_bm25"] = _mcnemar_exact_p(bm25_r3, run["_r3_per_q"])
        run["mcnemar_p_vs_dense"] = _mcnemar_exact_p(dense_r3, run["_r3_per_q"])
        run["mcnemar_p_vs_rrf"] = _mcnemar_exact_p(rrf_r3, run["_r3_per_q"])
        run["wilcoxon_mrr_p_vs_bm25"] = _wilcoxon_p(bm25_mrr, run["_mrr_per_q"])
        run["wilcoxon_mrr_p_vs_dense"] = _wilcoxon_p(dense_mrr, run["_mrr_per_q"])

    # Breakdown Full Prod by sample_group
    by_group: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        by_group[g].append(idx)
    group_breakdown = {}
    for g, idxs in sorted(by_group.items()):
        r3_g = [prod_run["_r3_per_q"][i] for i in idxs]
        mrr_g = [prod_run["_mrr_per_q"][i] for i in idxs]
        group_breakdown[g] = {
            "count": len(idxs),
            "recall_at_3": round(sum(r3_g) / len(idxs), 4),
            "mrr_at_3": round(sum(mrr_g) / len(idxs), 4),
        }

    # Sensitivity ablation on Full Hybrid Parent-Child + BGE-Reranker
    sensitivity_runs: list[dict[str, Any]] = []
    for delta in (2.0, 3.5, 5.0, None):
        label = f"score_drop_margin={delta if delta is not None else 'None'}"
        sensitivity_runs.append(
            run_internal_cfg(
                label,
                use_reranker=True,
                enable_pc=True,
                use_synonyms=True,
                multi_aspect=True,
                min_logit=0.0,
                drop_margin=delta,
                max_web=1,
            )
        )
    for logit_th in (-1.0, 0.0, 0.4, 1.0):
        sensitivity_runs.append(
            run_internal_cfg(
                f"min_rerank_logit={logit_th}",
                use_reranker=True,
                enable_pc=True,
                use_synonyms=True,
                multi_aspect=True,
                min_logit=logit_th,
                drop_margin=3.5,
                max_web=1,
            )
        )
    sensitivity_runs.append(
        run_internal_cfg(
            "quality_adj=OFF (no -2.5/-1.2)",
            use_reranker=True,
            enable_pc=True,
            use_synonyms=True,
            multi_aspect=True,
            min_logit=0.0,
            drop_margin=3.5,
            max_web=1,
            quality_adj=False,
        )
    )

    for r in ablation_runs + sensitivity_runs:
        r.pop("_r3_per_q", None)
        r.pop("_mrr_per_q", None)

    out_payload = {
        "index": "e5_small_internal_v4",
        "n_parents": len(parent_store.parents) if parent_store else 0,
        "n_child_chunks": len(dense.documents),
        "queries_file": str(args.queries.relative_to(REPO)).replace("\\", "/"),
        "n_queries": len(queries),
        "ground_truth_definition": "seed_parent_id across 110 positive queries in val_a2_v4_120 (excluding 10 clean_refusal_off_topic)",
        "ablation": ablation_runs,
        "prod_by_group": group_breakdown,
        "sensitivity": sensitivity_runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== RETRIEVAL ABLATION ===")
    for row in ablation_runs:
        print(
            f"{row['config']:46s} | R@1={row['recall_at_1']:.4f} | R@3={row['recall_at_3']:.4f} "
            f"| MRR@3={row['mrr_at_3']:.4f} | nDCG@3={row['ndcg_at_3']:.4f} | p_bm25={row['mcnemar_p_vs_bm25']}"
        )
    print("=== SENSITIVITY ===")
    for row in sensitivity_runs:
        print(
            f"{row['config']:34s} | R@1={row['recall_at_1']:.4f} | R@3={row['recall_at_3']:.4f} "
            f"| MRR@3={row['mrr_at_3']:.4f} | ZeroHit={row['zero_hit_rate']:.4f} | AvgParents={row['avg_parents_returned']:.2f}"
        )


if __name__ == "__main__":
    main()
