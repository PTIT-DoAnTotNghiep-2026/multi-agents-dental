"""Stage 1c: Assemble real InternalHybridRetriever Parent bundles (<= 3000 E5 tokens) using CUDA-cached rerank scores."""
from __future__ import annotations

import os

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
OUT = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a2_dataset_v4_parent_child")
sys.path.insert(0, str(REPO))

from src.agents.contracts import evidence_bundle  # noqa: E402
from src.rag.internal_hybrid import InternalHybridRetriever, _chunk_quality_adjustment  # noqa: E402
from src.rag.parent_store import ParentStore, parent_id_of  # noqa: E402
from src.rag.query_decomposition import merge_round_robin  # noqa: E402
from src.rag.vector_store import DenseVectorRetriever  # noqa: E402

SEED = 20261125
INTERNAL_INDEX = REPO / "data/vectorstore/e5_small_internal_v4/internal"

# Target bundle buffers (~1.15x final quota for Stage 3 audit headroom)
TRAIN_BUNDLE_CAP = {
    "multi_parent_deep_synthesis": 635,
    "direct_long_parent_full": 445,
    "cross_doc_entity_isolation": 375,
    "partial_two_part_answer": 315,
    "synonym_and_uncertainty_anti_false_refusal": 255,
    "clean_refusal_off_topic": 215,
    "conversational_followup_resolved": 115,
}
VAL_BUNDLE_CAP = {
    "multi_parent_deep_synthesis": 38,
    "direct_long_parent_full": 27,
    "cross_doc_entity_isolation": 24,
    "partial_two_part_answer": 20,
    "synonym_and_uncertainty_anti_false_refusal": 17,
    "clean_refusal_off_topic": 12,
    "conversational_followup_resolved": 8,
}


def score_and_select_parents(
    row: dict[str, Any],
    doc_by_id: dict[str, Any],
    parent_store: ParentStore,
    rerank_scores: dict[str, float],
    *,
    min_logit: float = 0.0,
    score_drop_margin: float = 3.5,
    max_evidence_tokens: int = 3000,
    max_web_articles: int = 1,
    top_k: int = 3,
) -> list[Any]:
    branches_info = row["branches_info"]
    if len(branches_info) > 1:
        branch_lists = []
        for bi in branches_info:
            best_by_id = {}
            cands = [doc_by_id[cid] for cid in bi["pool_ids"] if cid in doc_by_id]
            for v_idx, q_text in enumerate(bi["variants"]):
                target = cands if v_idx == 0 else [d for d in cands if best_by_id[d.id].score < 3.0]
                for doc in target:
                    sc = rerank_scores.get(f"{q_text}\t{doc.id}", -99.0)
                    prev = best_by_id.get(doc.id)
                    if prev is None or sc > prev.score:
                        d_copy = doc.model_copy(deep=True, update={"score": sc})
                        d_copy.metadata.setdefault("retrieval", {})["rerank_logit"] = sc
                        best_by_id[doc.id] = d_copy
            ordered = list(best_by_id.values())
            if len(ordered) > 3:
                ordered.sort(key=lambda d: (-(d.score + _chunk_quality_adjustment(d)), d.id))
            else:
                ordered.sort(key=lambda d: (-d.score, d.id))
            kept = [d for d in ordered if float(d.score) >= min_logit]
            if kept and score_drop_margin is not None:
                top_sc = float(kept[0].score)
                kept = [d for d in kept if float(d.score) >= top_sc - score_drop_margin]
            kept = parent_store.expand_to_parents(kept, top_k=max(top_k * 2, 6), max_evidence_tokens=0, max_web_articles=None)
            branch_lists.append(kept)
        merged = merge_round_robin(branch_lists, max(top_k * 3, 9), max_web_articles=None)
        return parent_store.apply_budget(merged, top_k=top_k, max_evidence_tokens=max_evidence_tokens, max_web_articles=max_web_articles)

    bi = branches_info[0]
    best_by_id = {}
    cands = [doc_by_id[cid] for cid in bi["pool_ids"] if cid in doc_by_id]
    for v_idx, q_text in enumerate(bi["variants"]):
        target = cands if v_idx == 0 else [d for d in cands if best_by_id[d.id].score < 3.0]
        for doc in target:
            sc = rerank_scores.get(f"{q_text}\t{doc.id}", -99.0)
            prev = best_by_id.get(doc.id)
            if prev is None or sc > prev.score:
                d_copy = doc.model_copy(deep=True, update={"score": sc})
                d_copy.metadata.setdefault("retrieval", {})["rerank_logit"] = sc
                best_by_id[doc.id] = d_copy
    ordered = list(best_by_id.values())
    if len(ordered) > 3:
        ordered.sort(key=lambda d: (-(d.score + _chunk_quality_adjustment(d)), d.id))
    else:
        ordered.sort(key=lambda d: (-d.score, d.id))
    kept = [d for d in ordered if float(d.score) >= min_logit]
    if kept and score_drop_margin is not None:
        top_sc = float(kept[0].score)
        kept = [d for d in kept if float(d.score) >= top_sc - score_drop_margin]
    return parent_store.expand_to_parents(kept, top_k=top_k, max_evidence_tokens=max_evidence_tokens, max_web_articles=max_web_articles)


def main() -> None:
    rng = random.Random(SEED)
    clean_rows = [json.loads(l) for l in (OUT / "stage1_questions_clean.jsonl").read_text("utf-8").splitlines() if l.strip()]
    rerank_scores: dict[str, float] = json.loads((OUT / "stage1_rerank_scores.json").read_text("utf-8"))
    split_manifest = json.loads((OUT / "split_manifest.json").read_text("utf-8"))
    train_pid_set = set(split_manifest["train_parent_ids"])
    val_pid_set = set(split_manifest["val_parent_ids"])

    # Load chunk docs & ParentStore without loading heavy neural models
    dense = DenseVectorRetriever.from_disk(INTERNAL_INDEX, encoder=None)
    doc_by_id = {d.id: d for d in dense.documents}
    parent_store = ParentStore.from_directory(INTERNAL_INDEX)
    assert parent_store is not None

    train_out: list[dict[str, Any]] = []
    val_out: list[dict[str, Any]] = []
    train_counts: Counter[str] = Counter()
    val_counts: Counter[str] = Counter()
    skipped: Counter[str] = Counter()

    # Deterministic shuffled pass so we keep balanced representation across books
    rng.shuffle(clean_rows)

    for row in clean_rows:
        sp = row["split"]
        sg = row["skill_group"]
        cap = TRAIN_BUNDLE_CAP[sg] if sp == "train" else VAL_BUNDLE_CAP[sg]
        cur_cnt = train_counts[sg] if sp == "train" else val_counts[sg]
        if cur_cnt >= cap:
            continue

        min_l = -3.0 if sg == "clean_refusal_off_topic" else 0.0
        selected = score_and_select_parents(
            row, doc_by_id, parent_store, rerank_scores,
            min_logit=min_l, score_drop_margin=3.5, max_evidence_tokens=3000, max_web_articles=1, top_k=3,
        )

        # Strict isolation: keep train bundles away from held-out val parents so val stays genuinely unseen!
        if sp == "train":
            selected = [d for d in selected if parent_id_of(d) not in val_pid_set]
        else:
            if row["seed_parent_id"] not in val_pid_set:
                skipped["val_seed_not_in_val"] += 1
                continue

        # For multi_parent_deep_synthesis, widen score_drop_margin to 6.0 (keeping min_logit=0.0) if #1 is very high and starved #2/#3
        if sg == "multi_parent_deep_synthesis" and len(selected) < 2:
            sel_wide = score_and_select_parents(
                row, doc_by_id, parent_store, rerank_scores,
                min_logit=0.0, score_drop_margin=6.0, max_evidence_tokens=3000, max_web_articles=1, top_k=3,
            )
            if sp == "train":
                sel_wide = [d for d in sel_wide if parent_id_of(d) not in val_pid_set]
            if len(sel_wide) >= 2:
                selected = sel_wide

        # Fallback: if clean_refusal_off_topic got 0 parents even at -3.0, relax to -12.0 so model gets real negative chunks
        if sg == "clean_refusal_off_topic" and not selected:
            sel2 = score_and_select_parents(
                row, doc_by_id, parent_store, rerank_scores,
                min_logit=-12.0, score_drop_margin=8.0, max_evidence_tokens=3000, max_web_articles=1, top_k=2,
            )
            if sp == "train":
                sel2 = [d for d in sel2 if parent_id_of(d) not in val_pid_set]
            selected = sel2

        if not selected:
            skipped[f"{sg}_empty"] += 1
            continue

        tot_tokens = sum(int(d.metadata.get("token_count", 0)) for d in selected)
        if sg == "multi_parent_deep_synthesis" and (len(selected) < 2 or tot_tokens < 700):
            skipped["multi_too_thin"] += 1
            continue

        if sg == "cross_doc_entity_isolation":
            # Ensure >= 2 distinct parents; if retriever returned only 1, pull top different-doc candidate from Stage-1 pool
            if len(selected) < 2:
                extra = score_and_select_parents(
                    row, doc_by_id, parent_store, rerank_scores,
                    min_logit=-4.0, score_drop_margin=8.0, max_evidence_tokens=3000, max_web_articles=1, top_k=3,
                )
                if sp == "train":
                    extra = [d for d in extra if parent_id_of(d) not in val_pid_set]
                selected = extra
            if len(selected) < 2:
                skipped["isolation_single_parent"] += 1
                continue
            # Shuffle [I1..I3] position on 50% of isolation bundles so A2 reads content instead of memorizing [I1]=correct
            if rng.random() < 0.5:
                rng.shuffle(selected)

        # Ensure seed parent isn't completely absent for direct/synonym/partial if score_drop omitted it—actually real retrieval IS great,
        # except for positive groups we prefer seed_parent_id in selected or at least strong logit >= 0.5
        if sg in ("direct_long_parent_full", "synonym_and_uncertainty_anti_false_refusal", "partial_two_part_answer"):
            top_sc = float(selected[0].score)
            if row["seed_parent_id"] not in [d.id for d in selected] and top_sc < 0.5:
                skipped[f"{sg}_low_score_offseed"] += 1
                continue

        evs = evidence_bundle(selected, "I", "internal")
        rec = {
            "sample_id": row["sample_id"],
            "split": sp,
            "sample_group": sg,
            "seed_parent_id": row["seed_parent_id"],
            "seed_book": row["seed_book"],
            "question": row["question"],
            "prior_question": row["prior_question"],
            "retrieval_query": row["retrieval_query"],
            "max_eval_cosine": row["max_eval_cosine"],
            "n_sources": len(evs),
            "total_e5_tokens": tot_tokens,
            "evidence": [e.model_dump() for e in evs],
        }
        if sp == "train":
            train_out.append(rec)
            train_counts[sg] += 1
        else:
            val_out.append(rec)
            val_counts[sg] += 1

    (OUT / "stage1_bundles_train.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_out),
        encoding="utf-8",
    )
    (OUT / "stage1_bundles_val.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in val_out),
        encoding="utf-8",
    )
    print(f"Stage 1c COMPLETE:", flush=True)
    print(f"  Train bundles: {len(train_out)} -> {dict(sorted(train_counts.items()))}", flush=True)
    print(f"  Val   bundles: {len(val_out)}   -> {dict(sorted(val_counts.items()))}", flush=True)
    print(f"  Skipped      : {dict(skipped)}", flush=True)


if __name__ == "__main__":
    main()
