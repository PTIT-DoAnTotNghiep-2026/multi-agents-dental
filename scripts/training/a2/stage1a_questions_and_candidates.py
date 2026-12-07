"""Stage 1a: Stratified Parent split, CoArena question generation across all 839 internal_v4 Parents,
E5 leakage/dedup filtering (cosine < 0.80 vs 30-conv eval suite), and Stage-1 hybrid candidate collection.
"""
from __future__ import annotations

import os

import json
import random
import re
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a2_dataset_v4_parent_child")
EVAL_SUITE_DIR = Path(str(Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a1_dataset_v5/scripts"))
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(EVAL_SUITE_DIR))

from eval_30conv_suite import CONVERSATIONS_30  # noqa: E402
from src.rag.dental_synonyms import expand_dental_synonyms  # noqa: E402
from src.rag.internal_hybrid import InternalHybridRetriever  # noqa: E402
from src.rag.local_embeddings import LocalE5Embeddings  # noqa: E402
from src.rag.parent_store import parent_id_of  # noqa: E402
from src.rag.query_decomposition import split_broad_subqueries  # noqa: E402
from src.training.coarena_client import CoarenaClient  # noqa: E402

SEED = 20261125
PARENTS_PATH = REPO / "data/processed/internal_v4/corpus/parents.jsonl"
INTERNAL_INDEX = REPO / "data/vectorstore/e5_small_internal_v4/internal"

# Oversampled (~1.30x train, ~1.40x val) targets so post-leakage & Stage-3 audit comfortably meets exact quotas.
TRAIN_TARGETS = {
    "multi_parent_deep_synthesis": 720,
    "direct_long_parent_full": 500,
    "cross_doc_entity_isolation": 425,
    "partial_two_part_answer": 360,
    "synonym_and_uncertainty_anti_false_refusal": 290,
    "clean_refusal_off_topic": 240,
    "conversational_followup_resolved": 135,
}
VAL_TARGETS = {
    "multi_parent_deep_synthesis": 45,
    "direct_long_parent_full": 31,
    "cross_doc_entity_isolation": 28,
    "partial_two_part_answer": 23,
    "synonym_and_uncertainty_anti_false_refusal": 20,
    "clean_refusal_off_topic": 14,
    "conversational_followup_resolved": 9,
}

SKILL_INSTRUCTIONS = {
    "multi_parent_deep_synthesis": (
        "Sinh 1 câu hỏi nha khoa tổng hợp đa khía cạnh (vd định nghĩa + nguyên nhân + triệu chứng + điều trị/biến chứng, "
        "hoặc phân loại + quy trình thực hiện + chống chỉ định) bám chủ đề của Parent chính sao cho cần đọc nhiều đoạn tài liệu để trả lời sâu và đủ bước."
    ),
    "direct_long_parent_full": (
        "Sinh 1 câu hỏi lâm sàng trực diện, tự nhiên (không quá ngắn) hỏi sâu về nội dung chính của Parent này (các bước kỹ thuật, phân loại, tiêu chí, chỉ định hoặc chống chỉ định)."
    ),
    "cross_doc_entity_isolation": (
        "Sinh 1 câu hỏi nhắm CHÍNH XÁC vào một đối tượng/bệnh/lứa tuổi/vật liệu cụ thể trong Parent này (vd phân biệt rõ răng sữa vs răng vĩnh viễn, hoặc một thể bệnh/vật liệu cụ thể) để thử khả năng không bị nhầm với bệnh/đối tượng gần giống."
    ),
    "partial_two_part_answer": (
        "Sinh 1 câu hỏi gồm ĐÚNG 2 vế rõ ràng: Vế 1 có thông tin đầy đủ trong Parent này; Vế 2 hỏi thêm một chi tiết thực tế KHÔNG CÓ trong đoạn văn (vd chi phí tại phòng khám, liều thuốc kê đơn cụ thể cho bệnh nhân, thời gian bảo hành, hoặc một khía cạnh không hề nhắc tới)."
    ),
    "synonym_and_uncertainty_anti_false_refusal": (
        "Sinh 1 câu hỏi dùng từ đồng nghĩa ngôn ngữ người bệnh/vùng miền so với thuật ngữ trong Parent (vd hỏi 'viêm nướu/chảy máu chân răng' nếu bài viết 'viêm lợi', 'vôi răng' vs 'cao răng', 'hàn răng' vs 'trám răng', 'nhiệt miệng' vs 'loét áp-tơ', 'răng số 8' vs 'răng khôn', 'chỉnh nha' vs 'niềng răng') HOẶC nếu Parent có ghi 'chưa rõ nguyên nhân'/nguyên tắc chung thì hỏi thẳng về nguyên nhân/nguyên tắc đó."
    ),
    "clean_refusal_off_topic": (
        "Sinh 1 câu hỏi nha khoa thực tế liên quan sơ qua đến chủ đề Parent nhưng hỏi một thông tin hoàn toàn KHÔNG CÓ trong đoạn này (vd bảng giá dịch vụ, kê đơn kháng sinh theo cân nặng, lịch bảo hành, hoặc một kỹ thuật/bệnh khác không được đề cập)."
    ),
    "conversational_followup_resolved": (
        "Sinh CẶP câu hỏi hội thoại nối tiếp: `prior_question` là câu hỏi nha khoa ban đầu nêu rõ bệnh/thủ thuật của Parent, và `question` (lượt sau) là câu hỏi nối ngắn dùng đại từ ('bệnh này', 'nó', 'cách trên', 'trường hợp trẻ em thì sao', 'biến chứng thế nào?'). Đồng thời cung cấp `retrieval_query` là câu hỏi đầy đủ đã giải ngữ cảnh."
    ),
}

GEN_SYSTEM = """Bạn là bác sĩ Răng Hàm Mặt đang xây dựng câu hỏi lâm sàng tiếng Việt tự nhiên cho hệ thống hỏi đáp nha khoa.
Đầu vào là 1 đoạn tài liệu gốc (`title` + `content`) và danh sách `tasks` (mỗi task có `task_id` và `skill_group` kèm hướng dẫn cụ thể).
Yêu cầu bắt buộc:
- Câu hỏi phải hoàn toàn tự nhiên như người bệnh hoặc sinh viên nha khoa hỏi thật, KHÔNG chép y nguyên tiêu đề, KHÔNG nhắc "theo đoạn văn" hay "tài liệu trên".
- Các câu hỏi trong cùng 1 Parent phải hỏi về các khía cạnh KHÁC NHAU của bài, KHÔNG trùng lặp ý.
- Đối với mọi skill KHÁC `conversational_followup_resolved`, để `prior_question=""` và `retrieval_query=""`.
- Trả về ĐÚNG 1 JSON object hợp lệ có cấu trúc:
{
  "items": [
    {
      "task_id": "...",
      "skill_group": "...",
      "question": "Câu hỏi tiếng Việt hoàn chỉnh...",
      "prior_question": "",
      "retrieval_query": ""
    }
  ]
}"""


def build_stratified_split(parents: list[dict[str, Any]]) -> tuple[set[str], set[str], dict[str, Any]]:
    """Hold out ~9.5% of Parents per book (grouped by chapter_id where multi-part, keeping major single-chapter held out cleanly)."""
    rng = random.Random(SEED)
    by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in parents:
        by_book[p["book"]].append(p)

    train_ids: set[str] = set()
    val_ids: set[str] = set()
    book_stats: dict[str, dict[str, int]] = {}

    for book in sorted(by_book):
        plist = list(by_book[book])
        # Group by chapter_id so sibling parts of the same short chapter tend to stay together when small,
        # while capping any single chapter chunk in val to keep diversity across chapters.
        by_chap: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for p in plist:
            by_chap[f"{book}::{p['chapter_id']}"].append(p)
        chaps = list(by_chap.values())
        rng.shuffle(chaps)
        target_val = max(4, round(len(plist) * 0.095))
        b_val: list[str] = []
        b_tr: list[str] = []
        # Pick 1-3 parents from held-out chapters until target_val reached
        for group in chaps:
            rng.shuffle(group)
            if len(b_val) < target_val:
                take = min(len(group), max(1, min(3, target_val - len(b_val))))
                # To ensure zero chapter leakage for smaller chapters, take whole group if <=3 and fits, else sample standalone parent_ids
                if len(group) <= 3 and len(b_val) + len(group) <= target_val + 1:
                    b_val.extend(x["parent_id"] for x in group)
                else:
                    b_val.extend(x["parent_id"] for x in group[:take])
                    b_tr.extend(x["parent_id"] for x in group[take:])
            else:
                b_tr.extend(x["parent_id"] for x in group)
        val_ids.update(b_val)
        train_ids.update(b_tr)
        book_stats[book] = {"total": len(plist), "train": len(b_tr), "val": len(b_val)}

    assert not (train_ids & val_ids), "Train/val overlap!"
    assert len(train_ids) + len(val_ids) == len(parents)
    return train_ids, val_ids, book_stats


def assign_tasks(
    parents: list[dict[str, Any]],
    targets: dict[str, int],
    split_name: str,
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + (0 if split_name == "train" else 999))
    pool_parents = list(parents)
    rng.shuffle(pool_parents)
    # Prefer longer textbook parents for deep multi/direct/isolation tasks, while giving every parent >= 1 task
    long_parents = [p for p in pool_parents if p["e5_tokens"] >= 450]
    if len(long_parents) < len(pool_parents) // 2:
        long_parents = pool_parents

    per_parent_tasks: dict[str, list[tuple[str, str]]] = defaultdict(list)
    tid = 0
    # Flatten required skill slots and distribute round-robin across parents
    all_slots: list[str] = []
    for sg, cnt in targets.items():
        all_slots.extend([sg] * cnt)
    rng.shuffle(all_slots)

    idx_long = 0
    idx_all = 0
    for sg in all_slots:
        tid += 1
        if sg in ("multi_parent_deep_synthesis", "direct_long_parent_full", "partial_two_part_answer"):
            p = long_parents[idx_long % len(long_parents)]
            idx_long += 1
        else:
            p = pool_parents[idx_all % len(pool_parents)]
            idx_all += 1
        per_parent_tasks[p["parent_id"]].append((f"{split_name}_{tid:04d}", sg))

    p_map = {p["parent_id"]: p for p in parents}
    batches = []
    # Split any parent with >4 tasks into chunks of 3-4 so every prompt stays small & focused
    for pid, tlist in sorted(per_parent_tasks.items()):
        p = p_map[pid]
        for start in range(0, len(tlist), 4):
            sub = tlist[start : start + 4]
            batches.append({"split": split_name, "parent": p, "tasks": sub, "batch_id": f"{pid}#{start//4}"})
    return batches


def gen_one_batch(client: CoarenaClient, batch: dict[str, Any]) -> list[dict[str, Any]]:
    p = batch["parent"]
    tasks = batch["tasks"]
    user_payload = {
        "parent_id": p["parent_id"],
        "book": p["book"],
        "title": p["title"],
        "content": p["content"],
        "tasks": [
            {"task_id": tid, "skill_group": sg, "instruction": SKILL_INSTRUCTIONS[sg]}
            for tid, sg in tasks
        ],
    }
    parsed, model_used = client.chat_json(
        [
            {"role": "system", "content": GEN_SYSTEM},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        model="gemini-3-8-flash",
        fallback_model="gemini-3-8-flash",
        temperature=0.55,
        max_tokens=1600,
        max_retries=8,
    )
    items = parsed.get("items") or []
    task_map = dict(tasks)
    out = []
    for item in items:
        tid = str(item.get("task_id") or "").strip()
        if tid not in task_map:
            continue
        sg = task_map[tid]
        q = " ".join(str(item.get("question") or "").split()).strip()
        if len(q) < 8:
            continue
        prior = " ".join(str(item.get("prior_question") or "").split()).strip()
        rq = " ".join(str(item.get("retrieval_query") or "").split()).strip()
        if sg == "conversational_followup_resolved":
            if len(prior) < 10 or len(rq) < 12:
                continue
        else:
            prior = ""
            rq = q
        out.append({
            "sample_id": tid,
            "batch_id": batch["batch_id"],
            "split": batch["split"],
            "skill_group": sg,
            "seed_parent_id": p["parent_id"],
            "seed_book": p["book"],
            "seed_chapter_id": p["chapter_id"],
            "question": q,
            "prior_question": prior,
            "retrieval_query": rq,
            "model_used": model_used,
        })
    return out


def collect_retrieval_pool_for_query(ret: InternalHybridRetriever, query_text: str) -> tuple[list[str], list[dict[str, Any]]]:
    """Replicate exact Stage-1 candidate selection of InternalHybridRetriever.retrieve(top_k=3) without running reranker."""
    subqueries = split_broad_subqueries(query_text) if ret.multi_aspect else [query_text.strip()]
    branches_info: list[dict[str, Any]] = []
    pair_keys: list[tuple[str, str]] = []

    if len(subqueries) > 1:
        pool_size = max(3 + 3, (ret.rerank_candidates // len(subqueries)) + 2)
    else:
        pool_size = max(3, ret.rerank_candidates)

    for sq in subqueries:
        variants = expand_dental_synonyms(sq) if ret.use_synonyms else [sq.strip()]
        scores: dict[str, float] = {}
        originals: dict[str, Any] = {}
        options = dict(top_k=ret.candidate_k, source=None, language=None)
        for v_idx, q_text in enumerate(variants):
            v_weight = 1.0 if v_idx == 0 else 0.85
            dense = ret.dense_retriever.retrieve(q_text, **options)
            sparse = ret.sparse_retriever.retrieve(q_text, **options)
            for hits in (dense, sparse):
                seen = set()
                for rank, doc in enumerate(hits, 1):
                    if doc.id in seen:
                        continue
                    seen.add(doc.id)
                    originals[doc.id] = doc
                    scores[doc.id] = scores.get(doc.id, 0.0) + v_weight * (0.5 / (ret.rrf_k + rank))

        all_keys = sorted(scores, key=lambda k: (-scores[k], k))
        if ret.max_web_articles is not None and len(all_keys) > pool_size:
            min_non_web = max(3, pool_size // 2)
            non_web = [k for k in all_keys if originals[k].metadata.get("source") != "bvrhm"]
            selected_keys = non_web[:min_non_web]
            selected_set = set(selected_keys)
            for k in all_keys:
                if len(selected_keys) >= pool_size:
                    break
                if k not in selected_set:
                    selected_keys.append(k)
                    selected_set.add(k)
            pool_keys = sorted(selected_keys, key=lambda k: (-scores[k], k))[:pool_size]
        else:
            pool_keys = all_keys[:pool_size]

        branches_info.append({
            "subquery": sq,
            "variants": variants,
            "pool_ids": pool_keys,
        })
        for v in variants:
            for cid in pool_keys:
                pair_keys.append((v, cid))

    return subqueries, branches_info, pair_keys


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scripts_dir = OUT / "scripts"
    scripts_dir.mkdir(parents=True, exist_ok=True)

    parents = [json.loads(l) for l in PARENTS_PATH.read_text("utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(parents)} internal_v4 Parents", flush=True)

    split_path = OUT / "split_manifest.json"
    if split_path.is_file():
        sm = json.loads(split_path.read_text("utf-8"))
        train_ids = set(sm["train_parent_ids"])
        val_ids = set(sm["val_parent_ids"])
    else:
        train_ids, val_ids, book_stats = build_stratified_split(parents)
        split_path.write_text(
            json.dumps(
                {
                    "seed": SEED,
                    "train_count": len(train_ids),
                    "val_count": len(val_ids),
                    "book_stats": book_stats,
                    "train_parent_ids": sorted(train_ids),
                    "val_parent_ids": sorted(val_ids),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    print(f"Split ready: train_parents={len(train_ids)}, val_parents={len(val_ids)}", flush=True)

    train_parents = [p for p in parents if p["parent_id"] in train_ids]
    val_parents = [p for p in parents if p["parent_id"] in val_ids]
    batches = assign_tasks(train_parents, TRAIN_TARGETS, "train") + assign_tasks(val_parents, VAL_TARGETS, "val")
    print(f"Planned question-gen batches: {len(batches)} (train+val oversampled targets)", flush=True)

    raw_q_path = OUT / "stage1_questions_raw.jsonl"
    done_batches: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if raw_q_path.is_file():
        for line in raw_q_path.read_text("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                existing_rows.append(r)
                done_batches.add(r["batch_id"])
    pending = [b for b in batches if b["batch_id"] not in done_batches]
    print(f"Existing raw questions={len(existing_rows)} ({len(done_batches)} batches) | Pending batches={len(pending)}", flush=True)

    if pending:
        client = CoarenaClient(primary_model="gemini-3-8-flash", fallback_model="gemini-3-8-flash", rpm_per_key=26, timeout=90.0)
        lock = threading.Lock()
        t0 = time.perf_counter()
        completed = 0
        try:
            with raw_q_path.open("a", encoding="utf-8") as fout:
                with ThreadPoolExecutor(max_workers=min(19, len(client.keys))) as pool:
                    futs = {pool.submit(gen_one_batch, client, b): b["batch_id"] for b in pending}
                    for fut in as_completed(futs):
                        completed += 1
                        rows = fut.result()
                        with lock:
                            for r in rows:
                                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                                existing_rows.append(r)
                            fout.flush()
                        if completed % 100 == 0 or completed == len(pending):
                            print(f"  [Q-gen] {completed}/{len(pending)} batches done ({len(existing_rows)} total Qs) in {time.perf_counter()-t0:.1f}s", flush=True)
        finally:
            client.close()

    # Load encoder & InternalHybridRetriever for leakage gate + Stage-1 retrieval
    print("Loading LocalE5Embeddings + InternalHybridRetriever for leakage check & Stage-1 candidates...", flush=True)
    enc = LocalE5Embeddings(batch_size=32, threads=8, device="cpu")

    eval_msgs = [q for conv in CONVERSATIONS_30 for q in conv["turns"]]
    eval_vecs = np.asarray(enc.encode_inputs(["query: " + q for q in eval_msgs]), dtype=np.float32)

    _lex_stop = {"là", "gì", "của", "và", "với", "cho", "có", "không", "như", "thế", "nào", "ra", "sao", "được", "các", "những", "này", "đó", "ở", "khi", "thì", "về", "từ", "đến", "một", "bạn", "mình", "tôi", "ạ", "nhé", "vậy", "bác", "sĩ", "thưa"}

    def _bigrams(txt: str) -> set[tuple[str, str]]:
        toks = [t for t in re.findall(r"[^\W_]+", txt.casefold()) if t not in _lex_stop]
        return set(zip(toks, toks[1:])) if len(toks) >= 2 else {(t, "") for t in toks}

    eval_bg = [_bigrams(q) for q in eval_msgs]

    q_texts = [r["retrieval_query"] for r in existing_rows]
    prefixed = ["query: " + q for q in q_texts]
    q_vecs = np.asarray(enc.encode_inputs(prefixed), dtype=np.float32)

    kept_rows: list[dict[str, Any]] = []
    kept_vecs: list[np.ndarray] = []
    leaked_eval = 0
    leaked_lex = 0
    deduped = 0

    for row, vec in zip(existing_rows, q_vecs):
        max_eval_sim = float((eval_vecs @ vec).max())
        if max_eval_sim >= 0.915:
            leaked_eval += 1
            continue
        q_bg = _bigrams(row["retrieval_query"])
        if q_bg and any((len(q_bg & ebg) / max(1, len(q_bg | ebg))) >= 0.50 for ebg in eval_bg if ebg):
            leaked_lex += 1
            continue
        if kept_vecs:
            mat = np.stack(kept_vecs, axis=0)
            if float((mat @ vec).max()) >= 0.95:
                deduped += 1
                continue
        row["max_eval_cosine"] = round(max_eval_sim, 4)
        kept_rows.append(row)
        kept_vecs.append(vec)

    print(
        f"Leakage & dedup filter: raw={len(existing_rows)} -> kept={len(kept_rows)} "
        f"(blocked_eval_cos>=0.915: {leaked_eval}, blocked_lex>=0.50: {leaked_lex}, dedup_cos>=0.95: {deduped})",
        flush=True,
    )

    # Pre-compute embeddings for all subqueries + synonym variants in ONE fast batch!
    all_var_queries: list[str] = []
    seen_vq: set[str] = set()
    for row in kept_rows:
        for sq in split_broad_subqueries(row["retrieval_query"]):
            for v in expand_dental_synonyms(sq):
                if v not in seen_vq:
                    seen_vq.add(v)
                    all_var_queries.append(v)
    print(f"Batch embedding {len(all_var_queries)} unique subquery/synonym variants...", flush=True)
    var_vecs = np.asarray(enc.encode_inputs(["query: " + v for v in all_var_queries]), dtype=np.float32)
    qvec_cache = {q: var_vecs[idx].tolist() for idx, q in enumerate(all_var_queries)}
    orig_embed_query = enc.embed_query
    enc.embed_query = lambda text: qvec_cache[text] if text in qvec_cache else orig_embed_query(text)

    ret = InternalHybridRetriever.from_disk(
        INTERNAL_INDEX,
        encoder=enc,
        candidate_k=30,
        reranker=None,
        rerank_candidates=16,
        max_web_articles=1,
        use_synonyms=True,
        multi_aspect=True,
        enable_parent_child=True,
        max_evidence_tokens=3000,
    )

    unique_pairs: set[tuple[str, str]] = set()
    clean_q_path = OUT / "stage1_questions_clean.jsonl"
    t1 = time.perf_counter()
    with clean_q_path.open("w", encoding="utf-8") as fout:
        for i, row in enumerate(kept_rows, 1):
            subqueries, branches_info, pair_keys = collect_retrieval_pool_for_query(ret, row["retrieval_query"])
            row["subqueries"] = subqueries
            row["branches_info"] = branches_info
            for pk in pair_keys:
                unique_pairs.add(pk)
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 400 == 0 or i == len(kept_rows):
                print(f"  [Stage-1 retrieval] {i}/{len(kept_rows)} ({len(unique_pairs)} unique rerank pairs) in {time.perf_counter()-t1:.1f}s", flush=True)

    pairs_list = sorted(unique_pairs)
    pairs_path = OUT / "stage1_rerank_pairs.json"
    pairs_path.write_text(json.dumps(pairs_list, ensure_ascii=False), encoding="utf-8")
    print(f"Stage 1a COMPLETE: saved {len(kept_rows)} clean Qs and {len(pairs_list)} unique (query, chunk_id) pairs!", flush=True)


if __name__ == "__main__":
    main()
