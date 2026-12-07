"""Stage 1b: Score all unique (query, chunk_id) rerank pairs on RTX 3050 CUDA FP16 using BAAI/bge-reranker-v2-m3."""
from __future__ import annotations

import os

import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
OUT = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a2_dataset_v4_parent_child")
RERANKER_DIR = REPO / "data/models/BAAI--bge-reranker-v2-m3/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
RECORDS_PATH = REPO / "data/vectorstore/e5_small_internal_v4/internal/records.jsonl"
PAIRS_PATH = OUT / "stage1_rerank_pairs.json"
SCORES_PATH = OUT / "stage1_rerank_scores.json"


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU not available in this Python venv!"
    device = "cuda"
    print(f"Using GPU: {torch.cuda.get_device_name(0)} (FP16)", flush=True)

    chunk_text: dict[str, str] = {}
    for line in RECORDS_PATH.read_text("utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            chunk_text[d["id"]] = d["content"]

    pairs_path = Path(sys.argv[1]) if len(sys.argv) > 1 else PAIRS_PATH
    pairs: list[list[str]] = json.loads(pairs_path.read_text("utf-8"))
    scores_out: dict[str, float] = json.loads(SCORES_PATH.read_text("utf-8")) if (len(sys.argv) > 1 and SCORES_PATH.is_file()) else {}
    print(f"Loaded {len(pairs)} (query, chunk_id) pairs from {pairs_path.name} (existing={len(scores_out)})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(RERANKER_DIR), local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(RERANKER_DIR), local_files_only=True, trust_remote_code=False, torch_dtype=torch.float16
    ).to(device).eval()

    # Sort pairs by total char length to minimize batch padding overhead
    pairs_sorted = sorted(
        [(q, cid, len(q) + len(chunk_text[cid])) for q, cid in pairs if cid in chunk_text],
        key=lambda x: x[2],
    )

    batch_size = 24
    t0 = time.perf_counter()
    for start in range(0, len(pairs_sorted), batch_size):
        batch = pairs_sorted[start : start + batch_size]
        qs = [x[0] for x in batch]
        # Truncate overlong query to 128 tokens safely like runtime RetrievalQueryTooLong guard
        q_safe = []
        for q in qs:
            qids = tokenizer(q, add_special_tokens=False)["input_ids"]
            if len(qids) > 128:
                q_safe.append(" ".join(q.split()[:60]).strip() or q[:240])
            else:
                q_safe.append(q)
        texts = [chunk_text[x[1]] for x in batch]
        inputs = tokenizer(
            q_safe,
            texts,
            padding=True,
            truncation="only_second",
            max_length=512,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits.view(-1).float().tolist()
        for (q, cid, _), sc in zip(batch, logits):
            scores_out[f"{q}\t{cid}"] = round(float(sc), 6)
        done = start + len(batch)
        if done % 2400 == 0 or done == len(pairs_sorted):
            dt = time.perf_counter() - t0
            rate = done / max(dt, 1e-6)
            print(f"  [CUDA Rerank] {done}/{len(pairs_sorted)} ({rate:.1f} pairs/s, elapsed {dt:.1f}s)", flush=True)

    SCORES_PATH.write_text(json.dumps(scores_out), encoding="utf-8")
    print(f"Stage 1b COMPLETE: scored {len(scores_out)} pairs in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
