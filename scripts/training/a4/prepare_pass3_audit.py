"""Prepare 50 audit shards (40 rows each = 2,000 train rows) for 50-worker Pass 3 semantic audit."""
from __future__ import annotations

import os

import json
from pathlib import Path

BASE = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a4_dataset_v2_2400")
TA_OUT = BASE / "track_a_real_rag/outputs"
TB_MERGED = BASE / "track_b_hard/track_b_merged_1080.json"
AUD_SHARDS = BASE / "pass3_audit/shards"
AUD_OUT = BASE / "pass3_audit/outputs"
AUD_SHARDS.mkdir(parents=True, exist_ok=True)
AUD_OUT.mkdir(parents=True, exist_ok=True)


def main():
    ta_train = []
    for i in range(1, 31):
        ta_train.extend(json.loads((TA_OUT / f"shard_{i:02d}.json").read_text("utf-8")))
    tb_train = [r for r in json.loads(TB_MERGED.read_text("utf-8")) if r["split"] == "train"]
    assert len(ta_train) == 1100 and len(tb_train) == 900

    combined = []
    for r in ta_train:
        combined.append({
            "a4_id": r["a4_id"],
            "track": "track_a_real_rag",
            "scenario": r["pair_category"],
            "domain": "dental",
            "question": r["question"],
            "a2_text": r.get("a2_text", ""),
            "a3_text": r.get("a3_text", ""),
            "a2_cites": r.get("a2_cites", []),
            "a3_cites": r.get("a3_cites", []),
            "assistant": r["assistant"],
        })
    for r in tb_train:
        combined.append({
            "a4_id": r["a4_id"],
            "track": "track_b_hard",
            "scenario": r["scenario"],
            "domain": r["domain"],
            "question": r["question"],
            "a2_text": r["a2_text"],
            "a3_text": r["a3_text"],
            "a2_cites": r["a2_cites"],
            "a3_cites": [],
            "assistant": r["assistant"],
        })

    n = 50
    shards = [[] for _ in range(n)]
    for i, rec in enumerate(combined):
        shards[i % n].append(rec)
    for idx, sh in enumerate(shards, 1):
        (AUD_SHARDS / f"audit_{idx:02d}.json").write_text(json.dumps(sh, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {n} audit shards of {len(shards[0])} rows each ({len(combined)} total).")


if __name__ == "__main__":
    main()
