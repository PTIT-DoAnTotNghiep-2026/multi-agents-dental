"""Prepare Pass 3 audit shards (20 shards of 34-35 rebuilt PubMed rows) after Pass 2 finishes."""
from __future__ import annotations

import os

import json
from pathlib import Path

OUT_DIR = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v5_vi_2500")
P2_SHARDS = OUT_DIR / "pass2_rebuild/shards"
P2_OUT = OUT_DIR / "pass2_rebuild/outputs"
P3_SHARDS = OUT_DIR / "pass3_audit/shards"
P3_OUT = OUT_DIR / "pass3_audit/outputs"
P3_SHARDS.mkdir(parents=True, exist_ok=True)
P3_OUT.mkdir(parents=True, exist_ok=True)


def main():
    merged = []
    for idx in range(1, 31):
        src = json.loads((P2_SHARDS / f"shard_{idx:02d}.json").read_text("utf-8"))
        dst_p = P2_OUT / f"shard_{idx:02d}.json"
        if not dst_p.is_file():
            raise FileNotFoundError(f"Missing Pass 2 output {dst_p}")
        dst_map = {r["sample_id"]: r["assistant"] for r in json.loads(dst_p.read_text("utf-8"))}
        for s in src:
            sid = s["sample_id"]
            merged.append({
                "sample_id": sid,
                "family_id": s["family_id"],
                "sample_group": s["sample_group"],
                "domain": s["domain"],
                "orig_source_languages": s["orig_source_languages"],
                "source_types": s["source_types"],
                "p_ids": s["p_ids"],
                "user": s["user"],
                "assistant": dst_map[sid],
            })

    (OUT_DIR / "pass2_rebuild/merged_682.json").write_text(
        json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    n_shards = 20
    shards = [[] for _ in range(n_shards)]
    for i, item in enumerate(merged):
        shards[i % n_shards].append(item)
    for idx, sh in enumerate(shards, 1):
        (P3_SHARDS / f"shard_{idx:02d}.json").write_text(
            json.dumps(sh, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"Merged {len(merged)} Pass 2 rows -> {n_shards} Pass 3 audit shards.")


if __name__ == "__main__":
    main()
