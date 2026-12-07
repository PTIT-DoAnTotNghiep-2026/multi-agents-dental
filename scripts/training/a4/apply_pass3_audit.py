"""Apply verified Pass 3 audit fixes (50 shards) back onto Track A outputs + Track B merged before final build."""
from __future__ import annotations

import os

import json, re
from pathlib import Path

BASE = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a4_dataset_v2_2400")
TA_OUT = BASE / "track_a_real_rag/outputs"
TB_MERGED = BASE / "track_b_hard/track_b_merged_1080.json"
AUD_OUT = BASE / "pass3_audit/outputs"
CITE_RE = re.compile(r"\[((?:I|P)\d+(?:\s*,\s*(?:I|P)\d+)*)\]")


def main():
    fixes = {}
    pass_cnt = 0
    fix_cnt = 0
    for i in range(1, 51):
        p = AUD_OUT / f"audit_{i:02d}.json"
        assert p.is_file(), f"Missing audit output {p}"
        data = json.loads(p.read_text("utf-8"))
        assert isinstance(data, list) and len(data) == 40, f"Bad audit_{i:02d}: len={len(data)}"
        for it in data:
            st = str(it.get("status", "")).upper()
            if st == "PASS":
                pass_cnt += 1
            elif st == "FIXED":
                fix_cnt += 1
                aid = it["a4_id"]
                new_asst = str(it.get("fixed_assistant", "")).strip()
                assert new_asst.startswith("<think>") and "</think>" in new_asst, f"Bad fixed_assistant on {aid}"
                fixes[aid] = {
                    "assistant": new_asst,
                    "a3_text": str(it.get("fixed_a3_text", "")).strip() or None,
                }
            else:
                raise ValueError(f"Unknown status {st!r} in audit_{i:02d} for {it.get('a4_id')}")

    applied_a = 0
    for i in range(1, 31):
        p = TA_OUT / f"shard_{i:02d}.json"
        rows = json.loads(p.read_text("utf-8"))
        changed = False
        for r in rows:
            if r["a4_id"] in fixes:
                r["assistant"] = fixes[r["a4_id"]]["assistant"]
                applied_a += 1
                changed = True
        if changed:
            p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    tb_rows = json.loads(TB_MERGED.read_text("utf-8"))
    applied_b = 0
    for r in tb_rows:
        if r["a4_id"] in fixes:
            r["assistant"] = fixes[r["a4_id"]]["assistant"]
            if fixes[r["a4_id"]]["a3_text"]:
                r["a3_text"] = fixes[r["a4_id"]]["a3_text"]
            applied_b += 1
    if applied_b:
        TB_MERGED.write_text(json.dumps(tb_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Pass 3 Audit Summary: PASS={pass_cnt}, FIXED={fix_cnt} (applied Track A={applied_a}, Track B={applied_b})")


if __name__ == "__main__":
    main()
