"""Build final A4 v2 Hybrid train_ready JSONL (2,000 train) + frozen val (200) & test (200) suites with Qwen3-4B token check."""
from __future__ import annotations

import os

import gzip
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from src.agents.supplement_synthesis import A4_V2_SYSTEM_PROMPT, make_a4_v2_messages

BASE = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a4_dataset_v2_2400")
TA_OUT = BASE / "track_a_real_rag/outputs"
TA_VAL = BASE / "track_a_real_rag/track_a_val_110.json"
TA_TEST = BASE / "track_a_real_rag/track_a_test_110.json"
TB_MERGED = BASE / "track_b_hard/track_b_merged_1080.json"
TRAIN_DIR = BASE / "train_ready"
EVAL_DIR = BASE / "eval_suites"
TRAIN_DIR.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

QWEN3_4B_DIR = REPO / "data/models/Qwen--Qwen3-4B/1cfa9a7208912126459214e8b04321603b3df60c"


def norm_q(q: str) -> str:
    return re.sub(r"\W+", " ", (q or "").casefold()).strip()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(QWEN3_4B_DIR), local_files_only=True)

    ta_train_raw = []
    for i in range(1, 31):
        p = TA_OUT / f"shard_{i:02d}.json"
        assert p.is_file(), f"Missing Track A output {p}"
        ta_train_raw.extend(json.loads(p.read_text("utf-8")))
    assert len(ta_train_raw) == 1100, f"Expected 1100 Track A train, got {len(ta_train_raw)}"

    tb_all = json.loads(TB_MERGED.read_text("utf-8"))
    tb_train = [r for r in tb_all if r["split"] == "train"]
    tb_val = [r for r in tb_all if r["split"] == "validation"]
    tb_test = [r for r in tb_all if r["split"] == "test"]
    assert len(tb_train) == 900 and len(tb_val) == 90 and len(tb_test) == 90

    ta_val = json.loads(TA_VAL.read_text("utf-8"))
    ta_test = json.loads(TA_TEST.read_text("utf-8"))
    assert len(ta_val) == 110 and len(ta_test) == 110

    def to_train_row(r: dict, track: str) -> dict:
        msgs = make_a4_v2_messages(r["question"], r.get("a2_text", ""), r.get("a3_text", ""))
        msgs.append({"role": "assistant", "content": r["assistant"].strip()})
        rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        n_tok = len(tok.encode(rendered, add_special_tokens=False))
        return {
            "sample_id": r["a4_id"],
            "family_id": r["family_id"],
            "track": track,
            "domain": r.get("domain", "dental"),
            "scenario": r.get("scenario") or r.get("pair_category", "unknown"),
            "rendered_tokens": n_tok,
            "messages": msgs,
        }

    train_rows = [to_train_row(r, "track_a_real_rag") for r in ta_train_raw] + [
        to_train_row(r, "track_b_hard") for r in tb_train
    ]

    def to_eval_item(r: dict, track: str) -> dict:
        msgs = make_a4_v2_messages(r["question"], r.get("a2_text", ""), r.get("a3_text", ""))
        return {
            "id": r["a4_id"],
            "split": r["split"],
            "family_id": r["family_id"],
            "track": track,
            "domain": r.get("domain", "dental"),
            "scenario": r.get("scenario") or r.get("pair_category", "unknown"),
            "question": r["question"],
            "a2_text": r.get("a2_text", ""),
            "a3_text": r.get("a3_text", ""),
            "user": msgs[1]["content"],
            "reference_assistant": r.get("assistant", ""),
        }

    val_items = [to_eval_item(r, "track_a_real_rag") for r in ta_val] + [
        to_eval_item(r, "track_b_hard") for r in tb_val
    ]
    test_items = [to_eval_item(r, "track_a_real_rag") for r in ta_test] + [
        to_eval_item(r, "track_b_hard") for r in tb_test
    ]

    # Strict 0% leakage verification across family_id and normalized questions
    tr_fams = {r["family_id"] for r in train_rows}
    va_fams = {r["family_id"] for r in val_items}
    te_fams = {r["family_id"] for r in test_items}
    assert not (tr_fams & va_fams) and not (tr_fams & te_fams) and not (va_fams & te_fams), "Family leak!"

    tr_qs = {norm_q(r["messages"][1]["content"].splitlines()[0]) for r in train_rows}
    va_qs = {norm_q("Câu hỏi: " + r["question"]) for r in val_items}
    te_qs = {norm_q("Câu hỏi: " + r["question"]) for r in test_items}
    assert not (tr_qs & va_qs) and not (tr_qs & te_qs) and not (va_qs & te_qs), "Question leak!"

    over = [r for r in train_rows if r["rendered_tokens"] > 4096]
    max_tok = max(r["rendered_tokens"] for r in train_rows)
    print(f"Token length check: max={max_tok}, over_4096={len(over)}")
    if over:
        for r in over[:10]:
            print(f"  OVER 4096: {r['sample_id']} ({r['track']}/{r['scenario']}): {r['rendered_tokens']} tokens")

    rng = random.Random(20261122)
    rng.shuffle(train_rows)

    jsonl_p = TRAIN_DIR / "train_a4_v2_thinking.jsonl"
    gz_p = TRAIN_DIR / "train_a4_v2_thinking.jsonl.gz"
    raw_bytes = ("\n".join(json.dumps(r, ensure_ascii=False) for r in train_rows) + "\n").encode("utf-8")
    jsonl_p.write_bytes(raw_bytes)
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    gz_p.write_bytes(gz_bytes)

    (EVAL_DIR / "val_a4_v2_200.json").write_text(json.dumps(val_items, ensure_ascii=False, indent=2), encoding="utf-8")
    (EVAL_DIR / "test_a4_v2_200.json").write_text(json.dumps(test_items, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "train_rows": len(train_rows),
        "val_rows": len(val_items),
        "test_rows": len(test_items),
        "max_rendered_tokens": max_tok,
        "over_4096_count": len(over),
        "train_by_track": dict(Counter(r["track"] for r in train_rows)),
        "train_by_scenario": dict(Counter(r["scenario"] for r in train_rows)),
        "train_by_domain": dict(Counter(r["domain"] for r in train_rows)),
        "val_by_scenario": dict(Counter(r["scenario"] for r in val_items)),
        "test_by_scenario": dict(Counter(r["scenario"] for r in test_items)),
        "jsonl_sha256": sha256_bytes(raw_bytes),
        "gz_sha256": sha256_bytes(gz_bytes),
        "gz_size_mb": round(len(gz_bytes) / 1e6, 2),
    }
    (TRAIN_DIR / "dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
