"""Prepare 188 unique EN abstracts (167 train + 21 val) into 20 shards for Swarm Pass 1 translation."""
from __future__ import annotations

import hashlib
import json
import re
import os
from pathlib import Path

OUT_DIR = Path(os.environ.get("DATN_OUTPUTS_DIR", Path(__file__).resolve().parents[3] / "outputs")) / "a3_dataset_v5_vi_2500"
SHARD_DIR = OUT_DIR / "pass1_translate/shards"
OUT_TRANS_DIR = OUT_DIR / "pass1_translate/outputs"
SHARD_DIR.mkdir(parents=True, exist_ok=True)
OUT_TRANS_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_V4 = Path(os.environ.get("DATN_OUTPUTS_DIR", Path(__file__).resolve().parents[3] / "outputs")) / "a3_dataset_v4_2500/train_ready/train_a3_thinking.jsonl"
VAL_V4 = Path(os.environ.get("DATN_OUTPUTS_DIR", Path(__file__).resolve().parents[3] / "outputs")) / "a3_dataset_v4_2500/eval_suites/validation_inputs.json"
TEST_V4 = Path(os.environ.get("DATN_OUTPUTS_DIR", Path(__file__).resolve().parents[3] / "outputs")) / "a3_dataset_v4_2500/eval_suites/test_inputs.json"
TEST_20_GEM = Path(os.environ.get("A3_TEST_20_GEM", Path(__file__).resolve().parents[3] / "data/cache/online_20_translations.json"))


def is_en_doc(chunk: str) -> bool:
    return (
        "Tóm tắt bài báo" in chunk
        or "PMID:" in chunk
        or bool(re.search(r"\b(INTRODUCTION|METHODS|RESULTS|CONCLUSION|BACKGROUND|OBJECTIVE|PURPOSE|DESIGN|MATERIALS)\b", chunk))
    )


def extract_unique_en(rows, is_jsonl=False):
    uniq = {}
    for r in rows:
        user = r["messages"][1]["content"] if is_jsonl else r["user"]
        docs = user.split("Tài liệu:\n", 1)[1] if "Tài liệu:\n" in user else user
        for p in re.split(r"(?=\[P\d+\]\n)", docs.strip()):
            if not p.strip() or not is_en_doc(p) or "Nội dung:\n" not in p:
                continue
            head, body = p.split("Nội dung:\n", 1)
            body = body.strip()
            h = hashlib.md5(body.encode("utf-8")).hexdigest()
            if h not in uniq:
                title = ""
                for ln in head.splitlines():
                    if ln.startswith("Tên tài liệu:"):
                        title = ln[len("Tên tài liệu:"):].strip()
                uniq[h] = {"hash": h, "title": title, "en": body}
    return uniq


def main():
    train_rows = [json.loads(l) for l in TRAIN_V4.read_text("utf-8").splitlines() if l.strip()]
    val_rows = json.loads(VAL_V4.read_text("utf-8"))
    test_rows = json.loads(TEST_V4.read_text("utf-8"))

    tr_u = extract_unique_en(train_rows, is_jsonl=True)
    va_u = extract_unique_en(val_rows)
    te_u = extract_unique_en(test_rows)

    # Save already-translated 20 test abstracts cleanly (stripping any [ghi chú:...])
    gem20 = json.loads(TEST_20_GEM.read_text("utf-8"))["abstracts"]
    test_trans = {}
    for h, meta in te_u.items():
        vi = re.sub(r"\s*\[ghi chú:[^\]]*\]", "", gem20[h]["gemini_vi"]).strip()
        test_trans[h] = {**meta, "vi": vi, "split": "test"}
    (OUT_DIR / "pass1_translate/test_20_translations.json").write_text(
        json.dumps(test_trans, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    to_translate = []
    for h, meta in tr_u.items():
        to_translate.append({**meta, "split": "train"})
    for h, meta in va_u.items():
        if h not in tr_u:
            to_translate.append({**meta, "split": "val"})

    n_shards = 20
    shards = [[] for _ in range(n_shards)]
    for i, item in enumerate(to_translate):
        shards[i % n_shards].append(item)

    for idx, sh in enumerate(shards, 1):
        p = SHARD_DIR / f"shard_{idx:02d}.json"
        p.write_text(json.dumps(sh, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        f"Prepared {len(to_translate)} unique EN abstracts ({len(tr_u)} train + {len(va_u)} val) into {n_shards} shards "
        f"(sizes: {min(len(s) for s in shards)}-{max(len(s) for s in shards)}) + {len(test_trans)} test already translated."
    )


if __name__ == "__main__":
    main()
