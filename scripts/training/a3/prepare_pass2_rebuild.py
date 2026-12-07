"""Merge Pass 1 translations, create 100%-VI val/test suites, and shard 682 PubMed/hybrid train rows for Pass 2 rebuild."""
from __future__ import annotations

import os

import hashlib
import json
import re
from pathlib import Path

OUT_DIR = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v5_vi_2500")
P1_OUT = OUT_DIR / "pass1_translate/outputs"
P2_SHARDS = OUT_DIR / "pass2_rebuild/shards"
P2_OUT = OUT_DIR / "pass2_rebuild/outputs"
EVAL_DIR = OUT_DIR / "eval_suites"
P2_SHARDS.mkdir(parents=True, exist_ok=True)
P2_OUT.mkdir(parents=True, exist_ok=True)
EVAL_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_V4 = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v4_2500/train_ready/train_a3_thinking.jsonl")
VAL_V4 = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v4_2500/eval_suites/validation_inputs.json")
TEST_V4 = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v4_2500/eval_suites/test_inputs.json")


def is_en_doc(chunk: str) -> bool:
    return (
        "Tóm tắt bài báo" in chunk
        or "PMID:" in chunk
        or bool(re.search(r"\b(INTRODUCTION|METHODS|RESULTS|CONCLUSION|BACKGROUND|OBJECTIVE|PURPOSE|DESIGN|MATERIALS)\b", chunk))
    )


def replace_en_docs(docs_str: str, trans_map: dict[str, str]) -> tuple[str, bool]:
    parts = [p for p in re.split(r"(?=\[P\d+\]\n)", docs_str.strip()) if p.strip()]
    new_parts = []
    changed = False
    for p in parts:
        if is_en_doc(p) and "Nội dung:\n" in p:
            head, body = p.split("Nội dung:\n", 1)
            h = hashlib.md5(body.strip().encode("utf-8")).hexdigest()
            if h not in trans_map:
                raise KeyError(f"Missing translation for abstract hash {h}")
            new_parts.append(f"{head}Nội dung:\n{trans_map[h].strip()}")
            changed = True
        else:
            new_parts.append(p.strip())
    return "\n".join(new_parts), changed


def main():
    # Load all 20 Pass 1 shards + 20 test translations
    trans_map = {}
    full_catalog = {}
    for idx in range(1, 21):
        p = P1_OUT / f"shard_{idx:02d}.json"
        if not p.is_file():
            raise FileNotFoundError(f"Missing {p}")
        for item in json.loads(p.read_text("utf-8")):
            trans_map[item["hash"]] = item["vi"].strip()
            full_catalog[item["hash"]] = item
    test20 = json.loads((OUT_DIR / "pass1_translate/test_20_translations.json").read_text("utf-8"))
    for h, item in test20.items():
        trans_map[h] = item["vi"].strip()
        full_catalog[h] = item

    (OUT_DIR / "pass1_translate/all_208_translations.json").write_text(
        json.dumps(full_catalog, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Merged {len(trans_map)} total unique PubMed Vietnamese translations.", flush=True)

    # 1. Build 100% Vietnamese validation & test suites
    for name, src_p in (("validation_inputs_v5_vi.json", VAL_V4), ("test_inputs_v5_vi.json", TEST_V4)):
        rows = json.loads(src_p.read_text("utf-8"))
        out_rows = []
        n_changed = 0
        for r in rows:
            new_docs, chg = replace_en_docs(r["docs"], trans_map)
            if chg:
                n_changed += 1
            new_user = f"Câu hỏi: {r['question']}\n\nTài liệu:\n{new_docs}"
            out_rows.append({**r, "docs": new_docs, "user": new_user, "translated_from_en": chg})
        (EVAL_DIR / name).write_text(json.dumps(out_rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {name}: {len(out_rows)} rows ({n_changed} translated from EN)", flush=True)

    # 2. Split 682 PubMed/hybrid train rows into 30 shards for Pass 2 rebuild
    train_rows = [json.loads(l) for l in TRAIN_V4.read_text("utf-8").splitlines() if l.strip()]
    rebuild_rows = []
    kept_vi_rows = []
    for r in train_rows:
        user = r["messages"][1]["content"]
        q_part, docs_part = user.split("\n\nTài liệu:\n", 1)
        new_docs, chg = replace_en_docs(docs_part, trans_map)
        if chg:
            new_user = f"{q_part}\n\nTài liệu:\n{new_docs}"
            p_ids = sorted(set(re.findall(r"\[(P\d+)\]", new_docs)), key=lambda x: int(x[1:]))
            rebuild_rows.append({
                "sample_id": r["sample_id"],
                "family_id": r["family_id"],
                "sample_group": r["sample_group"],
                "domain": r["domain"],
                "orig_source_languages": r["source_languages"],
                "source_types": r["source_types"],
                "p_ids": p_ids,
                "user": new_user,
                "old_assistant": r["messages"][2]["content"],
            })
        else:
            kept_vi_rows.append(r)

    (OUT_DIR / "pass2_rebuild/kept_vi_1818.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in kept_vi_rows) + "\n", encoding="utf-8"
    )
    n_shards = 30
    shards = [[] for _ in range(n_shards)]
    for i, item in enumerate(rebuild_rows):
        shards[i % n_shards].append(item)
    for idx, sh in enumerate(shards, 1):
        (P2_SHARDS / f"shard_{idx:02d}.json").write_text(
            json.dumps(sh, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(
        f"Kept {len(kept_vi_rows)} pure-VI train rows; sharded {len(rebuild_rows)} PubMed/hybrid train rows into {n_shards} shards "
        f"(sizes: {min(len(s) for s in shards)}-{max(len(s) for s in shards)}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
