"""Prepare Track B (1,080 hard-case seeds: 900 train / 90 val / 90 test) and Track A (1,320 real-RAG question seeds) with 0% split leakage."""
from __future__ import annotations

import os

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

OUT_DIR = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a4_dataset_v2_2400")
TB_SHARDS = OUT_DIR / "track_b_hard/shards"
TB_OUT = OUT_DIR / "track_b_hard/outputs"
TA_DIR = OUT_DIR / "track_a_real_rag"
TB_SHARDS.mkdir(parents=True, exist_ok=True)
TB_OUT.mkdir(parents=True, exist_ok=True)
TA_DIR.mkdir(parents=True, exist_ok=True)

A2_TRAIN = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a2_dataset_v2_2800/train_ready/train_thinking.jsonl")
A3_V5_TRAIN = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v5_vi_2500/train_ready/train_a3_v5_thinking.jsonl")
A3_V5_VAL = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v5_vi_2500/eval_suites/validation_inputs_v5_vi.json")
A3_V5_TEST = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v5_vi_2500/eval_suites/test_inputs_v5_vi.json")

I_CITE_RE = re.compile(r"\[(I\d+(?:\s*,\s*I\d+)*)\]")
P_CITE_RE = re.compile(r"\[(P\d+(?:\s*,\s*P\d+)*)\]")


def extract_q_and_ans(row: dict) -> tuple[str, str]:
    user = row["messages"][1]["content"]
    q = ""
    for ln in user.splitlines():
        if ln.startswith("Câu hỏi:"):
            q = ln[len("Câu hỏi:"):].strip()
            break
    asst = row["messages"][2]["content"]
    ans = asst.split("</think>", 1)[1].strip() if "</think>" in asst else asst.strip()
    if ans.startswith("Trả lời câu hỏi:"):
        ans = ans[len("Trả lời câu hỏi:"):].lstrip()
    return q, ans


def norm_q(q: str) -> str:
    return re.sub(r"\W+", " ", q.casefold()).strip()


def main():
    rng = random.Random(20261122)
    a2_rows = [json.loads(l) for l in A2_TRAIN.read_text("utf-8").splitlines() if l.strip()]
    a3_rows = [json.loads(l) for l in A3_V5_TRAIN.read_text("utf-8").splitlines() if l.strip()]

    # Partition A2 rows into clean dental answerable (with [Ix] cites) vs nonmed_long answerable
    a2_dental = []
    a2_nonmed = []
    seen_q = set()
    for r in a2_rows:
        if r.get("sample_group") not in ("direct_clear", "multi_evidence_synthesis", "partial_evidence"):
            continue
        q, ans = extract_q_and_ans(r)
        nq = norm_q(q)
        if not q or nq in seen_q:
            continue
        i_cites = sorted({k.strip() for m in I_CITE_RE.finditer(ans) for k in m.group(1).split(",")})
        if not i_cites or len(ans) < 120:
            continue
        domain = str(r.get("domain", r.get("source_type", "")))
        sid_low = str(r.get("sample_id", r.get("id", ""))).lower()
        fam_low = str(r.get("family_id", "")).lower()
        is_nm = ("nonmed" in domain.lower()) or ("nonmed" in sid_low) or ("_nm" in sid_low) or ("_nm" in fam_low)
        fam = str(r.get("family_id") or r.get("topic") or hashlib.md5(nq.encode()).hexdigest()[:10])
        rec = {
            "seed_id": str(r.get("sample_id") or r.get("id") or hashlib.md5(nq.encode()).hexdigest()[:12]),
            "family_id": fam,
            "domain": "nonmed_long" if is_nm else "dental",
            "question": q,
            "a2_text": ans,
            "a2_cites": i_cites,
        }
        seen_q.add(nq)
        if is_nm:
            a2_nonmed.append(rec)
        else:
            a2_dental.append(rec)

    print(f"A2 usable seeds -> dental={len(a2_dental)}, nonmed_long={len(a2_nonmed)}")

    # Group by family_id so train/val/test have 0% family overlap!
    def split_by_family(items: list[dict], n_train: int, n_val: int, n_test: int):
        fams = {}
        for it in items:
            fams.setdefault(it["family_id"], []).append(it)
        fam_keys = list(fams.keys())
        rng.shuffle(fam_keys)
        tr, va, te = [], [], []
        for fk in fam_keys:
            grp = fams[fk]
            if len(te) < n_test:
                te.extend(grp)
            elif len(va) < n_val:
                va.extend(grp)
            else:
                tr.extend(grp)
        rng.shuffle(tr)
        rng.shuffle(va)
        rng.shuffle(te)
        return tr[:n_train], va[:n_val], te[:n_test], tr[n_train:]

    # Track B needs:
    # Dental: 600 train + 60 val + 60 test = 720 (leaving remaining A2 dental + A3 dental for Track A!)
    # Nonmed: 300 train + 30 val + 30 test = 360
    tb_d_tr, tb_d_va, tb_d_te, rem_d = split_by_family(a2_dental, 600, 60, 60)
    tb_nm_tr, tb_nm_va, tb_nm_te, _ = split_by_family(a2_nonmed, 300, 30, 30)

    assert len(tb_d_tr) == 600 and len(tb_d_va) == 60 and len(tb_d_te) == 60
    assert len(tb_nm_tr) == 300 and len(tb_nm_va) == 30 and len(tb_nm_te) == 30

    # Assign Track B scenarios proportionally across both dental and nonmed_long:
    # Total per split (train=900: 600d+300nm; val=90: 60d+30nm; test=90: 60d+30nm):
    #   true_conflict: 300 (200d + 100nm) | val 30 (20d+10nm) | test 30 (20d+10nm)
    #   pure_paraphrase_dup: 300 (200d + 100nm) | val 30 (20d+10nm) | test 30 (20d+10nm)
    #   scope_diff_trap: 200 (134d + 66nm) | val 20 (14d+6nm) | test 20 (14d+6nm)
    #   paraphrase_plus_subtle_add: 100 (66d + 34nm) | val 10 (6d+4nm) | test 10 (6d+4nm)
    def assign_scenarios(d_list, nm_list, split_name, d_counts, nm_counts):
        out = []
        idx = 0
        for scen, cnt in d_counts:
            for item in d_list[idx : idx + cnt]:
                out.append({**item, "split": split_name, "scenario": scen})
            idx += cnt
        idx = 0
        for scen, cnt in nm_counts:
            for item in nm_list[idx : idx + cnt]:
                out.append({**item, "split": split_name, "scenario": scen})
            idx += cnt
        return out

    tb_all = (
        assign_scenarios(
            tb_d_tr, tb_nm_tr, "train",
            [("true_conflict", 200), ("pure_paraphrase_dup", 200), ("scope_diff_trap", 134), ("paraphrase_plus_subtle_add", 66)],
            [("true_conflict", 100), ("pure_paraphrase_dup", 100), ("scope_diff_trap", 66), ("paraphrase_plus_subtle_add", 34)],
        )
        + assign_scenarios(
            tb_d_va, tb_nm_va, "validation",
            [("true_conflict", 20), ("pure_paraphrase_dup", 20), ("scope_diff_trap", 14), ("paraphrase_plus_subtle_add", 6)],
            [("true_conflict", 10), ("pure_paraphrase_dup", 10), ("scope_diff_trap", 6), ("paraphrase_plus_subtle_add", 4)],
        )
        + assign_scenarios(
            tb_d_te, tb_nm_te, "test",
            [("true_conflict", 20), ("pure_paraphrase_dup", 20), ("scope_diff_trap", 14), ("paraphrase_plus_subtle_add", 6)],
            [("true_conflict", 10), ("pure_paraphrase_dup", 10), ("scope_diff_trap", 6), ("paraphrase_plus_subtle_add", 4)],
        )
    )
    rng.shuffle(tb_all)
    for idx, rec in enumerate(tb_all, 1):
        rec["a4_id"] = f"a4b_{rec['split'][:3]}_{idx:04d}"

    # Verify zero family overlap between Track B splits
    f_tr = {r["family_id"] for r in tb_all if r["split"] == "train"}
    f_va = {r["family_id"] for r in tb_all if r["split"] == "validation"}
    f_te = {r["family_id"] for r in tb_all if r["split"] == "test"}
    assert not (f_tr & f_va) and not (f_tr & f_te) and not (f_va & f_te), "Family leak in Track B!"

    # Shard Track B (1,080 items) into 30 shards of 36 items each
    n_shards = 30
    shards = [[] for _ in range(n_shards)]
    for i, rec in enumerate(tb_all):
        shards[i % n_shards].append(rec)
    for idx, sh in enumerate(shards, 1):
        (TB_SHARDS / f"shard_{idx:02d}.json").write_text(json.dumps(sh, ensure_ascii=False, indent=2), encoding="utf-8")

    # Track A question pool (1,320 real dental questions NOT overlapping Track B splits!):
    # - 1,100 train from remaining A2 dental + A3 v5 train dental (unique normalized questions & no val/test family overlap)
    # - 110 val from A3 v5 val dental (distinct families)
    # - 110 test from A3 v5 test dental (distinct families)
    tb_qs = {norm_q(r["question"]) for r in tb_all}
    used_ta_qs = set(tb_qs)
    blocked_for_val = f_tr | f_te
    blocked_for_test = f_tr | f_va

    def collect_unique_qs(rows_iter, limit: int, split_label: str, blocked_fams: set[str], is_jsonl: bool = False):
        picked = []
        for r in rows_iter:
            q = extract_q_and_ans(r)[0] if is_jsonl else r.get("question", "").strip()
            nq = norm_q(q)
            if not q or nq in used_ta_qs or len(q) < 12:
                continue
            dom = str(r.get("domain", "public_dental")).lower()
            sid_low = str(r.get("sample_id", r.get("id", ""))).lower()
            fam = str(r.get("family_id") or hashlib.md5(nq.encode()).hexdigest()[:10])
            if "nonmed" in dom or "_nm" in sid_low or "_nm" in fam.lower():
                continue
            if fam in blocked_fams:
                continue
            used_ta_qs.add(nq)
            picked.append({
                "a4_id": f"a4a_{split_label[:3]}_{len(picked)+1:04d}",
                "split": split_label,
                "family_id": fam,
                "question": q,
            })
            if len(picked) >= limit:
                break
        return picked

    val_src = json.loads(A3_V5_VAL.read_text("utf-8"))
    test_src = json.loads(A3_V5_TEST.read_text("utf-8"))
    rng.shuffle(val_src)
    rng.shuffle(test_src)
    ta_val = collect_unique_qs(val_src, 110, "validation", blocked_for_val, is_jsonl=False)
    ta_val_fams = {r["family_id"] for r in ta_val}
    ta_test = collect_unique_qs(test_src, 110, "test", blocked_for_test | ta_val_fams, is_jsonl=False)
    ta_test_fams = {r["family_id"] for r in ta_test}

    blocked_for_train = f_va | f_te | ta_val_fams | ta_test_fams
    ta_train_pool = list(rem_d) + [
        r for r in a3_rows
        if "nonmed" not in str(r.get("domain", "")).lower() and "_nm" not in str(r.get("family_id", "")).lower()
    ]
    rng.shuffle(ta_train_pool)
    ta_train = []
    for r in ta_train_pool:
        q = r["question"] if "question" in r else extract_q_and_ans(r)[0]
        nq = norm_q(q)
        if not q or nq in used_ta_qs or len(q) < 12:
            continue
        fam = str(r.get("family_id") or hashlib.md5(nq.encode()).hexdigest()[:10])
        if fam in blocked_for_train:
            continue
        used_ta_qs.add(nq)
        ta_train.append({
            "a4_id": f"a4a_tra_{len(ta_train)+1:04d}",
            "split": "train",
            "family_id": fam,
            "question": q,
        })
        if len(ta_train) >= 1100:
            break

    ta_all = ta_train + ta_val + ta_test
    assert len(ta_train) == 1100 and len(ta_val) == 110 and len(ta_test) == 110, (
        f"Track A shortfall: train={len(ta_train)}, val={len(ta_val)}, test={len(ta_test)}"
    )
    all_tr_fams = f_tr | {r["family_id"] for r in ta_train}
    all_va_fams = f_va | ta_val_fams
    all_te_fams = f_te | ta_test_fams
    assert not (all_tr_fams & all_va_fams) and not (all_tr_fams & all_te_fams) and not (all_va_fams & all_te_fams), (
        "Global cross-track family leak detected!"
    )
    (TA_DIR / "track_a_questions_1320.json").write_text(json.dumps(ta_all, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Track B counts:", Counter((r["split"], r["scenario"]) for r in tb_all))
    print(f"Track B sharded into 30 shards of {len(shards[0])} items.")
    print(f"Track A real-RAG questions: train={len(ta_train)}, val={len(ta_val)}, test={len(ta_test)} (total={len(ta_all)})")


if __name__ == "__main__":
    main()
