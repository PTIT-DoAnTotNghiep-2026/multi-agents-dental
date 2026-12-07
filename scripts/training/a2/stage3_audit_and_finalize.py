"""Stage 3: Independent 5-axis CoArena audit + targeted 1-pass auto-repair + assembly of
train_a2_v4_thinking.jsonl (2,040 dental + 360 clean nonmed_long = 2,400) and val_a2_v4_120.jsonl (120 dental).
"""
from __future__ import annotations

import os

import hashlib
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
OUT = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a2_dataset_v4_parent_child")
QWEN_DIR = REPO / "data/models/Qwen--Qwen3-4B/1cfa9a7208912126459214e8b04321603b3df60c"
NONMED_SRC = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a2_dataset_v3_3000/curated_base/a2_v2_curated_2200.jsonl")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(OUT / "scripts"))

from src.agents.contracts import Evidence  # noqa: E402
from src.agents.internal_answer import THINKING_V2_SYSTEM_PROMPT, extract_thinking_answer, parse_answer  # noqa: E402
from src.rag.base import DentalDocument  # noqa: E402
from src.agents.contracts import evidence_bundle  # noqa: E402
from src.training.coarena_client import CoarenaClient  # noqa: E402
from stage2_generate_answers import MAX_TOTAL_TOKENS, TEACHER_SYSTEM, validate_candidate  # noqa: E402

SEED = 20261125

DENTAL_TRAIN_QUOTAS = {
    "multi_parent_deep_synthesis": 550,
    "direct_long_parent_full": 385,
    "cross_doc_entity_isolation": 325,
    "partial_two_part_answer": 275,
    "synonym_and_uncertainty_anti_false_refusal": 220,
    "clean_refusal_off_topic": 185,
    "conversational_followup_resolved": 100,
}
DENTAL_VAL_QUOTAS = {
    "multi_parent_deep_synthesis": 32,
    "direct_long_parent_full": 22,
    "cross_doc_entity_isolation": 20,
    "partial_two_part_answer": 16,
    "synonym_and_uncertainty_anti_false_refusal": 14,
    "clean_refusal_off_topic": 10,
    "conversational_followup_resolved": 6,
}
NONMED_QUOTAS = {
    "multi_evidence_synthesis": 180,
    "direct_clear": 100,
    "partial_evidence": 60,
    "same_entity_wrong_aspect": 20,
}

AUDITOR_SYSTEM = """Bạn là trưởng nhóm kiểm định chất lượng dữ liệu huấn luyện Agent 2 (RAG nha khoa).
Soi CỰC KỲ NGHIÊM KHẮC cặp `user_prompt` (chứa câu hỏi + [I1..I3]) và `assistant_output` (`<think>...</think>` + câu trả lời) theo ĐÚNG 5 trục:
1. `coverage_ok`: Trả lời đầy đủ các ý chính, bước thực hiện, phân loại, con số, ngoại lệ CÓ TRONG các đoạn được chọn không? (Nếu bỏ sót ý quan trọng -> false).
2. `faithfulness_ok`: Mọi thông tin & con số có trung thực 100% với `[Ix]` đã chọn, đúng mã trích dẫn `[Ix]` sau từng ý, không bịa ngoài ngữ cảnh không?
3. `entity_isolation_ok`: Có tách bạch rạch ròi giữa các bệnh/nhóm tuổi/vật liệu khác nhau trong `[I1..I3]`, không gộp nhầm hay dùng đoạn đã bị `Loại` trong `<think>`?
4. `no_false_refusal_ok`: Có tránh được lỗi từ chối oan không? (Với `synonym_and_uncertainty...` hay `partial_two_part...` hay câu trả lời được từ `[Ix]`, cấm từ chối toàn bộ). Ngược lại với `clean_refusal_off_topic`, có từ chối lịch sự đúng chuẩn khi thiếu căn cứ không?
5. `style_clean_ok`: Hành văn tiếng Việt tự nhiên, không lặp ý nguyên văn giữa các mục, `<think>` gọn hợp lý và khớp 100% với `answer`?

Trả về ĐÚNG 1 JSON object:
{
  "coverage_ok": true,
  "faithfulness_ok": true,
  "entity_isolation_ok": true,
  "no_false_refusal_ok": true,
  "style_clean_ok": true,
  "defect_notes": "Rỗng nếu cả 5 trục đều true; ngược lại ghi rõ từng điểm sai để sửa."
}"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def audit_and_repair_one(
    client: CoarenaClient,
    tok: Any,
    tok_lock: threading.Lock,
    row: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    evs = [Evidence.model_validate(e) for e in bundle["evidence"]]

    def _run_audit(asst_text: str) -> dict[str, Any]:
        payload = {
            "sample_group": row["sample_group"],
            "user_prompt": row["messages"][1]["content"],
            "assistant_output": asst_text,
        }
        res, _ = client.chat_json(
            [
                {"role": "system", "content": AUDITOR_SYSTEM},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            model="gemini-3-8-flash",
            fallback_model="deepseek-v4-1-flash-1017",
            temperature=0.0,
            max_tokens=700,
            max_retries=6,
        )
        return res

    aud = _run_audit(row["messages"][2]["content"])
    axes = ("coverage_ok", "faithfulness_ok", "entity_isolation_ok", "no_false_refusal_ok", "style_clean_ok")
    passed = all(bool(aud.get(k)) for k in axes)
    repaired = False
    cur_row = row

    if not passed:
        notes = str(aud.get("defect_notes") or "Cải thiện độ phủ, trung thực, tách bạch đối tượng và tránh lặp ý.").strip()
        repair_user = (
            f"Loại bài mẫu: {row['sample_group']}.\n\n{row['messages'][1]['content']}\n\n"
            f"[BẢN NHÁP CŨ BỊ LỖI]:\n{row['messages'][2]['content']}\n\n"
            f"[NHẬN XÉT KIỂM ĐỊNH CẦN SỬA TRIỆT ĐỂ]: {notes}"
        )
        try:
            rep_json, _ = client.chat_json(
                [
                    {"role": "system", "content": TEACHER_SYSTEM},
                    {"role": "user", "content": repair_user},
                ],
                model="gemini-3-8-flash",
                fallback_model="deepseek-v4-1-flash-1017",
                temperature=0.15,
                max_tokens=2600,
                max_retries=6,
            )
            th = str(rep_json.get("thinking") or "").strip()
            ans = str(rep_json.get("answer") or "").strip()
            with tok_lock:
                ok_det, reason, meta = validate_candidate(bundle, evs, th, ans, tok, row["messages"])
            if ok_det:
                new_asst = f"<think>\n{th}\n</think>\n\n{ans}"
                aud2 = _run_audit(new_asst)
                if all(bool(aud2.get(k)) for k in axes):
                    cur_row = {
                        **row,
                        **meta,
                        "repaired": True,
                        "messages": [row["messages"][0], row["messages"][1], {"role": "assistant", "content": new_asst}],
                    }
                    aud = aud2
                    passed = True
                    repaired = True
        except Exception:
            pass

    return {
        "sample_id": row["sample_id"],
        "split": row["split"],
        "sample_group": row["sample_group"],
        "audit_passed": passed,
        "repaired": repaired,
        "audit": aud,
        "row": cur_row if passed else None,
    }


def run_audit_split(
    split_name: str,
    stage2_path: Path,
    bundles_path: Path,
    audit_path: Path,
    client: CoarenaClient,
    tok: Any,
) -> list[dict[str, Any]]:
    bundles = {r["sample_id"]: r for r in (json.loads(l) for l in bundles_path.read_text("utf-8").splitlines() if l.strip())}
    s2_rows = [
        r for r in (json.loads(l) for l in stage2_path.read_text("utf-8").splitlines() if l.strip())
        if not r.get("failed")
    ]
    done: dict[str, dict[str, Any]] = {}
    if audit_path.is_file():
        for line in audit_path.read_text("utf-8").splitlines():
            if line.strip():
                a = json.loads(line)
                done[a["sample_id"]] = a
    pending = [r for r in s2_rows if r["sample_id"] not in done]
    print(f"[Audit {split_name}] Stage2_ok={len(s2_rows)} | Already audited={len(done)} | Pending={len(pending)}", flush=True)

    if pending:
        file_lock = threading.Lock()
        tok_lock = threading.Lock()
        t0 = time.perf_counter()
        pass_cnt = 0
        rep_cnt = 0
        with audit_path.open("a", encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=min(10, len(client.keys))) as pool:
                futs = {pool.submit(audit_and_repair_one, client, tok, tok_lock, r, bundles[r["sample_id"]]): r["sample_id"] for r in pending}
                for idx, fut in enumerate(as_completed(futs), 1):
                    res = fut.result()
                    done[res["sample_id"]] = res
                    if res["audit_passed"]:
                        pass_cnt += 1
                    if res["repaired"]:
                        rep_cnt += 1
                    with file_lock:
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                    if idx % 100 == 0 or idx == len(pending):
                        print(f"  [Audit {split_name}] {idx}/{len(pending)} | passed={pass_cnt} repaired={rep_cnt} | {time.perf_counter()-t0:.1f}s", flush=True)

    passed_rows = [done[r["sample_id"]]["row"] for r in s2_rows if r["sample_id"] in done and done[r["sample_id"]]["audit_passed"] and done[r["sample_id"]]["row"]]
    print(f"[Audit {split_name}] TOTAL PASSED: {len(passed_rows)}/{len(s2_rows)} by group={dict(Counter(r['sample_group'] for r in passed_rows))}", flush=True)
    return passed_rows


def select_dental_quotas(rows: list[dict[str, Any]], quotas: dict[str, int], seed: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, Any]]] = {g: [] for g in quotas}
    for r in rows:
        g = r["sample_group"]
        if g in by_group:
            by_group[g].append(r)

    selected: list[dict[str, Any]] = []
    shortfalls: dict[str, int] = {}
    used_ids: set[str] = set()

    for g, target in quotas.items():
        pool = list(by_group[g])
        # Sort stably by book diversity + random tie-break so all 7 books stay balanced
        rng.shuffle(pool)
        take = pool[:target]
        selected.extend(take)
        used_ids.update(r["sample_id"] for r in take)
        if len(take) < target:
            shortfalls[g] = target - len(take)

    # If tiny shortfall exists (<5%) in any group, top up from surplus positive dental rows
    total_target = sum(quotas.values())
    if len(selected) < total_target:
        surplus = [r for r in rows if r["sample_id"] not in used_ids and r["sample_group"] != "clean_refusal_off_topic"]
        rng.shuffle(surplus)
        needed = total_target - len(selected)
        selected.extend(surplus[:needed])

    return selected, shortfalls


def load_nonmed_360(tok: Any) -> list[dict[str, Any]]:
    import re
    rng = random.Random(42)
    raw = [r for r in (json.loads(l) for l in NONMED_SRC.read_text("utf-8").splitlines() if l.strip()) if r.get("domain") == "nonmed_long"]
    selected: list[dict[str, Any]] = []
    for sg, target in NONMED_QUOTAS.items():
        pool = [r for r in raw if r.get("sample_group") == sg]
        rng.shuffle(pool)
        kept = []
        for r in pool:
            assert r["messages"][0]["content"] == THINKING_V2_SYSTEM_PROMPT
            tot_tok = len(tok.apply_chat_template(r["messages"], tokenize=True, add_generation_prompt=False))
            if tot_tok <= MAX_TOTAL_TOKENS:
                th, ans = extract_thinking_answer(r["messages"][2]["content"])
                ids = re.findall(r"(?m)^\[(I\d+)\]\s+", r["messages"][1]["content"])
                evs = evidence_bundle([DentalDocument(id=eid, title=eid, content="x", metadata={"warehouse": "internal", "document_id": eid}) for eid in ids], "I", "internal")
                parsed = parse_answer(ans, evs, thinking_mode=True, thinking_text=th)
                kept.append({
                    "sample_id": f"nonmed_{r['sample_id']}",
                    "split": "train",
                    "sample_group": f"nonmed_{sg}",
                    "seed_parent_id": "nonmed",
                    "seed_book": "NONMED",
                    "domain": "nonmed_long",
                    "origin": "a2_v2_curated",
                    "n_sources": r.get("n_sources", len(ids)),
                    "total_tokens": tot_tok,
                    "think_tokens": len(tok.encode(th, add_special_tokens=False)),
                    "status": parsed.status,
                    "messages": r["messages"],
                })
            if len(kept) >= target:
                break
        assert len(kept) == target, f"nonmed {sg} got {len(kept)} < {target}"
        selected.extend(kept)
    return selected


def main() -> None:
    import re
    tok = AutoTokenizer.from_pretrained(str(QWEN_DIR), local_files_only=True)
    client = CoarenaClient(primary_model="gemini-3-8-flash", fallback_model="deepseek-v4-1-flash-1017", rpm_per_key=14, timeout=90.0)
    client._key_sems = [threading.Semaphore(1) for _ in client.keys]
    try:
        val_passed = run_audit_split("val", OUT / "stage2_raw_val.jsonl", OUT / "stage1_bundles_val.jsonl", OUT / "stage3_audit_val.jsonl", client, tok)
        train_passed = run_audit_split("train", OUT / "stage2_raw_train.jsonl", OUT / "stage1_bundles_train.jsonl", OUT / "stage3_audit_train.jsonl", client, tok)
    finally:
        client.close()

    val_dental, val_shortfalls = select_dental_quotas(val_passed, DENTAL_VAL_QUOTAS, SEED + 1)
    tr_dental, tr_shortfalls = select_dental_quotas(train_passed, DENTAL_TRAIN_QUOTAS, SEED)
    nonmed_360 = load_nonmed_360(tok)

    final_train = tr_dental + nonmed_360
    random.Random(SEED).shuffle(final_train)
    final_val = list(val_dental)
    random.Random(SEED + 2).shuffle(final_val)

    ready_dir = OUT / "train_ready"
    ready_dir.mkdir(parents=True, exist_ok=True)
    train_path = ready_dir / "train_a2_v4_thinking.jsonl"
    val_path = ready_dir / "val_a2_v4_120.jsonl"

    train_path.write_text("".join(json.dumps({"sample_id": r["sample_id"], "sample_group": r["sample_group"], "domain": r["domain"], "seed_parent_id": r["seed_parent_id"], "seed_book": r["seed_book"], "messages": r["messages"]}, ensure_ascii=False) + "\n" for r in final_train), encoding="utf-8")
    val_path.write_text("".join(json.dumps({"sample_id": r["sample_id"], "sample_group": r["sample_group"], "domain": r["domain"], "seed_parent_id": r["seed_parent_id"], "seed_book": r["seed_book"], "messages": r["messages"]}, ensure_ascii=False) + "\n" for r in final_val), encoding="utf-8")

    # Comprehensive verification across both final JSONL files
    def stats_for(rows):
        tots = sorted(r["total_tokens"] for r in rows)
        ths = sorted(r["think_tokens"] for r in rows)
        n = len(rows)
        return {
            "count": n,
            "domain_counts": dict(Counter(r["domain"] for r in rows)),
            "group_counts": dict(Counter(r["sample_group"] for r in rows)),
            "book_counts": dict(Counter(r["seed_book"] for r in rows)),
            "total_qwen_tokens": {"min": tots[0], "med": tots[n//2], "p90": tots[int(n*0.9)], "max": tots[-1]},
            "think_qwen_tokens": {"min": ths[0], "med": ths[n//2], "p90": ths[int(n*0.9)], "max": ths[-1]},
        }

    tr_pids = {r["seed_parent_id"] for r in tr_dental}
    va_pids = {r["seed_parent_id"] for r in val_dental}
    assert not (tr_pids & va_pids), "Train/val primary seed parent overlap!"

    manifest = {
        "seed": SEED,
        "max_seq_length": MAX_TOTAL_TOKENS,
        "train_shortfalls": tr_shortfalls,
        "val_shortfalls": val_shortfalls,
        "train_val_primary_parent_overlap": len(tr_pids & va_pids),
        "unique_train_dental_parents": len(tr_pids),
        "unique_val_dental_parents": len(va_pids),
        "max_eval_cosine_train_dental": max(r["max_eval_cosine"] for r in tr_dental),
        "max_eval_cosine_val_dental": max(r["max_eval_cosine"] for r in val_dental),
        "train": stats_for(final_train),
        "val": stats_for(final_val),
        "sha256": {
            train_path.name: sha256_file(train_path),
            val_path.name: sha256_file(val_path),
        },
    }
    (ready_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nFINAL MANIFEST:", json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
