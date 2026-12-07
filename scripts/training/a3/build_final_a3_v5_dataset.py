"""Assemble, verify, and tokenize the final 2,500-row 100%-Vietnamese A3 v5 dataset."""
from __future__ import annotations

import os

import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from transformers import AutoTokenizer

OUT_DIR = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a3_dataset_v5_vi_2500")
TRAIN_READY = OUT_DIR / "train_ready"
TRAIN_READY.mkdir(parents=True, exist_ok=True)

KEPT_VI = OUT_DIR / "pass2_rebuild/kept_vi_1818.jsonl"
REBUILT_682 = OUT_DIR / "pass2_rebuild/merged_682.json"
P3_OUT = OUT_DIR / "pass3_audit/outputs"
VAL_V5 = OUT_DIR / "eval_suites/validation_inputs_v5_vi.json"
TEST_V5 = OUT_DIR / "eval_suites/test_inputs_v5_vi.json"
TOKENIZER_DIR = Path(__file__).resolve().parents[3] / "data/models/Qwen--Qwen3-4B/1cfa9a7208912126459214e8b04321603b3df60c"

A3_V5_SYSTEM_PROMPT = (
    "Bạn là trợ lý y khoa AI. Hãy trả lời câu hỏi đầy đủ, mạch lạc, tự nhiên và chỉ dựa vào các đoạn tài liệu công khai bằng tiếng Việt được cung cấp "
    "(bao gồm hướng dẫn y tế và tóm tắt nghiên cứu khoa học đã được dịch chuẩn sang tiếng Việt). "
    "Trước khi trả lời, hãy phân tích trong thẻ <think>...</think> để tách các ý cần hỏi, đối chiếu từng đoạn nguồn [Px], "
    "chọn các đoạn phù hợp, loại các đoạn lệch khía cạnh hoặc không liên quan và nhận diện phần nào tài liệu chưa đề cập. "
    "Với các nghiên cứu lâm sàng hoặc phân tích gộp, hãy liệt kê rõ thiết kế nghiên cứu, từng nhóm can thiệp, mốc thời gian, "
    "chiều so sánh, chỉ số thống kê đúng nguyên văn và giới hạn bằng chứng trong <think> để tuyệt đối không đảo chiều so sánh, "
    "không biến quan sát thành nhân quả và không tự suy diễn mức độ an toàn hay giá trị p ngoài tài liệu. "
    "Chỉ sử dụng các đoạn nguồn đã chọn trong <think>, tuyệt đối không đưa thông tin từ các đoạn đã loại hoặc kiến thức ngoài tài liệu vào câu trả lời. "
    "Trong phạm vi các đoạn nguồn đã chọn, hãy giữ đầy đủ các bước, tiêu chí phân loại, điều kiện áp dụng, đối tượng, ngoại lệ, "
    "con số, đơn vị và gắn mã trích dẫn [Px] ngay sau từng thông tin tương ứng. "
    "Nếu tài liệu chỉ đáp ứng một phần, hãy trả lời đầy đủ phần có căn cứ rồi nêu rõ đúng phần còn thiếu; "
    "nếu tài liệu không đề cập, hãy từ chối trả lời lịch sự và nêu ngắn gọn phạm vi tài liệu hiện có."
)

P_CITE_RE = re.compile(r"\[(P\d+(?:\s*,\s*P\d+)*)\]")
I_CITE_RE = re.compile(r"\[I\d+(?:\s*,\s*I\d+)*\]")
EN_HEADER_RE = re.compile(r"(?m)^(INTRODUCTION|METHODS|RESULTS|CONCLUSIONS?|BACKGROUND|OBJECTIVES?|PURPOSE|MATERIALS AND METHODS):\s+[A-Z][a-z]+")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    kept = [json.loads(l) for l in KEPT_VI.read_text("utf-8").splitlines() if l.strip()]
    rebuilt = json.loads(REBUILT_682.read_text("utf-8"))

    # Apply any Pass 3 audited fixes
    fixes = {}
    audit_stats = Counter()
    if P3_OUT.exists():
        for p in sorted(P3_OUT.glob("shard_*.json")):
            for item in json.loads(p.read_text("utf-8")):
                verdict = item.get("verdict", "PASS")
                audit_stats[verdict] += 1
                if item.get("fixed_assistant"):
                    fixes[item["sample_id"]] = item["fixed_assistant"].strip()
    print(f"Pass 3 audit stats: {dict(audit_stats)} | fixes applied: {len(fixes)}", flush=True)

    tok = AutoTokenizer.from_pretrained(str(TOKENIZER_DIR), local_files_only=True)

    val_users = {r["user"].strip() for r in json.loads(VAL_V5.read_text("utf-8"))}
    test_users = {r["user"].strip() for r in json.loads(TEST_V5.read_text("utf-8"))}

    final_rows = []
    seen_users = set()
    max_len = 0
    total_sup_tokens = 0
    errors = []

    def add_row(meta: dict, user_text: str, assistant_text: str):
        nonlocal max_len, total_sup_tokens
        sid = meta["sample_id"]
        u = user_text.strip()
        a = assistant_text.strip()
        if u in seen_users:
            errors.append(f"{sid}: duplicate user input")
        seen_users.add(u)
        if u in val_users or u in test_users:
            errors.append(f"{sid}: leaked into val/test!")
        if EN_HEADER_RE.search(u):
            errors.append(f"{sid}: English abstract text still in user input")
        if not a.startswith("<think>") or "</think>" not in a:
            errors.append(f"{sid}: missing <think> boundary")
        if I_CITE_RE.search(a):
            errors.append(f"{sid}: [Ix] leak in assistant")
        ans = a.split("</think>", 1)[1].strip() if "</think>" in a else a
        valid_p = set(re.findall(r"\[(P\d+)\]", u))
        used_p = {k.strip() for m in P_CITE_RE.finditer(ans) for k in m.group(1).split(",")}
        if used_p - valid_p:
            errors.append(f"{sid}: invalid citations {sorted(used_p - valid_p)}")

        msgs = [
            {"role": "system", "content": A3_V5_SYSTEM_PROMPT},
            {"role": "user", "content": u},
            {"role": "assistant", "content": a},
        ]
        prompt_ids = tok.apply_chat_template(msgs[:2], tokenize=True, add_generation_prompt=True, enable_thinking=True)
        full_ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, enable_thinking=True)
        rlen = len(full_ids)
        sup_len = rlen - len(prompt_ids)
        if rlen > 4096:
            errors.append(f"{sid}: rendered_tokens={rlen} > 4096")
        max_len = max(max_len, rlen)
        total_sup_tokens += sup_len
        final_rows.append({
            "sample_id": sid,
            "family_id": meta["family_id"],
            "sample_group": meta["sample_group"],
            "domain": meta["domain"],
            "source_languages": ["vi"],
            "orig_source_languages": meta.get("orig_source_languages", meta.get("source_languages", ["vi"])),
            "source_types": meta["source_types"],
            "rendered_tokens": rlen,
            "messages": msgs,
        })

    for r in kept:
        add_row(r, r["messages"][1]["content"], r["messages"][2]["content"])

    for r in rebuilt:
        asst = fixes.get(r["sample_id"], r["assistant"])
        add_row(r, r["user"], asst)

    if errors:
        print(f"VALIDATION FAILED ({len(errors)} errors):\n" + "\n".join(errors[:30]))
        raise SystemExit(1)

    jsonl_path = TRAIN_READY / "train_a3_v5_thinking.jsonl"
    gz_path = TRAIN_READY / "train_a3_v5_thinking.jsonl.gz"
    content = "\n".join(json.dumps(r, ensure_ascii=False) for r in final_rows) + "\n"
    jsonl_path.write_text(content, encoding="utf-8")
    with gzip.open(gz_path, "wt", encoding="utf-8") as gf:
        gf.write(content)

    manifest = {
        "version": "a3_thinking_v5_vi",
        "rows": len(final_rows),
        "unique_inputs": len(seen_users),
        "max_rendered_tokens": max_len,
        "total_supervised_tokens": total_sup_tokens,
        "by_group": dict(Counter(r["sample_group"] for r in final_rows)),
        "by_domain": dict(Counter(r["domain"] for r in final_rows)),
        "by_orig_lang": dict(Counter("+".join(r["orig_source_languages"]) for r in final_rows)),
        "pass3_audit": dict(audit_stats),
        "pass3_fixes": len(fixes),
        "sha256_jsonl": sha256_file(jsonl_path),
        "sha256_gz": sha256_file(gz_path),
        "system_prompt": A3_V5_SYSTEM_PROMPT,
    }
    (TRAIN_READY / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("SUCCESS! Manifest:", json.dumps({k: v for k, v in manifest.items() if k != "system_prompt"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
