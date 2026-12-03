"""Run real A2 v2 + A3 v5 batched inference for Track A (1,320 real-RAG pairs) on Colab A100.

Uses vLLM continuous batching when available (~10 min total for A2 + A3 on A100),
with automatic fallback to HF Transformers left-padded BF16 batching.
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE_MODEL = "Qwen/Qwen3-4B"
BASE_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"

A2_SYSTEM_PROMPT = (
    "Bạn là trợ lý y khoa AI. Hãy trả lời câu hỏi đầy đủ, mạch lạc, tự nhiên và chỉ dựa vào các đoạn tài liệu được cung cấp. "
    "Trước khi trả lời, hãy phân tích trong thẻ <think>...</think> để tách các ý cần hỏi, đối chiếu từng đoạn nguồn [Ix], "
    "chọn các đoạn phù hợp, loại các đoạn lệch khía cạnh hoặc không liên quan và nhận diện phần nào tài liệu chưa đề cập. "
    "Chỉ sử dụng các đoạn nguồn đã chọn trong <think>, tuyệt đối không đưa thông tin từ các đoạn đã loại hoặc kiến thức ngoài tài liệu vào câu trả lời. "
    "Trong phạm vi các đoạn nguồn đã chọn, hãy đối chiếu lại nguyên văn để giữ đầy đủ các bước, tiêu chí phân loại, điều kiện áp dụng, "
    "đối tượng, ngoại lệ, con số, đơn vị và gắn mã trích dẫn [Ix] ngay sau từng thông tin tương ứng. "
    "Nếu tài liệu chỉ đáp ứng một phần, hãy trả lời đầy đủ phần có căn cứ rồi nêu rõ đúng phần còn thiếu; "
    "nếu tài liệu không đề cập, hãy từ chối trả lời lịch sự và nêu ngắn gọn phạm vi tài liệu hiện có."
)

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

IN_GZ = Path("/content/track_a_retrieved_1320.json.gz")
IN_JSON = Path("/content/track_a_retrieved_1320.json")
A2_ADAPTER_DIR = Path("/content/a2_v2_adapter")
A3_ADAPTER_DIR = Path("/content/a3_v5_run/adapter_epoch_3")
CKPT_A2 = Path("/content/track_a_a2_done.json")
OUT_JSON = Path("/content/track_a_real_a2_a3_1320.json")
OUT_GZ = Path("/content/track_a_real_a2_a3_1320.json.gz")

MAX_NEW_TOKENS = 1600


def split_think(raw: str) -> tuple[str, str, bool]:
    raw = (raw or "").strip()
    think, sep, ans = raw.partition("</think>")
    if not sep:
        return "", raw, True
    ans_clean = ans.strip()
    if ans_clean.startswith("Trả lời câu hỏi:"):
        ans_clean = ans_clean[len("Trả lời câu hỏi:"):].lstrip()
    return think.replace("<think>", "", 1).strip(), ans_clean, False


def merge_adapter_to_disk(adapter_dir: Path, merged_dir: Path):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Merging {adapter_dir} -> {merged_dir} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map="cpu"
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    merged = model.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tok.save_pretrained(str(merged_dir))
    del merged, model, base
    gc.collect()
    print(f"Merged in {time.perf_counter()-t0:.1f}s", flush=True)


VLLM_WORKER_CODE = r'''
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

def main():
    merged_dir, prompts_path, out_path, max_tokens = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    prompts = json.loads(Path(prompts_path).read_text("utf-8"))
    from vllm import LLM, SamplingParams
    t0 = time.perf_counter()
    llm = LLM(
        model=merged_dir,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.92,
        max_num_seqs=128,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outputs = llm.generate(prompts, params)
    texts = [o.outputs[0].text.strip() for o in outputs]
    total_toks = sum(len(o.outputs[0].token_ids) for o in outputs)
    dt = time.perf_counter() - t0
    print(f"[vLLM worker] DONE {len(texts)} prompts, {total_toks} output tokens in {dt:.1f}s ({total_toks/max(dt,1e-6):.1f} tok/s)", flush=True)
    Path(out_path).write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")

if __name__ == "__main__":
    main()
'''


def run_vllm_batch(merged_dir: Path, prompts: list[str], label: str) -> list[str]:
    t0 = time.perf_counter()
    worker_py = Path("/content/vllm_worker.py")
    prompts_p = Path(f"/content/prompts_{label}.json")
    out_p = Path(f"/content/outputs_{label}.json")
    worker_py.write_text(VLLM_WORKER_CODE, encoding="utf-8")
    prompts_p.write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
    if out_p.exists():
        out_p.unlink()
    print(f"[{label}] Launching standalone vLLM subprocess on {len(prompts)} prompts (max_num_seqs=128, prefix_cache=True)...", flush=True)
    proc = subprocess.Popen(
        [sys.executable, str(worker_py), str(merged_dir), str(prompts_p), str(out_p), str(MAX_NEW_TOKENS)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    if rc != 0 or not out_p.exists():
        raise RuntimeError(f"vLLM subprocess exited with code {rc}")
    texts = json.loads(out_p.read_text("utf-8"))
    print(f"[{label}] vLLM DONE {len(texts)} prompts in {time.perf_counter()-t0:.1f}s", flush=True)
    return texts


def run_hf_batch(adapter_dir: Path, prompts: list[str], label: str, batch_size: int = 40) -> list[str]:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print(f"[{label}] Starting HF BF16 fallback (bs={batch_size}) on {len(prompts)} prompts...", flush=True)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload().eval()

    indexed = sorted(enumerate(prompts), key=lambda x: len(x[1]))
    results = [""] * len(prompts)
    for start in range(0, len(indexed), batch_size):
        batch = indexed[start : start + batch_size]
        enc = tok([p for _, p in batch], return_tensors="pt", padding=True, truncation=True, max_length=2560, add_special_tokens=False).to("cuda")
        plen = enc["input_ids"].shape[1]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, temperature=None, top_p=None, top_k=None,
                use_cache=True, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
            )
        for j, (orig_i, _) in enumerate(batch):
            gen = out[j, plen:]
            eos = (gen == tok.eos_token_id).nonzero(as_tuple=True)[0]
            if len(eos) > 0:
                gen = gen[: int(eos[0])]
            results[orig_i] = tok.decode(gen, skip_special_tokens=False).strip()
        del enc, out
        torch.cuda.empty_cache()
        if (start // batch_size) % 4 == 0 or start + batch_size >= len(indexed):
            print(f"  [{label}] {min(start+batch_size, len(indexed))}/{len(indexed)} ({time.perf_counter()-t0:.1f}s)", flush=True)
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    return results


def try_ensure_vllm() -> bool:
    try:
        from vllm import LLM, SamplingParams  # noqa: F401
        return True
    except Exception:
        pass
    print("Installing vLLM (with deps) for 10x faster A100 inference...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "vllm"], capture_output=False)
    try:
        from vllm import LLM, SamplingParams  # noqa: F401
        print("vLLM ready!", flush=True)
        return True
    except Exception as exc:
        print(f"vLLM unavailable ({exc}); using HF BF16 batching.", flush=True)
        return False


def main():
    t_all = time.perf_counter()
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], capture_output=True)
    if IN_GZ.exists() and not IN_JSON.exists():
        IN_JSON.write_bytes(gzip.decompress(IN_GZ.read_bytes()))
    records = json.loads(IN_JSON.read_text("utf-8"))
    print(f"Loaded {len(records)} Track A retrieved records.", flush=True)

    # Reassemble A2 adapter if uploaded as chunks
    if not (A2_ADAPTER_DIR / "adapter_model.safetensors").exists():
        parts = sorted(Path("/content").glob("a2_v2_adapter.tar.gz.part*"))
        if parts:
            tar_p = Path("/content/a2_v2_adapter.tar.gz")
            with tar_p.open("wb") as fout:
                for p in parts:
                    fout.write(p.read_bytes())
            A2_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["tar", "-xzf", str(tar_p), "-C", str(A2_ADAPTER_DIR)])
            print(f"Extracted A2 v2 adapter to {A2_ADAPTER_DIR}", flush=True)

    # Reassemble A3 v5 adapter if uploaded as chunks
    if not (A3_ADAPTER_DIR / "adapter_model.safetensors").exists():
        parts = sorted(Path("/content").glob("adapter_epoch_3.tar.gz.part*"))
        if parts:
            tar_p = Path("/content/a3_v5_adapter.tar.gz")
            with tar_p.open("wb") as fout:
                for p in parts:
                    fout.write(p.read_bytes())
            A3_ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["tar", "-xzf", str(tar_p), "-C", str(A3_ADAPTER_DIR)])
            # Handle case where tar extracted a nested folder
            nested = A3_ADAPTER_DIR / "adapter_epoch_3"
            if nested.is_dir() and (nested / "adapter_model.safetensors").exists():
                for f in nested.iterdir():
                    shutil.move(str(f), str(A3_ADAPTER_DIR / f.name))
            print(f"Extracted A3 v5 adapter to {A3_ADAPTER_DIR}", flush=True)

    assert (A2_ADAPTER_DIR / "adapter_model.safetensors").exists(), f"Missing {A2_ADAPTER_DIR}"
    assert (A3_ADAPTER_DIR / "adapter_model.safetensors").exists(), f"Missing {A3_ADAPTER_DIR}"

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)

    use_vllm = try_ensure_vllm()

    def infer_with_adapter(adapter_dir: Path, prompts: list[str], label: str) -> list[str]:
        nonlocal use_vllm
        if use_vllm:
            merged_tmp = Path(f"/content/merged_{label}_tmp")
            try:
                merge_adapter_to_disk(adapter_dir, merged_tmp)
                out = run_vllm_batch(merged_tmp, prompts, label)
                shutil.rmtree(merged_tmp, ignore_errors=True)
                return out
            except Exception as exc:
                print(f"[{label}] vLLM runtime error ({exc}); falling back to HF BF16...", flush=True)
                shutil.rmtree(merged_tmp, ignore_errors=True)
                use_vllm = False
        return run_hf_batch(adapter_dir, prompts, label, batch_size=40)

    # Phase 1: A2 v2 inference on all 1,320 records
    if CKPT_A2.exists():
        print("Resuming from existing A2 checkpoint...", flush=True)
        records = json.loads(CKPT_A2.read_text("utf-8"))
    else:
        a2_prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": A2_SYSTEM_PROMPT}, {"role": "user", "content": r["a2_user"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            for r in records
        ]
        a2_raws = infer_with_adapter(A2_ADAPTER_DIR, a2_prompts, "A2_v2")

        for r, raw in zip(records, a2_raws):
            th, ans, miss = split_think(raw)
            r["a2_raw"] = raw
            r["a2_thinking"] = th
            r["a2_text"] = ans
            r["a2_missing_think"] = miss
        CKPT_A2.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
        print(f"Saved A2 checkpoint ({len(records)} rows).", flush=True)

    # Phase 2: A3 v5 inference on all records with non-empty a3_user
    a3_indices = [i for i, r in enumerate(records) if r.get("a3_user", "").strip()]
    print(f"Running A3 v5 on {len(a3_indices)}/{len(records)} records with retrieved public docs...", flush=True)
    a3_prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": A3_V5_SYSTEM_PROMPT}, {"role": "user", "content": records[i]["a3_user"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        for i in a3_indices
    ]
    a3_raws = infer_with_adapter(A3_ADAPTER_DIR, a3_prompts, "A3_v5") if a3_prompts else []

    for r in records:
        r.setdefault("a3_raw", "")
        r.setdefault("a3_thinking", "")
        r.setdefault("a3_text", "")
        r.setdefault("a3_missing_think", False)
    for idx, raw in zip(a3_indices, a3_raws):
        th, ans, miss = split_think(raw)
        records[idx]["a3_raw"] = raw
        records[idx]["a3_thinking"] = th
        records[idx]["a3_text"] = ans
        records[idx]["a3_missing_think"] = miss

    # Strip heavy raw RAG prompts? Keep compact summary + outputs so download is small (~4 MB gz)!
    compact = []
    for r in records:
        compact.append({
            "a4_id": r["a4_id"],
            "split": r["split"],
            "family_id": r["family_id"],
            "question": r["question"],
            "i_ids": r["i_ids"],
            "p_ids": r["p_ids"],
            "a2_text": r["a2_text"],
            "a2_missing_think": r["a2_missing_think"],
            "a3_text": r["a3_text"],
            "a3_missing_think": r["a3_missing_think"],
        })
    OUT_JSON.write_text(json.dumps(compact, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_bytes = OUT_JSON.read_bytes()
    OUT_GZ.write_bytes(gzip.compress(raw_bytes, compresslevel=6))
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"ALL DONE in {time.perf_counter()-t_all:.1f}s! rows={len(compact)} gz={OUT_GZ.stat().st_size/1e6:.2f}MB sha256={sha}", flush=True)


if __name__ == "__main__":
    main()
