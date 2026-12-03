"""Train A2 v4 (a2_thinking_v2) on Qwen/Qwen3-4B BF16 LoRA (r=32, 3 epochs, max_seq=6144)
with max-GPU-utilization (SDPA/TF32, LengthBucketBatchSampler, Liger chunked CE if available,
VRAM-scaled batch size) + standalone vLLM val120 evaluation (max_model_len=8192).
"""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

BASE_MODEL = "Qwen/Qwen3-4B"
BASE_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
SEED = 42
MAX_SEQ_LENGTH = 6144

RECIPE = {
    "protocol": "a2_thinking_v2",
    "lora_rank": 32,
    "lora_alpha": 64,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "epochs": 3,
    "effective_batch_size": 8,
    "lr": 1.0e-4,
    "warmup_ratio": 0.05,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
}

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

VLLM_EVAL_WORKER = r'''
import json, os, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

def main():
    merged_dir, prompts_p, out_p = sys.argv[1], sys.argv[2], sys.argv[3]
    prompts = json.loads(Path(prompts_p).read_text("utf-8"))
    from vllm import LLM, SamplingParams
    t0 = time.perf_counter()
    llm = LLM(
        model=merged_dir, dtype="bfloat16", max_model_len=8192,
        gpu_memory_utilization=0.90, max_num_seqs=64, enable_prefix_caching=True,
    )
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=2048))
    texts = [o.outputs[0].text.strip() for o in outs]
    lens = [len(o.outputs[0].token_ids) for o in outs]
    reasons = [o.outputs[0].finish_reason for o in outs]
    dt = time.perf_counter() - t0
    print(f"[vLLM eval] {len(texts)} prompts, {sum(lens)} toks in {dt:.1f}s ({sum(lens)/max(dt,1e-6):.1f} tok/s)", flush=True)
    Path(out_p).write_text(json.dumps({"texts": texts, "lens": lens, "reasons": reasons, "seconds": round(dt, 2)}, ensure_ascii=False), encoding="utf-8")

if __name__ == "__main__":
    main()
'''


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl_maybe_gz(path: Path) -> list[dict]:
    if not path.exists():
        gz = Path(str(path) + ".gz")
        if gz.exists():
            raw_bytes = gzip.decompress(gz.read_bytes())
            return [json.loads(l) for l in raw_bytes.decode("utf-8").splitlines() if l.strip()]
        raise FileNotFoundError(f"Missing {path} (or .gz)")
    return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]


def encode_thinking_row(tokenizer, row: dict, limit: int = MAX_SEQ_LENGTH) -> dict:
    msgs = row["messages"]
    prompt_text = tokenizer.apply_chat_template(
        msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    full_text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False
    )
    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(full_ids) > limit:
        raise ValueError(f"Row {row.get('sample_id')} exceeds {limit} tokens ({len(full_ids)})")
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
    return {"input_ids": full_ids, "labels": labels}


def pack_and_chunk(folder: Path, out_dir: Path, name: str, chunk_bytes: int = 20 * 1024 * 1024) -> dict:
    tar_path = out_dir / f"{name}.tar.gz"
    with tarfile.open(tar_path, "w:gz", compresslevel=1) as tf:
        for f in sorted(folder.iterdir()):
            if f.is_file():
                tf.add(f, arcname=f.name)
    data = tar_path.read_bytes()
    parts = []
    for i in range(0, len(data), chunk_bytes):
        p = out_dir / f"{name}.tar.gz.part{i // chunk_bytes:02d}"
        p.write_bytes(data[i : i + chunk_bytes])
        parts.append({"name": p.name, "size": p.stat().st_size, "sha256": sha256_file(p)})
    return {"tar_name": tar_path.name, "tar_size": len(data), "tar_sha256": sha256_file(tar_path), "parts": parts}


def eval_val120_fast(adapter_dir: Path, tokenizer, val_rows: list[dict], out_path: Path, work_dir: Path, label: str) -> dict:
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    SRC_HDR = re.compile(r"(?m)^\[(I\d+)\][ \t]+")
    CITE_RE = re.compile(r"\[(I\d+(?:\s*,\s*I\d+)*)\]")
    FOREIGN_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
    GAP_CUES = ("chưa đề cập", "không đề cập", "chưa nêu", "không nêu", "chưa có thông tin", "không có thông tin", "chưa trình bày", "còn thiếu", "chưa đủ", "không đủ")

    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": r["messages"][0]["content"]}, {"role": "user", "content": r["messages"][1]["content"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        for r in val_rows
    ]

    merged_dir = work_dir / f"_merged_eval_{label}"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map="cpu")
    merged = PeftModel.from_pretrained(base, str(adapter_dir)).merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    del merged, base
    gc.collect()
    torch.cuda.empty_cache()

    use_vllm = False
    try:
        from vllm import LLM  # noqa: F401
        use_vllm = True
    except Exception as exc:
        print(f"vLLM not installed ({exc}); trying HF BF16 fallback...", flush=True)

    texts, lens, reasons = None, None, None
    if use_vllm:
        try:
            wp = work_dir / "_vllm_eval_worker.py"
            pp = work_dir / f"_eval_prompts_{label}.json"
            op_tmp = work_dir / f"_eval_outputs_{label}.json"
            wp.write_text(VLLM_EVAL_WORKER, encoding="utf-8")
            pp.write_text(json.dumps(prompts, ensure_ascii=False), encoding="utf-8")
            proc = subprocess.Popen(
                [sys.executable, str(wp), str(merged_dir), str(pp), str(op_tmp)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            for ln in proc.stdout:
                print(ln, end="", flush=True)
            if proc.wait() == 0 and op_tmp.exists():
                res = json.loads(op_tmp.read_text("utf-8"))
                texts, lens, reasons = res["texts"], res["lens"], res["reasons"]
        except Exception as exc:
            print(f"vLLM eval failed ({exc}); falling back to HF BF16...", flush=True)

    if texts is None:
        model = AutoModelForCausalLM.from_pretrained(str(merged_dir), dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa").eval()
        tokenizer.padding_side = "left"
        indexed = sorted(enumerate(prompts), key=lambda x: len(x[1]))
        texts, lens, reasons = [""] * len(prompts), [0] * len(prompts), ["stop"] * len(prompts)
        bs = 12
        for st in range(0, len(indexed), bs):
            batch = indexed[st : st + bs]
            enc = tokenizer([p for _, p in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            plen = enc["input_ids"].shape[1]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.generate(**enc, max_new_tokens=2048, do_sample=False, temperature=None, top_p=None, top_k=None, use_cache=True, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            for j, (oi, _) in enumerate(batch):
                gen = out[j, plen:]
                eos = (gen == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                if len(eos) > 0:
                    gen = gen[: int(eos[0])]
                    reasons[oi] = "stop"
                else:
                    reasons[oi] = "length" if len(gen) >= 2048 else "stop"
                texts[oi] = tokenizer.decode(gen, skip_special_tokens=False).strip()
                lens[oi] = int(len(gen))
            del enc, out
            torch.cuda.empty_cache()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    shutil.rmtree(merged_dir, ignore_errors=True)

    preds = []
    group_gap = Counter()
    group_tot = Counter()
    for r, raw, ntok, fin in zip(val_rows, texts, lens, reasons):
        sg = r.get("sample_group", "unknown")
        group_tot[sg] += 1
        think, sep, ans = raw.partition("</think>")
        ans_clean = ans.strip() if sep else ""
        if ans_clean.startswith("Trả lời câu hỏi:"):
            ans_clean = ans_clean[len("Trả lời câu hỏi:"):].lstrip()
        user_txt = r["messages"][1]["content"]
        valid_ids = set(SRC_HDR.findall(user_txt))
        used_ids = sorted({t.strip() for m in CITE_RE.finditer(ans_clean) for t in m.group(1).split(",")})
        bad_cites = sorted(set(used_ids) - valid_ids)
        has_gap = any(c in ans_clean.lower() for c in GAP_CUES)
        if has_gap:
            group_gap[sg] += 1
        preds.append({
            "sample_id": r["sample_id"],
            "sample_group": sg,
            "answer": ans_clean,
            "thinking": think.replace("<think>", "", 1).strip() if sep else "",
            "raw": raw,
            "output_tokens": ntok,
            "missing_think_boundary": not bool(sep),
            "truncated": fin == "length" or ntok >= 2048,
            "bad_cites": bad_cites,
            "uncited_positive": bool(sep) and not used_ids and not has_gap,
            "p_leak": bool(re.search(r"\[P\d+", raw)),
            "foreign_script": bool(FOREIGN_RE.search(raw)),
            "has_gap_cue": has_gap,
        })

    summ = {
        "checkpoint": label,
        "total": len(preds),
        "truncated": sum(p["truncated"] for p in preds),
        "missing_think": sum(p["missing_think_boundary"] for p in preds),
        "bad_cites": sum(bool(p["bad_cites"]) for p in preds),
        "uncited_positive": sum(p["uncited_positive"] for p in preds),
        "p_leaks": sum(p["p_leak"] for p in preds),
        "foreign_scripts": sum(p["foreign_script"] for p in preds),
        "gap_cue_by_group": {g: f"{group_gap[g]}/{group_tot[g]}" for g in sorted(group_tot)},
    }
    out_path.write_text(json.dumps({"summary": summ, "predictions": preds}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [VAL120 {label}] {json.dumps(summ, ensure_ascii=False)}", flush=True)
    return summ


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-jsonl", type=Path, default=Path("/content/train_a2_v4_thinking.jsonl"))
    parser.add_argument("--val-jsonl", type=Path, default=Path("/content/val_a2_v4_120.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/a2_v4_run"))
    parser.add_argument("--no-pack", action="store_true")
    args = parser.parse_args()

    started = time.perf_counter()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"], capture_output=True)

    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Try enabling Liger fused chunked cross-entropy + RMSNorm/SwiGLU/RoPE kernels for huge VRAM & speed gains
    liger_applied = False
    try:
        from liger_kernel.transformers import apply_liger_kernel_to_qwen3
        apply_liger_kernel_to_qwen3()
        liger_applied = True
        print("Liger-Kernel applied cleanly to Qwen3!", flush=True)
    except Exception as exc:
        print(f"Liger-Kernel not applied ({exc}); using PyTorch SDPA BF16.", flush=True)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    # Maximize Tensor Core saturation while keeping effective batch = 8 at MAX_SEQ_LENGTH = 6144
    if liger_applied and vram_gib >= 65.0:
        pdb, ga, use_grad_ckpt = 8, 1, True
    elif liger_applied and vram_gib >= 35.0:
        pdb, ga, use_grad_ckpt = 4, 2, True
    elif vram_gib >= 65.0:
        pdb, ga, use_grad_ckpt = 4, 2, True
    elif vram_gib >= 35.0:
        pdb, ga, use_grad_ckpt = 2, 4, True
    else:
        pdb, ga, use_grad_ckpt = 1, 8, True

    print(
        f"GPU: {gpu_name} ({vram_gib:.1f} GiB) | liger={liger_applied} | grad_ckpt={use_grad_ckpt} | "
        f"bs={pdb}x{ga}={pdb*ga} | tf32=True | sdpa=True | torch={torch.__version__}",
        flush=True,
    )

    train_rows = load_jsonl_maybe_gz(args.train_jsonl)
    val_rows = load_jsonl_maybe_gz(args.val_jsonl)
    print(f"Loaded datasets: train={len(train_rows)}, val={len(val_rows)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    examples = [encode_thinking_row(tokenizer, r, limit=MAX_SEQ_LENGTH) for r in train_rows]
    ex_lengths = [len(ex["input_ids"]) for ex in examples]
    total_train_tokens = sum(ex_lengths) * RECIPE["epochs"]
    pad_id = tokenizer.pad_token_id
    print(f"Encoded train seq lengths: min={min(ex_lengths)}, med={sorted(ex_lengths)[len(ex_lengths)//2]}, max={max(ex_lengths)}", flush=True)

    def collate(batch):
        seqs = [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in batch]
        tgts = [torch.tensor(ex["labels"], dtype=torch.long) for ex in batch]
        return {
            "input_ids": pad_sequence(seqs, batch_first=True, padding_value=pad_id),
            "attention_mask": pad_sequence([torch.ones_like(s) for s in seqs], batch_first=True, padding_value=0),
            "labels": pad_sequence(tgts, batch_first=True, padding_value=-100),
        }

    set_seed(SEED)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_REVISION, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    if use_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=RECIPE["lora_rank"], lora_alpha=RECIPE["lora_alpha"],
            target_modules=RECIPE["lora_targets"], lora_dropout=0, bias="none",
        ),
    )
    model.peft_config["default"].base_model_name_or_path = BASE_MODEL
    model.peft_config["default"].revision = BASE_REVISION
    model.config.use_cache = False

    train_start = time.perf_counter()

    class LogAndSaveCB(TrainerCallback):
        def on_log(self, args_t, state, control, logs=None, **kwargs):
            if not logs:
                return
            el = (time.perf_counter() - train_start) / 60.0
            eta = (el / max(state.global_step, 1)) * max(state.max_steps - state.global_step, 0)
            vram = torch.cuda.max_memory_allocated() / (1024**3)
            print(f"[step {state.global_step}/{state.max_steps} | ep {state.epoch:.2f}] loss={logs.get('loss')} | elapsed={el:.2f}m | eta={eta:.2f}m | vram={vram:.2f}GiB", flush=True)

        def on_epoch_end(self, args_t, state, control, model=None, **kwargs):
            ep = int(round(state.epoch))
            ep_dir = out_dir / f"adapter_epoch_{ep}"
            model.save_pretrained(str(ep_dir))
            print(f"[epoch_end] Saved {ep_dir.name} at step={state.global_step}", flush=True)

    total_steps = (len(examples) // (pdb * ga)) * RECIPE["epochs"]
    warmup_steps = max(20, int(total_steps * RECIPE["warmup_ratio"]))

    class LengthBucketBatchSampler:
        def __init__(self, lengths: list[int], batch_size: int, seed: int):
            self.lengths = lengths
            self.batch_size = batch_size
            self.seed = seed
            self.epoch = 0

        def __iter__(self):
            import random
            rng = random.Random(self.seed + self.epoch)
            self.epoch += 1
            order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.uniform(-96, 96))
            batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
            rng.shuffle(batches)
            return iter(batches)

        def __len__(self):
            return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    class FastBucketTrainer(Trainer):
        def get_train_dataloader(self):
            sampler = LengthBucketBatchSampler(ex_lengths, pdb, SEED)
            return DataLoader(
                self.train_dataset,
                batch_sampler=sampler,
                collate_fn=self.data_collator,
                num_workers=4,
                pin_memory=True,
                persistent_workers=True,
            )

    trainer = FastBucketTrainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(out_dir / "checkpoints"),
            num_train_epochs=RECIPE["epochs"],
            per_device_train_batch_size=pdb,
            gradient_accumulation_steps=ga,
            learning_rate=RECIPE["lr"],
            warmup_steps=warmup_steps,
            weight_decay=RECIPE["weight_decay"],
            max_grad_norm=RECIPE["max_grad_norm"],
            lr_scheduler_type="cosine",
            optim="adamw_torch_fused",
            bf16=True,
            logging_steps=15,
            save_strategy="no",
            report_to=[],
            seed=SEED,
            remove_unused_columns=False,
        ),
        train_dataset=examples,
        data_collator=collate,
        callbacks=[LogAndSaveCB()],
    )
    trainer.train()
    train_secs = round(time.perf_counter() - train_start, 2)
    peak_vram = round(torch.cuda.max_memory_allocated() / (1024**3), 2)
    print(f"TRAINING COMPLETE in {train_secs}s (~{total_train_tokens/max(train_secs,1):.0f} tok/s), peak_vram={peak_vram} GiB!", flush=True)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    eval_summaries = {}
    for ep in (2, 3):
        ad = out_dir / f"adapter_epoch_{ep}"
        if ad.is_dir():
            eval_summaries[f"epoch_{ep}"] = eval_val120_fast(
                ad, tokenizer, val_rows, out_dir / f"val120_a2_v4_epoch{ep}_predictions.json", out_dir, f"epoch{ep}"
            )

    packs = {}
    if not args.no_pack:
        for ep in ("adapter_epoch_3", "adapter_epoch_2"):
            d = out_dir / ep
            if d.is_dir():
                packs[ep] = pack_and_chunk(d, out_dir, ep)

    result = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "gpu": gpu_name,
        "vram_gib": round(vram_gib, 1),
        "peak_vram_gib": peak_vram,
        "liger_applied": liger_applied,
        "batch_config": f"{pdb}x{ga}",
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_seconds": train_secs,
        "total_seconds": round(time.perf_counter() - started, 2),
        "recipe": RECIPE,
        "eval_summaries": eval_summaries,
        "packs": packs,
    }
    (out_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ALL DONE!", json.dumps({"train_seconds": train_secs, "eval_summaries": eval_summaries}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
