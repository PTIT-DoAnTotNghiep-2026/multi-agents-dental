"""Train A3 v5 (100% Vietnamese, 2,500 audited rows) on Colab A100/L4 BF16 LoRA r=32 and evaluate Val(236) + Test(239)."""
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import gzip
import hashlib
import json
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path

EXPECTED_SHA256 = "6dd3023a05416ff84d115fb6f4ead9175c245fbd740edf6af5b4b837a4962a77"
EXPECTED_ROWS = 2500
BASE_MODEL = "Qwen/Qwen3-4B"
BASE_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
MAX_SEQ_LENGTH = 4096
SEED = 20261123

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

RECIPE = {
    "epochs": 3,
    "per_device_batch": 1,
    "gradient_accumulation": 8,
    "learning_rate": 1.5e-4,
    "lora_rank": 32,
    "lora_alpha": 64,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "lr_scheduler_type": "cosine",
    "warmup_steps": 47,
}

STATUS_FILE = Path("/content/train_status.json")
OUT_DIR = Path("/content/a3_v5_run")


def write_status(payload: dict):
    payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    STATUS_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_env():
    write_status({"state": "preparing_env"})
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], check=False)
    try:
        import peft, transformers, accelerate
        print(f"Env OK: transformers={transformers.__version__}, peft={peft.__version__}, accelerate={accelerate.__version__}", flush=True)
    except Exception as e:
        print(f"Installing/repairing peft/transformers due to: {e}", flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.6", "peft==0.18.1", "accelerate==1.12.0"], check=True)


def encode_thinking_row(tokenizer, row, limit=MAX_SEQ_LENGTH):
    messages = row["messages"]
    prefix = tokenizer.apply_chat_template(
        messages[:2], tokenize=True, add_generation_prompt=True, enable_thinking=True, return_dict=False
    )
    full = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=True, return_dict=False
    )
    if full[:len(prefix)] != prefix or tokenizer.eos_token_id is None:
        raise ValueError("Qwen3 chat template does not preserve the inference prefix")
    target = full[len(prefix):]
    if target.count(tokenizer.eos_token_id) != 1:
        raise ValueError("Expected one assistant EOS token")
    target = target[:target.index(tokenizer.eos_token_id) + 1]
    start_think = tokenizer.convert_tokens_to_ids("<think>")
    end_think = tokenizer.convert_tokens_to_ids("</think>")
    if not target or target[0] != start_think or target.count(start_think) != 1 or target.count(end_think) != 1:
        raise ValueError("Assistant target must include exactly one Qwen3 thinking block")
    if len(prefix) + len(target) > limit:
        raise ValueError(f"Rendered sample has {len(prefix) + len(target)} tokens > {limit}")
    return {"input_ids": prefix + target, "labels": [-100] * len(prefix) + target}


def selective_loss(model, inputs, count=None):
    import torch.nn.functional as F
    base = model.get_base_model()
    labels = inputs["labels"][:, 1:]
    valid = labels.ne(-100)
    hidden = base.model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        use_cache=False,
    ).last_hidden_state
    logits = base.get_output_embeddings()(hidden[:, :-1][valid])
    loss = F.cross_entropy(logits.float(), labels[valid], reduction="sum")
    return loss / (valid.sum() if count is None else count)


def pack_chunked(src_dir: Path, out_prefix: Path, chunk_bytes: int = 20 * 1024 * 1024) -> dict:
    tar_path = out_prefix.with_suffix(".tar.gz")
    with tarfile.open(tar_path, "w:gz", compresslevel=5) as tf:
        for f in sorted(src_dir.iterdir()):
            if f.is_file():
                tf.add(f, arcname=f.name)
    full_sha = sha256_file(tar_path)
    parts = []
    with tar_path.open("rb") as f:
        idx = 0
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            part_path = Path(f"{tar_path}.part{idx:02d}")
            part_path.write_bytes(buf)
            parts.append({"name": part_path.name, "bytes": len(buf), "sha256": hashlib.sha256(buf).hexdigest()})
            idx += 1
    return {"tar_name": tar_path.name, "tar_bytes": tar_path.stat().st_size, "tar_sha256": full_sha, "parts": parts}


def eval_suite(model, tokenizer, suite_path: Path, out_path: Path, batch_size: int = 40):
    import torch
    rows = json.loads(suite_path.read_text(encoding="utf-8"))
    P_CITE_RE = re.compile(r"\[(P\d+(?:\s*,\s*P\d+)*)\]")
    I_CITE_RE = re.compile(r"\[I\d+(?:\s*,\s*I\d+)*\]")
    REFUSAL = ("không đề cập", "chưa đề cập", "không có thông tin", "chưa có thông tin", "không chứa thông tin", "không cung cấp thông tin", "không nêu", "chưa đủ thông tin", "không đủ thông tin")

    tokenizer.padding_side = "left"
    indexed = sorted(enumerate(rows), key=lambda x: len(x[1]["user"]))
    preds_by_idx = {}
    t0 = time.perf_counter()
    for start in range(0, len(indexed), batch_size):
        batch = indexed[start : start + batch_size]
        texts = [
            tokenizer.apply_chat_template(
                [{"role": "system", "content": A3_V5_SYSTEM_PROMPT}, {"role": "user", "content": r["user"]}],
                tokenize=False, add_generation_prompt=True, enable_thinking=True,
            )
            for _, r in batch
        ]
        enc = tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        prompt_len = enc["input_ids"].shape[1]
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.generate(
                **enc, max_new_tokens=2048, do_sample=False, temperature=None, top_p=None, top_k=None,
                use_cache=True, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
            )
        for j, (orig_i, r) in enumerate(batch):
            gen_ids = out[j, prompt_len:]
            eos_pos = (gen_ids == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
            truncated = len(eos_pos) == 0 and len(gen_ids) >= 2048
            if len(eos_pos) > 0:
                gen_ids = gen_ids[: int(eos_pos[0])]
            raw = tokenizer.decode(gen_ids, skip_special_tokens=False).strip()
            think, sep, ans = raw.partition("</think>")
            ans_clean = ans.strip() if sep else raw
            used_p = sorted({k.strip() for m in P_CITE_RE.finditer(ans_clean) for k in m.group(1).split(",")})
            preds_by_idx[orig_i] = {
                "id": r["id"], "split": r["split"], "expected_bucket": r["expected_bucket"],
                "source_languages": r["source_languages"], "output_tokens": int(len(gen_ids)),
                "truncated": truncated, "missing_think": not (raw.startswith("<think>") and bool(sep)),
                "has_ix_leak": bool(I_CITE_RE.search(raw)), "used_p": used_p,
                "bad_p": sorted(set(used_p) - set(r["p_ids"])),
                "has_refusal_phrase": any(p in ans_clean.lower() for p in REFUSAL),
                "thinking": think.replace("<think>", "", 1).strip() if sep else "",
                "answer": ans_clean, "raw": raw,
            }
        print(f"  [eval {suite_path.name}] {min(start+batch_size, len(indexed))}/{len(indexed)} ({time.perf_counter()-t0:.1f}s)", flush=True)
        del enc, out
        torch.cuda.empty_cache()

    ordered = [preds_by_idx[i] for i in range(len(rows))]
    summary = {
        "suite": suite_path.name, "total": len(ordered), "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "truncated": sum(p["truncated"] for p in ordered), "missing_think": sum(p["missing_think"] for p in ordered),
        "has_ix_leak": sum(p["has_ix_leak"] for p in ordered), "bad_p_cites": sum(bool(p["bad_p"]) for p in ordered),
    }
    out_path.write_text(json.dumps({"summary": summary, "predictions": ordered}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  [eval DONE] {suite_path.name}: {json.dumps(summary)}", flush=True)
    return summary


def main():
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_env()

    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from torch.nn.utils.rnn import pad_sequence
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    use_grad_ckpt = vram_gib < 32.0
    print(f"GPU: {gpu_name} ({vram_gib:.1f} GiB) | grad_ckpt={use_grad_ckpt} | torch={torch.__version__}", flush=True)

    gz_path = Path("/content/train_a3_v5_thinking.jsonl.gz")
    raw_path = Path("/content/train_a3_v5_thinking.jsonl")
    if gz_path.exists():
        raw_path.write_bytes(gzip.decompress(gz_path.read_bytes()))
    actual_sha = sha256_file(raw_path)
    if EXPECTED_SHA256 != "REPLACE_SHA256" and actual_sha != EXPECTED_SHA256:
        raise ValueError(f"Dataset SHA-256 mismatch: {actual_sha} != {EXPECTED_SHA256}")
    rows = [json.loads(l) for l in raw_path.open(encoding="utf-8") if l.strip()]
    if len(rows) != EXPECTED_ROWS:
        raise ValueError(f"Expected {EXPECTED_ROWS} rows, got {len(rows)}")
    print(f"Dataset verified OK: {len(rows)} rows, sha256={actual_sha[:16]}...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    examples = [encode_thinking_row(tokenizer, row, limit=MAX_SEQ_LENGTH) for row in rows]
    pad_id = tokenizer.pad_token_id

    def collate(batch):
        sequences = [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in batch]
        targets = [torch.tensor(ex["labels"], dtype=torch.long) for ex in batch]
        return {
            "input_ids": pad_sequence(sequences, batch_first=True, padding_value=pad_id),
            "attention_mask": pad_sequence([torch.ones_like(ids) for ids in sequences], batch_first=True, padding_value=0),
            "labels": pad_sequence(targets, batch_first=True, padding_value=-100),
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
    saved_adapters = {}

    class StatusAndSaveCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            elapsed = time.perf_counter() - train_start
            step, total = state.global_step, state.max_steps
            eta = (elapsed / step * (total - step)) if step > 0 else None
            payload = {
                "state": "training", "gpu": gpu_name, "step": step, "max_steps": total,
                "epoch": round(state.epoch or 0.0, 3), "loss": logs.get("loss"), "lr": logs.get("learning_rate"),
                "elapsed_min": round(elapsed / 60, 2), "eta_min": round(eta / 60, 2) if eta is not None else None,
                "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            write_status(payload)
            print(f"[step {step}/{total} | ep {payload['epoch']:.2f}] loss={payload['loss']} | elapsed={payload['elapsed_min']}m | eta={payload['eta_min']}m | vram={payload['peak_alloc_gib']}GiB", flush=True)

        def on_epoch_end(self, args, state, control, **kwargs):
            ep = int(round(state.epoch or 0))
            ad_dir = OUT_DIR / f"adapter_epoch_{ep}"
            model.save_pretrained(str(ad_dir))
            if ep >= 2:
                saved_adapters[f"adapter_epoch_{ep}"] = pack_chunked(ad_dir, OUT_DIR / f"adapter_epoch_{ep}")
            print(f"[epoch_end] Saved adapter_epoch_{ep} at step={state.global_step}", flush=True)

    class SelectiveTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if return_outputs:
                return super().compute_loss(model, inputs, return_outputs, num_items_in_batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return selective_loss(model, inputs, num_items_in_batch)

    args = TrainingArguments(
        output_dir=str(OUT_DIR / "hf_checkpoints"), num_train_epochs=RECIPE["epochs"],
        per_device_train_batch_size=RECIPE["per_device_batch"], gradient_accumulation_steps=RECIPE["gradient_accumulation"],
        learning_rate=RECIPE["learning_rate"], lr_scheduler_type=RECIPE["lr_scheduler_type"],
        warmup_steps=RECIPE["warmup_steps"], optim="adamw_torch_fused", max_grad_norm=1.0,
        bf16=True, gradient_checkpointing=use_grad_ckpt, seed=SEED, data_seed=SEED,
        logging_steps=10, save_strategy="no", remove_unused_columns=False, report_to=[],
    )
    trainer = SelectiveTrainer(model=model, args=args, train_dataset=examples, data_collator=collate, processing_class=tokenizer, callbacks=[StatusAndSaveCallback()])
    torch.cuda.reset_peak_memory_stats()
    outcome = trainer.train()

    final_dir = OUT_DIR / "adapter_epoch_3"
    if not final_dir.exists():
        model.save_pretrained(str(final_dir))
    if "adapter_epoch_3" not in saved_adapters:
        saved_adapters["adapter_epoch_3"] = pack_chunked(final_dir, OUT_DIR / "adapter_epoch_3")

    train_secs = round(time.perf_counter() - train_start, 2)
    peak_alloc = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    print(f"TRAINING COMPLETE in {train_secs}s! Merging epoch_3 for immediate holdout evaluation...", flush=True)

    # Free optimizer memory and merge for fast evaluation
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    if use_grad_ckpt:
        model.gradient_checkpointing_disable()
    merged = model.merge_and_unload()
    merged.eval()
    merged.config.use_cache = True

    eval_bs = 40 if vram_gib > 32 else 20
    eval_summaries = {}
    for s_name, out_name in (
        ("test_inputs_v5_vi.json", "test239_v5_epoch3_predictions.json"),
        ("validation_inputs_v5_vi.json", "val236_v5_epoch3_predictions.json"),
    ):
        sp = Path("/content") / s_name
        if sp.is_file():
            eval_summaries[s_name] = eval_suite(merged, tokenizer, sp, OUT_DIR / out_name, batch_size=eval_bs)

    result = {
        "version": "a3_thinking_v5_vi", "base_model": BASE_MODEL, "base_revision": BASE_REVISION,
        "gpu": gpu_name, "vram_gib": round(vram_gib, 1), "recipe": RECIPE, "seed": SEED,
        "input_sha256": actual_sha, "rows": len(rows), "global_step": outcome.global_step,
        "metrics": outcome.metrics, "train_seconds": train_secs, "elapsed_seconds": round(time.perf_counter() - started, 2),
        "peak_alloc_gib": peak_alloc, "packs": saved_adapters, "eval_summaries": eval_summaries,
    }
    (OUT_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_status({"state": "DONE", "result": result})
    print("ALL DONE!", json.dumps({"train_seconds": train_secs, "eval_summaries": eval_summaries}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
