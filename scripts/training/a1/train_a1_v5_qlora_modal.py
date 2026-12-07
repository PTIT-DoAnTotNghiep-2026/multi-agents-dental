"""Train A1 v5 (Qwen/Qwen3-1.7B 4-bit NF4 QLoRA r=16, 3 epochs, exact production NF4)
on Modal A100-40GB, evaluate A1 v4 vs A1 v5 QLoRA (ep2 & ep3) in exact 4-bit NF4 FP16
(identical to scripts/qwen_worker.py on RTX 3050 4 GB), pull & SHA-256 verify locally.
"""
from __future__ import annotations

import gc
import hashlib
import json
import os
import random
import tarfile
import time
from collections import Counter
from pathlib import Path

import modal

BASE_DIR = Path(os.environ.get("DATN_OUTPUTS_DIR", Path(__file__).resolve().parents[3] / "outputs")) / "a1_dataset_v5"
TR = BASE_DIR / "train_ready"
V4_ADAPTER = (
    Path(__file__).resolve().parents[3]
    / "outputs/a1_training/qwen3_17b_v4_20261106_213145_386069/epoch_02/adapter"
)
LOCAL_OUT = BASE_DIR / "runs/modal_a1_v5_qlora"

BASE_MODEL = "Qwen/Qwen3-1.7B"
BASE_REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
SEED = 20261123
MAX_SEQ_LENGTH = 2048

RECIPE = {
    "quantization": "4bit_nf4_double_quant_qlora",
    "lora_rank": 16,
    "lora_alpha": 32,
    "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "epochs": 3,
    "lr": 1.5e-4,
    "warmup_ratio": 0.05,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "max_length": MAX_SEQ_LENGTH,
    "enable_thinking": False,
}

TARGET_ORDER = ["A5", "A2", "lookup_clinic_service"]
SERVICE_TOPICS = {
    "opening_hours", "address", "contact", "pricing", "availability",
    "appointment_info", "payment", "insurance", "visit_preparation",
}
DECISIONS = ("route", "clarify", "handoff", "out_of_scope", "respond")

app = modal.App("dental-a1-v5-qlora-train")
hf_vol = modal.Volume.from_name("dental-a2-training", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.9.1",
        "transformers==4.57.6",
        "peft==0.18.1",
        "accelerate==1.12.0",
        "bitsandbytes==0.49.2",
        "numpy==2.2.6",
        "huggingface-hub==0.36.2",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
    .add_local_file(str(TR / "train.metadata.jsonl"), "/opt/a1_v5/train.metadata.jsonl")
    .add_local_file(str(TR / "validation.metadata.jsonl"), "/opt/a1_v5/val59_v4.metadata.jsonl")
    .add_local_file(str(TR / "test_v4.metadata.jsonl"), "/opt/a1_v5/test59_v4.metadata.jsonl")
    .add_local_file(str(TR / "test_multiturn_v5.metadata.jsonl"), "/opt/a1_v5/test_multiturn_v5.metadata.jsonl")
    .add_local_dir(str(V4_ADAPTER), "/opt/a1_v5/a1_v4_adapter")
)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def strict_eval_one(inp: dict, expected: dict, raw_output: str) -> dict:
    raw_valid = False
    schema_valid = False
    context_valid = False
    pred = None
    try:
        obj = json.loads(raw_output)
        if isinstance(obj, dict):
            raw_valid = True
            req_keys = {"decision", "targets", "service_topics", "image_ids", "resolved_request", "message"}
            if set(obj.keys()) == req_keys:
                dec = obj["decision"]
                targs = obj["targets"]
                st = obj["service_topics"]
                imgs = obj["image_ids"]
                rr = obj["resolved_request"]
                msg = obj["message"]
                if (
                    dec in DECISIONS
                    and isinstance(targs, list) and isinstance(st, list) and isinstance(imgs, list)
                    and len(targs) == len(set(targs)) and len(st) == len(set(st)) and len(imgs) == len(set(imgs))
                    and targs == [x for x in TARGET_ORDER if x in targs]
                    and all(x in SERVICE_TOPICS for x in st)
                ):
                    if dec == "route":
                        schema_valid = (
                            bool(targs) and isinstance(rr, str) and bool(rr.strip()) and msg is None
                            and (bool(st) == ("lookup_clinic_service" in targs))
                            and (bool(imgs) == ("A5" in targs))
                        )
                    else:
                        schema_valid = (
                            not targs and not st and not imgs and rr is None
                            and isinstance(msg, str) and bool(msg.strip())
                        )
                if schema_valid:
                    pred = obj
                    if dec == "route":
                        caps = inp.get("capabilities") or {}
                        att_map = {a["id"]: a for a in (inp.get("attachments") or [])}
                        caps_ok = all(bool(caps.get(t)) for t in targs)
                        imgs_ok = all(i in att_map and bool(att_map[i].get("readable")) for i in imgs)
                        context_valid = caps_ok and imgs_ok
                    else:
                        context_valid = True
    except Exception:
        pass

    dec_ok = bool(pred and pred["decision"] == expected["decision"])
    targs_ok = bool(pred and pred["targets"] == expected["targets"])
    st_ok = bool(pred and set(pred["service_topics"]) == set(expected["service_topics"]))
    imgs_ok = bool(pred and set(pred["image_ids"]) == set(expected["image_ids"]))
    ctrl_ok = bool(raw_valid and schema_valid and context_valid and dec_ok and targs_ok and st_ok and imgs_ok)
    return {
        "raw_json_valid": raw_valid,
        "schema_valid": schema_valid,
        "context_valid": context_valid,
        "decision_correct": dec_ok,
        "control_exact": ctrl_ok,
        "predicted": pred,
    }


def compute_suite_metrics(rows: list[dict], raw_outputs: list[str]) -> tuple[dict, list[dict]]:
    preds_out = []
    tp, fp, fn = Counter(), Counter(), Counter()
    c_raw = c_sch = c_ctx = c_dec = c_ctrl = 0
    for r, raw in zip(rows, raw_outputs, strict=True):
        ev = strict_eval_one(r["input"], r["target"], raw)
        c_raw += int(ev["raw_json_valid"])
        c_sch += int(ev["schema_valid"])
        c_ctx += int(ev["context_valid"])
        c_dec += int(ev["decision_correct"])
        c_ctrl += int(ev["control_exact"])
        exp_d = r["target"]["decision"]
        pred_d = ev["predicted"]["decision"] if ev["predicted"] else "__invalid__"
        if pred_d == exp_d:
            tp[exp_d] += 1
        else:
            fn[exp_d] += 1
            if pred_d in DECISIONS:
                fp[pred_d] += 1
        preds_out.append({
            "id": r["id"],
            "category": r.get("category"),
            "input": r["input"],
            "expected": r["target"],
            "raw_output": raw,
            **ev,
        })

    present_decs = [d for d in DECISIONS if (tp[d] + fn[d]) > 0]
    f1s = []
    per_dec = {}
    for d in present_decs:
        p = tp[d] / (tp[d] + fp[d]) if (tp[d] + fp[d]) else 0.0
        rec = tp[d] / (tp[d] + fn[d]) if (tp[d] + fn[d]) else 0.0
        f1 = 2 * p * rec / (p + rec) if (p + rec) else 0.0
        f1s.append(f1)
        per_dec[d] = {"support": tp[d] + fn[d], "precision": round(p, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    n = len(rows)
    metrics = {
        "count": n,
        "raw_json_valid": f"{c_raw}/{n}",
        "schema_valid": f"{c_sch}/{n}",
        "context_valid": f"{c_ctx}/{n}",
        "decision_correct": f"{c_dec}/{n} ({100*c_dec/n:.2f}%)",
        "control_exact": f"{c_ctrl}/{n} ({100*c_ctrl/n:.2f}%)",
        "control_exact_rate": round(c_ctrl / n, 4),
        "decision_macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
        "per_decision": per_dec,
    }
    return metrics, preds_out


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=4,
    memory=16384,
    timeout=3600,
    volumes={"/vol": hf_vol},
    retries=0,
)
def train_and_eval_a1_v5_qlora(expected_sha: str, expected_rows: int) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model, prepare_model_for_kbit_training
    from torch.nn.utils.rnn import pad_sequence
    from torch.utils.data import DataLoader
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    started = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    out_dir = Path("/tmp/a1_v5_qlora_run")
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_out = Path("/vol/a1_v5_qlora_run")
    vol_out.mkdir(parents=True, exist_ok=True)

    gpu_name = torch.cuda.get_device_name(0)
    vram_gib = torch.cuda.get_device_properties(0).total_memory / 2**30
    pdb = 4
    ga = 2
    print(f"GPU: {gpu_name} ({vram_gib:.1f} GiB) | 4-bit NF4 QLoRA BF16 | bs={pdb}x{ga}=8 | grad_ckpt=False | torch={torch.__version__}", flush=True)

    raw_p = Path("/opt/a1_v5/train.metadata.jsonl")
    actual_sha = sha256_file(raw_p)
    if actual_sha != expected_sha:
        raise ValueError(f"SHA mismatch: {actual_sha} != {expected_sha}")
    train_rows = [json.loads(l) for l in raw_p.read_text("utf-8").splitlines() if l.strip()]
    if len(train_rows) != expected_rows:
        raise ValueError(f"Row mismatch: {len(train_rows)} != {expected_rows}")
    print(f"Verified {len(train_rows)} train rows, sha256={actual_sha[:16]}...", flush=True)

    def load_suite(path: Path) -> list[dict]:
        return [json.loads(l) for l in path.read_text("utf-8").splitlines() if l.strip()]

    suites = {
        "val59": load_suite(Path("/opt/a1_v5/val59_v4.metadata.jsonl")),
        "test59_v4": load_suite(Path("/opt/a1_v5/test59_v4.metadata.jsonl")),
        "test_mt_v5": load_suite(Path("/opt/a1_v5/test_multiturn_v5.metadata.jsonl")),
    }

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id

    examples = []
    for r in train_rows:
        msgs = r["messages"]
        prompt_text = tokenizer.apply_chat_template(msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        f_ids = tokenizer.encode(full_text, add_special_tokens=False)
        if len(f_ids) > MAX_SEQ_LENGTH:
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        examples.append({"input_ids": f_ids, "labels": labels})
    print(f"Encoded {len(examples)} examples (max_tok={max(len(e['input_ids']) for e in examples)})", flush=True)

    def collate(batch):
        seqs = [torch.tensor(ex["input_ids"], dtype=torch.long) for ex in batch]
        tgts = [torch.tensor(ex["labels"], dtype=torch.long) for ex in batch]
        return {
            "input_ids": pad_sequence(seqs, batch_first=True, padding_value=pad_id),
            "attention_mask": pad_sequence([torch.ones_like(s) for s in seqs], batch_first=True, padding_value=0),
            "labels": pad_sequence(tgts, batch_first=True, padding_value=-100),
        }

    ex_lengths = [len(e["input_ids"]) for e in examples]

    class BucketSampler:
        def __init__(self, lengths, batch_size, seed):
            self.lengths, self.batch_size, self.seed, self.ep = lengths, batch_size, seed, 0

        def __iter__(self):
            rng = random.Random(self.seed + self.ep)
            self.ep += 1
            order = sorted(range(len(self.lengths)), key=lambda i: self.lengths[i] + rng.uniform(-64, 64))
            batches = [order[i : i + self.batch_size] for i in range(0, len(order), self.batch_size)]
            rng.shuffle(batches)
            return iter(batches)

        def __len__(self):
            return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    class FastTrainer(Trainer):
        def get_train_dataloader(self):
            return DataLoader(self.train_dataset, batch_sampler=BucketSampler(ex_lengths, pdb, SEED), collate_fn=self.data_collator, num_workers=0, pin_memory=True)

    set_seed(SEED)
    # EXACT same 4-bit NF4 double-quant config as src/training/a1_runtime.py!
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        quantization_config=qcfg,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    model.get_input_embeddings().to(dtype=torch.bfloat16)
    model.get_output_embeddings().to(dtype=torch.bfloat16)
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=RECIPE["lora_rank"],
            lora_alpha=RECIPE["lora_alpha"],
            target_modules=RECIPE["lora_targets"],
            lora_dropout=0.0,
            bias="none",
        ),
    )
    model.peft_config["default"].base_model_name_or_path = BASE_MODEL
    model.peft_config["default"].revision = BASE_REVISION

    train_start = time.perf_counter()

    class CB(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                el = (time.perf_counter() - train_start) / 60.0
                print(f"[step {state.global_step}/{state.max_steps} | ep {state.epoch:.2f}] loss={logs['loss']:.4f} | elapsed={el:.2f}m", flush=True)

        def on_epoch_end(self, args, state, control, model=None, **kwargs):
            ep = int(round(state.epoch))
            ep_dir = out_dir / f"adapter_epoch_{ep}"
            model.save_pretrained(str(ep_dir))
            print(f"[epoch_end] Saved {ep_dir.name}", flush=True)

    total_steps = (len(examples) // 8) * RECIPE["epochs"]
    warmup_steps = max(15, int(total_steps * RECIPE["warmup_ratio"]))

    trainer = FastTrainer(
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
            optim="paged_adamw_8bit",
            bf16=True,
            logging_steps=20,
            save_strategy="no",
            report_to=[],
            seed=SEED,
            remove_unused_columns=False,
        ),
        train_dataset=examples,
        data_collator=collate,
        callbacks=[CB()],
    )
    trainer.train()
    train_secs = round(time.perf_counter() - train_start, 2)
    print(f"QLORA 4-BIT NF4 TRAINING COMPLETE in {train_secs}s!", flush=True)

    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()

    # Exact scripts/qwen_worker.py production inference evaluation: 4-bit NF4 + float16 + PeftModel!
    eval_dtype = torch.float16
    tokenizer.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        revision=BASE_REVISION,
        device_map={"": 0},
        dtype=eval_dtype,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=eval_dtype,
        ),
    )
    base.requires_grad_(False)
    base.gradient_checkpointing_disable()

    adapters = {
        "a1_v4": Path("/opt/a1_v5/a1_v4_adapter"),
        "a1_v5_qlora_ep2": out_dir / "adapter_epoch_2",
        "a1_v5_qlora_ep3": out_dir / "adapter_epoch_3",
    }
    items = list(adapters.items())
    eval_model = PeftModel.from_pretrained(base, str(items[0][1]), adapter_name=items[0][0], is_trainable=False)
    for name, ad_dir in items[1:]:
        eval_model.load_adapter(str(ad_dir), adapter_name=name, is_trainable=False)
    eval_model.eval()
    eval_model.config.use_cache = True

    eval_results = {}
    pred_files: dict[str, str] = {}
    for label, _ in items:
        eval_model.set_adapter(label)
        eval_results[label] = {}
        for sname, rows in suites.items():
            prompts = [
                tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for r in rows
            ]
            indexed = sorted(enumerate(prompts), key=lambda x: len(x[1]))
            raws = [""] * len(prompts)
            bs = 32
            t0 = time.perf_counter()
            for st in range(0, len(indexed), bs):
                batch = indexed[st : st + bs]
                enc = tokenizer([p for _, p in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                plen = enc["input_ids"].shape[1]
                with torch.inference_mode(), torch.autocast("cuda", dtype=eval_dtype):
                    out = eval_model.generate(
                        **enc, max_new_tokens=256, do_sample=False, temperature=None, top_p=None, top_k=None,
                        use_cache=True, eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id,
                    )
                for j, (oi, _) in enumerate(batch):
                    gen = out[j, plen:]
                    eos = (gen == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                    if len(eos) > 0:
                        gen = gen[: int(eos[0])]
                    raws[oi] = tokenizer.decode(gen, skip_special_tokens=True).strip()
                del enc, out
            metrics, preds = compute_suite_metrics(rows, raws)
            metrics["eval_seconds"] = round(time.perf_counter() - t0, 2)
            eval_results[label][sname] = metrics
            fname = f"preds_{label}_nf4_{sname}.json"
            payload_str = json.dumps({"metrics": metrics, "predictions": preds}, ensure_ascii=False, indent=2)
            pred_files[fname] = payload_str
            (vol_out / fname).write_text(payload_str, encoding="utf-8")
            print(
                f"  [NF4-FP16 {label} | {sname}] ctrl={metrics['control_exact']} | sch={metrics['schema_valid']} | "
                f"f1={metrics['decision_macro_f1']} | {metrics['eval_seconds']}s",
                flush=True,
            )

    # Pack adapters to volume and also return tar bytes + sha256!
    packs_meta = {}
    packs_bytes = {}
    for ep_name in ("adapter_epoch_2", "adapter_epoch_3"):
        folder = out_dir / ep_name
        tar_p = vol_out / f"{ep_name}.tar.gz"
        with tarfile.open(tar_p, "w:gz", compresslevel=1) as tf:
            for f in sorted(folder.iterdir()):
                tf.add(f, arcname=f.name)
        tb = tar_p.read_bytes()
        packs_meta[ep_name] = {"tar_name": tar_p.name, "tar_size": len(tb), "tar_sha256": sha256_bytes(tb)}
        packs_bytes[ep_name] = tb

    result = {
        "base_model": BASE_MODEL,
        "base_revision": BASE_REVISION,
        "gpu": gpu_name,
        "dataset_sha256": actual_sha,
        "train_rows": len(examples),
        "train_seconds": train_secs,
        "total_seconds": round(time.perf_counter() - started, 2),
        "recipe": RECIPE,
        "eval_mode": "4bit_nf4_fp16_peft_exact_production",
        "eval_results": eval_results,
        "packs": packs_meta,
    }
    (vol_out / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    hf_vol.commit()
    return {"result": result, "pred_files": pred_files, "packs_bytes": packs_bytes}


@app.local_entrypoint()
def main():
    manifest = json.loads((TR / "manifest.json").read_text("utf-8"))
    sha = manifest["train_metadata_sha256"]
    nrows = manifest["counts"]["total_train"]
    print(f"Launching Modal A100-40GB QLoRA 4-bit NF4 training (rows={nrows}, sha={sha[:16]}...)...", flush=True)
    out = train_and_eval_a1_v5_qlora.remote(sha, nrows)

    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    res = out["result"]
    (LOCAL_OUT / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    for fname, content in out["pred_files"].items():
        (LOCAL_OUT / fname).write_text(content, encoding="utf-8")

    for ep_name, tb in out["packs_bytes"].items():
        expected_h = res["packs"][ep_name]["tar_sha256"]
        got_h = sha256_bytes(tb)
        if got_h != expected_h:
            raise ValueError(f"SHA mismatch on {ep_name}: {got_h} != {expected_h}")
        tar_local = LOCAL_OUT / f"{ep_name}.tar.gz"
        tar_local.write_bytes(tb)
        dest = LOCAL_OUT / ep_name
        dest.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar_local, "r:gz") as tf:
            tf.extractall(dest)
        tar_local.unlink()
        print(f"Verified & extracted {ep_name} ({got_h[:16]}...)", flush=True)

    print("\n=== MODAL A100-40GB A1 v5 QLORA COMPLETE ===", flush=True)
    print(json.dumps(res["eval_results"], ensure_ascii=False, indent=2), flush=True)
