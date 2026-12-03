"""Immutable A3 supplementation bundles and fast BF16 LoRA, matching the A2 runner."""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any

from src.training.a3_v2_protocol import (
    A3_SYSTEM_PROMPT,
    DEFAULT_QWEN3_DIR,
    detect_supplementation_status,
    extract_public_citations,
    load_qwen3_tokenizer,
    parse_public_context_blocks,
    validate_a3_sample_record,
)

ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = (
    "src/training/a3_v2_training.py",
    "src/training/a3_v2_protocol.py",
    "scripts/modal_train_a3_v2.py",
)


def read(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path: Path | str, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def sha(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def lines(path: Path | str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_name(name: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", name) or ".." in name:
        raise ValueError(f"Tên run/checkpoint không hợp lệ: {name}")
    return name


def encode_sample(tokenizer: Any, messages: list[dict[str, str]], max_length: int) -> dict[str, Any]:
    """Encode sample using Qwen3 chat template with assistant-only loss masking and thinking disabled."""
    prompt = tokenizer.apply_chat_template(
        messages[:2], tokenize=True, add_generation_prompt=True, enable_thinking=False
    )
    full = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False, enable_thinking=False
    )
    if full[:len(prompt)] != prompt or not 0 < len(prompt) < len(full):
        raise ValueError("Chat template không khớp assistant-only loss masking")
    if len(full) > max_length:
        raise ValueError(f"Mẫu có {len(full)} token > {max_length}; không tự cắt")
    return dict(
        input_ids=full,
        labels=[-100] * len(prompt) + full[len(prompt):],
        length=len(full),
        prompt_length=len(prompt),
    )


def prepare_bundle(dataset_dir: Path | str, config_path: Path | str, output_dir: Path | str, tokenizer: Any = None) -> tuple[Path, dict[str, Any]]:
    """Build immutable bundle for Agent A3 SFT training."""
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    config = read(config_path)
    if config["model"] != "Qwen/Qwen3-1.7B" or config["epochs"] < 1:
        raise ValueError("Cấu hình model/epochs không hợp lệ")
    if any(config[k] < 1 for k in ("batch_size", "gradient_accumulation_steps", "max_length", "save_steps")):
        raise ValueError("Batch, độ dài và khoảng lưu phải dương")

    source = {f"{split}.jsonl": sha(dataset_dir / f"{split}.jsonl") for split in ("train", "validation", "test")}
    dataset_manifest = read(dataset_dir / "manifest.json")
    for split in ("train", "validation", "test"):
        info = dataset_manifest["splits"][split]
        if info["file"] != f"{split}.jsonl" or info["sha256"] != source[f"{split}.jsonl"]:
            raise ValueError(f"Dữ liệu {split} khác manifest; cần chốt lại dữ liệu trước prepare")
    if (dataset_dir / "system_prompt.txt").read_text(encoding="utf-8").strip() != A3_SYSTEM_PROMPT:
        raise ValueError("system_prompt.txt khác prompt huấn luyện")
    source["dataset_manifest.json"] = sha(dataset_dir / "manifest.json")
    source["system_prompt.txt"] = sha(dataset_dir / "system_prompt.txt")
    code = {name: sha(ROOT / name) for name in CODE_FILES if (ROOT / name).exists()}
    model_manifest = read(DEFAULT_QWEN3_DIR / "download_manifest.json")
    if model_manifest["repo"] != config["model"] or model_manifest["revision"] != config["revision"]:
        raise ValueError("Model manifest khác checkpoint đã chốt")
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if sha(DEFAULT_QWEN3_DIR / name) != model_manifest["sha256"][name]:
            raise ValueError(f"Tokenizer local checksum sai: {name}")

    identity = dict(config=config, source_sha256=source, code_sha256=code, model_manifest=model_manifest)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = output_dir / fingerprint[:16]
    if (folder / "manifest.json").is_file():
        manifest = verify_bundle(folder)
        write(output_dir / "latest.json", {"bundle": str(folder.resolve()), "fingerprint": fingerprint})
        return folder, manifest

    tokenizer = tokenizer or load_qwen3_tokenizer()
    samples, tokens, chunks, families, ids = {}, {}, {}, {}, set()
    for split in ("train", "validation", "test"):
        samples[split] = lines(dataset_dir / f"{split}.jsonl")
        if not samples[split]:
            raise ValueError(f"Tập rỗng: {split}")
        tokens[split] = []
        chunks[split], families[split] = set(), set()
        for rec in samples[split]:
            errs = validate_a3_sample_record(rec)
            meta = rec["metadata"]
            if errs or meta["split"] != split or meta["sample_id"] in ids:
                raise ValueError(f"{meta['sample_id']}: {errs or 'sai split hoặc trùng ID'}")
            ids.add(meta["sample_id"])
            for cid in meta["source_chunk_ids"]:
                chunks[split].add(cid)
            families[split].add(meta["family_id"])
            tokens[split].append(encode_sample(tokenizer, rec["messages"], config["max_length"]))
        print(f"Prepared {split}: {len(samples[split])} samples", flush=True)

    # Check cross-split leakage for chunks and families
    for groups, group_name in ((chunks, "chunk"), (families, "family")):
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            overlap = groups[a] & groups[b]
            if overlap:
                raise ValueError(f"Rò rỉ {group_name} giữa {a} và {b}: {len(overlap)} mục trùng")

    folder.mkdir(parents=True, exist_ok=False)
    file_hashes = {}
    for split in samples:
        for name, records in ((f"{split}.jsonl", samples[split]), (f"{split}.tokens.jsonl", tokens[split])):
            path = folder / name
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
            file_hashes[name] = sha(path)

    write(folder / "model_manifest.json", model_manifest)
    file_hashes["model_manifest.json"] = sha(folder / "model_manifest.json")
    (folder / "dataset_manifest.json").write_bytes((dataset_dir / "manifest.json").read_bytes())
    file_hashes["dataset_manifest.json"] = sha(folder / "dataset_manifest.json")

    lengths = [r["length"] for rows in tokens.values() for r in rows]
    asst_lengths = [len(r["labels"]) - r["prompt_length"] for rows in tokens.values() for r in rows]
    stats = dict(
        split_counts={s: len(r) for s, r in samples.items()},
        total_token_min=min(lengths),
        total_token_median=statistics.median(lengths),
        total_token_max=max(lengths),
        assistant_token_max=max(asst_lengths),
        truncated_samples=0,
        train_tokens=sum(r["length"] for r in tokens["train"]),
        effective_batch_size=config["batch_size"] * config["gradient_accumulation_steps"],
        dataset_version=dataset_manifest["version"],
        expected_steps=math.ceil(math.ceil(len(tokens["train"]) / config["batch_size"]) / config["gradient_accumulation_steps"]) * config["epochs"],
    )
    manifest = dict(
        fingerprint=fingerprint,
        config=config,
        source_sha256=source,
        code_sha256=code,
        files_sha256=file_hashes,
        statistics=stats,
        system_prompt=A3_SYSTEM_PROMPT,
    )
    write(folder / "manifest.json", manifest)
    write(output_dir / "latest.json", {"bundle": str(folder.resolve()), "fingerprint": fingerprint})
    return folder, manifest


def verify_bundle(folder: Path | str) -> dict[str, Any]:
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    for name, expected in manifest["files_sha256"].items():
        if Path(name).name != name or sha(folder / name) != expected:
            raise ValueError(f"Bundle checksum sai: {name}")
    for name, expected in manifest["code_sha256"].items():
        if (ROOT / name).exists() and sha(ROOT / name) != expected:
            raise ValueError(f"Code thay đổi sau prepare; chạy prepare lại: {name}")
    return manifest


def assistant_token_loss(model: Any, batch: dict[str, Any], num_items_in_batch: int | None = None) -> Any:
    """Exact masked causal CE; project to vocabulary only for supervised positions."""
    import torch
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = batch["input_ids"].device.type
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        output = core.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
            return_dict=True,
        )
        targets = batch["labels"][:, 1:]
        mask = targets.ne(-100)
        if not bool(mask.any()):
            raise ValueError("Batch không có token đáp án")
        hidden = output.last_hidden_state[:, :-1][mask]
        logits = core.lm_head(hidden)
    total = torch.nn.functional.cross_entropy(logits.float(), targets[mask], reduction="sum")
    denominator = num_items_in_batch if num_items_in_batch is not None else mask.sum()
    return total / torch.as_tensor(denominator, device=total.device).clamp_min(1)


class AssistantCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        import torch
        length = math.ceil(max(len(r["input_ids"]) for r in rows) / 8) * 8
        ids = torch.full((len(rows), length), self.pad_token_id, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        attention = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            n = len(row["input_ids"])
            ids[i, :n] = torch.tensor(row["input_ids"])
            labels[i, :n] = torch.tensor(row["labels"])
            attention[i, :n] = 1
        return dict(input_ids=ids, labels=labels, attention_mask=attention)


def trainer_class():
    from transformers import Trainer

    class FastTrainer(Trainer):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.model_accepts_loss_kwargs = True

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            loss = assistant_token_loss(model, inputs, num_items_in_batch)
            return (loss, {"loss": loss}) if return_outputs else loss

    return FastTrainer


def resume_checkpoint(run: Path | str, resume: bool) -> str | None:
    run = Path(run)
    if not resume:
        if (run / "run_status.json").exists():
            raise ValueError("Run đã tồn tại; dùng --resume hoặc một --run-name mới")
        return None
    if read(run / "run_status.json")["status"] == "completed":
        raise ValueError("Train đã hoàn tất; dùng action evaluate")
    checkpoints = sorted(
        (p for p in run.glob("checkpoint-*") if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    for path in reversed(checkpoints):
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")
        if all((path / name).is_file() for name in required):
            return str(path)
    raise ValueError("Chưa có checkpoint đầy đủ để resume; không tự khởi động lại từ đầu")


def save_loss_plot(run: Path | str, history: list[dict[str, Any]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    for key, label in (("loss", "Train loss"), ("eval_loss", "Validation loss")):
        points = [(x["step"], x[key]) for x in history if key in x]
        if points:
            ax.plot(*zip(*points), marker="o" if key == "eval_loss" else None, label=label)
    ax.set(xlabel="Optimizer step", ylabel="Assistant-token cross entropy", title="A3 Qwen3-1.7B SFT — LoRA BF16")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    folder = Path(run) / "plots"
    folder.mkdir(exist_ok=True)
    fig.savefig(folder / "01_loss.png", dpi=180)
    plt.close(fig)


def train(bundle: Path | str, run: Path | str, model_dir: Path | str, resume: bool = False, commit: Any = lambda: None) -> dict[str, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, TrainingArguments, set_seed

    bundle, run = Path(bundle), Path(run)
    manifest = verify_bundle(bundle)
    config = manifest["config"]
    checkpoint = resume_checkpoint(run, resume)
    if resume and read(run / "bundle_manifest.json")["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Resume cần đúng bundle/config/code của lần train ban đầu")

    run.mkdir(parents=True, exist_ok=True)
    write(run / "bundle_manifest.json", manifest)
    for name in CODE_FILES:
        target = run / "code_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if (ROOT / name).exists():
            target.write_bytes((ROOT / name).read_bytes())

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Cần GPU có BF16 (A100/H100/L4)")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(config["seed"])

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    base_model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
    )
    base_model.config.use_cache = False

    lora_config = LoraConfig(
        r=config["lora_r"],
        lora_alpha=config["lora_alpha"],
        lora_dropout=config["lora_dropout"],
        target_modules=config["target_modules"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_config)
    print(f"LoRA Trainable: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} params", flush=True)

    class Dataset:
        def __init__(self, split_name: str):
            self.rows = lines(bundle / f"{split_name}.tokens.jsonl")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, idx):
            return self.rows[idx]

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started, self.initial_step = time.perf_counter(), state.global_step

        def on_log(self, args, state, control, logs=None, **kwargs):
            done = state.global_step - self.initial_step
            if done > 0:
                eta = (time.perf_counter() - self.started) / done * (state.max_steps - state.global_step)
                print(f"step {state.global_step}/{state.max_steps}; epoch={state.epoch:.3f}; ETA={eta / 60:.1f} min", flush=True)
            write(run / "trainer_log.json", state.log_history)

        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_save = True
            return control

        def on_save(self, args, state, control, **kwargs):
            write(run / "run_status.json", dict(status="running", step=state.global_step,
                  epoch=state.epoch, last_checkpoint=f"checkpoint-{state.global_step}"))
            commit()  # Commit after checkpoint files exist, not on_step_end.

    args = TrainingArguments(
        output_dir=str(run),
        num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"],
        per_device_eval_batch_size=config["eval_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"],
        weight_decay=config["weight_decay"],
        warmup_ratio=config["warmup_ratio"],
        lr_scheduler_type="cosine",
        optim="adamw_torch_fused",
        bf16=True,
        tf32=True,
        group_by_length=True,
        gradient_checkpointing=config.get("gradient_checkpointing", False),
        eval_strategy="epoch",
        save_strategy="steps",
        save_steps=config["save_steps"],
        save_total_limit=8,
        save_only_model=False,
        prediction_loss_only=True,
        load_best_model_at_end=False,
        logging_steps=5,
        logging_first_step=True,
        report_to="none",
        remove_unused_columns=False,
        label_names=["labels"],
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        seed=config["seed"],
        data_seed=config["seed"],
        max_grad_norm=1.0,
    )

    trainer = trainer_class()(
        model=model,
        args=args,
        train_dataset=Dataset("train"),
        eval_dataset=Dataset("validation"),
        data_collator=AssistantCollator(tokenizer.pad_token_id),
        callbacks=[Progress()],
    )

    write(run / "run_status.json", dict(status="running", resumed_from=checkpoint))
    commit()
    start = time.perf_counter()
    try:
        result = trainer.train(resume_from_checkpoint=checkpoint)
        trainer.save_model(str(run / "adapter"))
        tokenizer.save_pretrained(run / "adapter")
        write(run / "download_manifest.json", {
            "sha256": {str(p.relative_to(run)): sha(p) for p in (run / "adapter").iterdir() if p.is_file()}
        })
        write(run / "training_metrics.json", result.metrics)
        write(run / "trainer_log.json", trainer.state.log_history)
        save_loss_plot(run, trainer.state.log_history)
        write(run / "summary.json", dict(
            status="completed",
            model=config["model"],
            revision=config["revision"],
            technique="LoRA BF16",
            final_epoch=trainer.state.epoch,
            global_step=trainer.state.global_step,
            adapter="adapter",
            selected_for_deployment=False,
            selection_basis=None,
            note="Train complete; generation evaluation is separate. Loss alone does not measure content accuracy.",
            elapsed_this_session_seconds=time.perf_counter() - start,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            gpu=torch.cuda.get_device_name(0),
            peak_vram_gib=torch.cuda.max_memory_allocated() / 2**30,
            resumed_from=checkpoint,
            bundle_fingerprint=manifest["fingerprint"],
        ))
        write(run / "run_status.json", dict(status="completed", step=trainer.state.global_step, epoch=trainer.state.epoch))
    except BaseException as exc:
        write(run / "run_status.json", dict(status="interrupted", error=f"{type(exc).__name__}: {exc}", step=trainer.state.global_step, epoch=trainer.state.epoch))
        raise
    finally:
        commit()
    return read(run / "summary.json")


def evaluate(bundle: Path | str, run: Path | str, model_dir: Path | str, variant: str = "adapter", checkpoint: str = "adapter", split: str = "validation", commit: Any = lambda: None) -> dict[str, Any]:
    """Generation evaluation of Agent A3 on validation or test split."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bundle, run = Path(bundle), Path(run)
    manifest = verify_bundle(bundle)
    if read(run / "bundle_manifest.json")["fingerprint"] != manifest["fingerprint"]:
        raise ValueError("Đánh giá phải dùng đúng bundle của run")
    if split not in ("validation", "test") or variant not in ("base", "adapter"):
        raise ValueError("Sai split hoặc variant")
    safe_name(checkpoint)
    config = manifest["config"]
    adapter = run / checkpoint
    if variant == "adapter" and not (adapter / "adapter_model.safetensors").exists():
        raise ValueError(f"Chưa có adapter: {adapter}")
    adapter_sha = sha(adapter / "adapter_model.safetensors") if variant == "adapter" else None

    tag = f"{split}_{variant}_{checkpoint if variant == 'adapter' else 'original'}"
    out = run / "evaluations" / tag
    out.mkdir(parents=True, exist_ok=True)

    identity = dict(
        bundle_fingerprint=manifest["fingerprint"],
        split=split,
        variant=variant,
        adapter_sha256=adapter_sha,
        checkpoint=checkpoint,
        max_new_tokens=config["max_new_tokens"],
        quantization="NF4",
        compute_dtype="float16",
    )
    if (out / "identity.json").exists() and read(out / "identity.json") != identity:
        raise ValueError("Kết quả đánh giá cũ thuộc cấu hình khác")
    write(out / "identity.json", identity)

    records, encoded = lines(bundle / f"{split}.jsonl"), lines(bundle / f"{split}.tokens.jsonl")
    cached = {r["sample_id"]: r for r in lines(out / "predictions.jsonl")} if (out / "predictions.jsonl").exists() else {}
    pending = sorted(
        (i for i, r in enumerate(records) if r["metadata"]["sample_id"] not in cached),
        key=lambda i: encoded[i]["prompt_length"],
    )

    started = time.perf_counter()
    if pending:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            model_dir,
            local_files_only=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
            device_map={"": 0},
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            ),
        )
        if variant == "adapter":
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
        model.eval()
        model.config.use_cache = True

        for start_idx in range(0, len(pending), config["eval_batch_size"]):
            selected = pending[start_idx:start_idx + config["eval_batch_size"]]
            inputs = tokenizer.pad(
                [{"input_ids": encoded[i]["input_ids"][:encoded[i]["prompt_length"]],
                  "attention_mask": [1] * encoded[i]["prompt_length"]} for i in selected],
                return_tensors="pt",
                padding=True,
            ).to("cuda")
            prompt_len = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=config["max_new_tokens"],
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                    eos_token_id=tokenizer.eos_token_id,
                    pad_token_id=tokenizer.pad_token_id,
                )

            with (out / "predictions.jsonl").open("a", encoding="utf-8") as stream:
                for i, output in zip(selected, outputs):
                    ids = output[prompt_len:].tolist()
                    finished = tokenizer.eos_token_id in ids
                    raw = tokenizer.decode(ids, skip_special_tokens=True).strip()
                    record = records[i]
                    meta = record["metadata"]
                    predicted_status = detect_supplementation_status(raw)
                    predicted_cits = extract_public_citations(raw)
                    if (not set(predicted_cits) <= set(meta["context_map"])
                            or re.search(r"\[I\d+\]", raw)):
                        predicted_status = "invalid"

                    row = dict(
                        sample_id=meta["sample_id"],
                        expected_status=meta["supplementation_status"],
                        predicted_status=predicted_status,
                        expected_citations=meta["gold_context_ids"],
                        predicted_citations=predicted_cits,
                        reference_answer=record["messages"][2]["content"],
                        raw_output=raw,
                        truncated=not finished,
                    )
                    cached[row["sample_id"]] = row
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")

            print(f"{tag}: {len(cached)}/{len(records)}", flush=True)
            if (start_idx // config["eval_batch_size"]) % 5 == 0:
                commit()

    rows = [cached[r["metadata"]["sample_id"]] for r in records]
    metrics = evaluation_metrics(rows)
    metrics.update(identity, elapsed_this_session_seconds=time.perf_counter() - started)
    write(out / "metrics.json", metrics)
    write(out / "errors.json", [r for r in rows if r["predicted_status"] != r["expected_status"] or set(r["expected_citations"]) != set(r["predicted_citations"])])
    save_evaluation_plots(out, metrics)
    commit()
    return metrics


def evaluation_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    statuses = ["added", "no_new_information", "insufficient_evidence"]
    confusion = {s: {p: 0 for p in [*statuses, "invalid"]} for s in statuses}
    tp = fp = fn = exact_citations = 0

    for row in rows:
        exp_s, pred_s = row["expected_status"], row["predicted_status"]
        pred_s = pred_s if pred_s in statuses else "invalid"
        confusion[exp_s][pred_s] += 1

        exp_c = set(row["expected_citations"])
        pred_c = set(row["predicted_citations"])
        tp += len(exp_c & pred_c)
        fp += len(pred_c - exp_c)
        fn += len(exp_c - pred_c)
        if exp_c == pred_c:
            exact_citations += 1

    status_acc = sum(confusion[s][s] for s in statuses) / len(rows) if rows else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    exact_ratio = exact_citations / len(rows) if rows else 0.0
    f1_by_status = {}
    for status in statuses:
        true_positive = confusion[status][status]
        false_positive = sum(confusion[s][status] for s in statuses if s != status)
        false_negative = sum(confusion[status][p] for p in [*statuses, "invalid"] if p != status)
        denom = 2 * true_positive + false_positive + false_negative
        f1_by_status[status] = 2 * true_positive / denom if denom else 0.0

    return dict(
        total_samples=len(rows),
        supplementation_status_accuracy=round(status_acc, 4),
        citation_precision=round(prec, 4),
        citation_recall=round(rec, 4),
        citation_f1=round(f1, 4),
        exact_citation_match_rate=round(exact_ratio, 4),
        status_confusion_matrix=confusion,
        f1_by_decision=f1_by_status,
        status_macro_f1=sum(f1_by_status.values()) / len(statuses),
        valid_output_rate=sum(r["predicted_status"] in statuses for r in rows) / len(rows) if rows else 0.0,
        truncated_outputs=sum(r["truncated"] for r in rows),
        note="Status and citation metrics check protocol behavior, not semantic/clinical correctness.",
    )


def save_evaluation_plots(out, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    statuses = ["added", "no_new_information", "insufficient_evidence"]
    labels = ["Bổ sung", "Không có ý mới", "Thiếu bằng chứng"]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    values = [[metrics["status_confusion_matrix"][s][p] for p in [*statuses, "invalid"]] for s in statuses]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.imshow(values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(4), [*labels, "Không hợp lệ"], rotation=15)
    ax.set_yticks(range(3), labels)
    ax.set(xlabel="Dự đoán", ylabel="Nhãn tham chiếu", title="A3 — Ma trận nhầm lẫn trạng thái")
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(out / "04_confusion_matrix.png", dpi=180)
    plt.close(fig)
    scores = [metrics["f1_by_decision"][s] for s in statuses]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, scores, color="#168b84")
    ax.set(ylim=(0, 1.12), ylabel="F1", title="A3 — F1 theo trạng thái bổ sung")
    for i, value in enumerate(scores):
        ax.text(i, value + 0.02, f"{value:.1%}", ha="center")
    fig.tight_layout()
    fig.savefig(out / "05_f1_by_decision.png", dpi=180)
    plt.close(fig)
