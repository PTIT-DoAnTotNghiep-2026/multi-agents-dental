"""Immutable A2 v5 bundles, fast BF16 LoRA training, separate generation evaluation."""
from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import time
from pathlib import Path

from src.training.a2_v5_protocol import (
    A2_V5_SYSTEM_PROMPT, DEFAULT_QWEN3_DIR, load_qwen3_tokenizer, validate_sample_record,
)

ROOT = Path(__file__).resolve().parents[2]
CODE_FILES = ("src/training/a2_v5_training.py", "src/training/a2_v5_protocol.py",
              "src/agents/internal_answer.py", "src/agents/contracts.py", "scripts/modal_train_a2_v5.py")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def safe_name(name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,100}", name) or ".." in name:
        raise ValueError("Tên run/checkpoint không hợp lệ")
    return name


def encode_sample(tokenizer, messages, max_length):
    prompt = tokenizer.apply_chat_template(messages[:2], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=False, enable_thinking=False)
    if full[:len(prompt)] != prompt or not 0 < len(prompt) < len(full):
        raise ValueError("Chat template không khớp assistant-only loss")
    if len(full) > max_length:
        raise ValueError(f"Mẫu có {len(full)} token > {max_length}; không tự cắt")
    return dict(input_ids=full, labels=[-100] * len(prompt) + full[len(prompt):],
                length=len(full), prompt_length=len(prompt))


def prepare_bundle(dataset_dir, config_path, output_dir, tokenizer=None):
    dataset_dir, output_dir = Path(dataset_dir), Path(output_dir)
    config = read(config_path)
    if config["model"] != "Qwen/Qwen3-1.7B" or config["epochs"] < 1:
        raise ValueError("Cấu hình model/epochs không hợp lệ")
    if any(config[k] < 1 for k in ("batch_size", "gradient_accumulation_steps", "max_length", "save_steps")):
        raise ValueError("Batch, độ dài và khoảng lưu phải dương")
    source = {f"{split}.jsonl": sha(dataset_dir / f"{split}.jsonl") for split in ("train", "validation", "test")}
    code = {name: sha(ROOT / name) for name in CODE_FILES}
    model_manifest = read(DEFAULT_QWEN3_DIR / "download_manifest.json")
    if model_manifest["repo"] != config["model"] or model_manifest["revision"] != config["revision"]:
        raise ValueError("Model manifest khác checkpoint đã chốt")
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        if sha(DEFAULT_QWEN3_DIR / name) != model_manifest["sha256"][name]:
            raise ValueError("Tokenizer local checksum sai: " + name)
    identity = dict(config=config, source_sha256=source, code_sha256=code, model_manifest=model_manifest)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    folder = output_dir / fingerprint[:16]
    if (folder / "manifest.json").is_file():
        manifest = verify_bundle(folder)
        write(output_dir / "latest.json", {"bundle": str(folder.resolve()), "fingerprint": fingerprint})
        return folder, manifest
    tokenizer = tokenizer or load_qwen3_tokenizer()
    samples, tokens, documents, chunks, families, ids = {}, {}, {}, {}, {}, set()
    for split in ("train", "validation", "test"):
        samples[split] = lines(dataset_dir / f"{split}.jsonl")
        if not samples[split]:
            raise ValueError("Tập rỗng: " + split)
        tokens[split] = []
        documents[split], chunks[split], families[split] = set(), set(), set()
        for rec in samples[split]:
            errors = validate_sample_record(rec)
            meta = rec["metadata"]
            if errors or meta["split"] != split or meta["sample_id"] in ids:
                raise ValueError(f"{meta['sample_id']}: {errors or 'sai split/trùng ID'}")
            ids.add(meta["sample_id"])
            documents[split].update(meta["source_document_ids"])
            chunks[split].update(meta["source_chunk_ids"])
            families[split].add(meta["family_id"])
            tokens[split].append(encode_sample(tokenizer, rec["messages"], config["max_length"]))
        print(f"Prepared {split}: {len(samples[split])} samples", flush=True)
    for groups in (documents, chunks, families):
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            if groups[a] & groups[b]:
                raise ValueError(f"Rò rỉ nguồn/họ mẫu giữa {a} và {b}")
    folder.mkdir(parents=True, exist_ok=False)
    file_hashes = {}
    for split in samples:
        for name, records in ((f"{split}.jsonl", samples[split]), (f"{split}.tokens.jsonl", tokens[split])):
            path = folder / name
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
            file_hashes[name] = sha(path)
    write(folder / "model_manifest.json", model_manifest)
    file_hashes["model_manifest.json"] = sha(folder / "model_manifest.json")
    lengths = [r["length"] for rows in tokens.values() for r in rows]
    stats = dict(split_counts={s: len(r) for s, r in samples.items()},
                 total_token_min=min(lengths), total_token_median=statistics.median(lengths),
                 total_token_max=max(lengths), truncated_samples=0,
                 train_tokens=sum(r["length"] for r in tokens["train"]),
                 effective_batch_size=config["batch_size"] * config["gradient_accumulation_steps"],
                 expected_steps=math.ceil(math.ceil(len(tokens["train"]) / config["batch_size"]) /
                                          config["gradient_accumulation_steps"]) * config["epochs"])
    manifest = dict(fingerprint=fingerprint, config=config, source_sha256=source, code_sha256=code,
                    files_sha256=file_hashes, statistics=stats, system_prompt=A2_V5_SYSTEM_PROMPT)
    write(folder / "manifest.json", manifest)
    write(output_dir / "latest.json", {"bundle": str(folder.resolve()), "fingerprint": fingerprint})
    return folder, manifest


def verify_bundle(folder):
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    for name, expected in manifest["files_sha256"].items():
        if Path(name).name != name or sha(folder / name) != expected:
            raise ValueError("Bundle checksum sai: " + name)
    for name, expected in manifest["code_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Code thay đổi sau prepare; chạy prepare lại: " + name)
    return manifest


def assistant_token_loss(model, batch, num_items_in_batch=None):
    """Exact masked causal CE; project to vocabulary only for supervised positions."""
    import torch
    core = model.get_base_model() if hasattr(model, "get_base_model") else model
    # Accelerate wraps PeftModel.forward with autocast. Calling its backbone
    # directly bypasses that wrapper, so the sparse path needs its own context.
    device = batch["input_ids"].device.type
    with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
        output = core.model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                            use_cache=False, return_dict=True)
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
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, rows):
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


def resume_checkpoint(run, resume):
    run = Path(run)
    if not resume:
        if (run / "run_status.json").exists():
            raise ValueError("Run đã tồn tại; dùng --resume hoặc một --run-name mới")
        return None
    if read(run / "run_status.json")["status"] == "completed":
        raise ValueError("Train đã hoàn tất; dùng action evaluate")
    checkpoints = sorted((p for p in run.glob("checkpoint-*") if p.is_dir() and re.fullmatch(r"checkpoint-\d+", p.name)),
                         key=lambda p: int(p.name.split("-")[-1]))
    for path in reversed(checkpoints):
        required = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "adapter_model.safetensors")
        if all((path / name).is_file() for name in required):
            return str(path)
    raise ValueError("Chưa có checkpoint đầy đủ để resume; không tự khởi động lại từ đầu")


def save_loss_plot(run, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, label in (("loss", "Train loss"), ("eval_loss", "Validation loss")):
        points = [(x["step"], x[key]) for x in history if key in x]
        if points:
            ax.plot(*zip(*points), marker="o" if key == "eval_loss" else None, label=label)
    ax.set(xlabel="Optimizer step", ylabel="Assistant-token cross entropy", title="A2 Qwen3-1.7B — LoRA BF16")
    ax.legend(); ax.grid(alpha=.2); fig.tight_layout()
    folder = Path(run) / "plots"; folder.mkdir(exist_ok=True)
    fig.savefig(folder / "01_loss.png", dpi=180); plt.close(fig)


def train(bundle, run, model_dir, resume=False, commit=lambda: None):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments, set_seed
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
        target.write_bytes((ROOT / name).read_bytes())
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Cần GPU có BF16: A100/H100")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
        trust_remote_code=False, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", r=config["lora_r"],
        lora_alpha=config["lora_alpha"], lora_dropout=config["lora_dropout"],
        target_modules=config["target_modules"], bias="none", revision=config["revision"]))
    model.peft_config["default"].base_model_name_or_path = config["model"]
    write(run / "config.json", config)
    if config["gradient_checkpointing"]:
        model.enable_input_require_grads()
    model.print_trainable_parameters()

    class Dataset(torch.utils.data.Dataset):
        def __init__(self, split):
            self.rows = lines(bundle / f"{split}.tokens.jsonl")
        def __len__(self):
            return len(self.rows)
        def __getitem__(self, i):
            return self.rows[i]

    class Progress(TrainerCallback):
        def __init__(self):
            self.started, self.initial_step = None, None
        def on_train_begin(self, args, state, control, **kwargs):
            self.started, self.initial_step = time.perf_counter(), state.global_step
        def on_log(self, args, state, control, logs=None, **kwargs):
            elapsed = time.perf_counter() - self.started
            done = state.global_step - self.initial_step
            if done > 0:
                eta = elapsed / done * (state.max_steps - state.global_step)
                print(f"step {state.global_step}/{state.max_steps}; epoch={state.epoch:.3f}; ETA={eta/60:.1f} min", flush=True)
            write(run / "trainer_log.json", state.log_history)
        def on_epoch_end(self, args, state, control, **kwargs):
            control.should_save = True
            return control
        def on_save(self, args, state, control, **kwargs):
            write(run / "run_status.json", dict(status="running", step=state.global_step,
                  epoch=state.epoch, last_checkpoint=f"checkpoint-{state.global_step}"))
            commit()

    args = TrainingArguments(output_dir=str(run), num_train_epochs=config["epochs"],
        per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"], learning_rate=config["learning_rate"],
        warmup_ratio=config["warmup_ratio"], weight_decay=config["weight_decay"],
        lr_scheduler_type="cosine", optim="adamw_torch_fused", bf16=True, tf32=True,
        gradient_checkpointing=config["gradient_checkpointing"], group_by_length=True,
        save_strategy="steps", save_steps=config["save_steps"], save_total_limit=8, save_only_model=False,
        eval_strategy="epoch", prediction_loss_only=True, load_best_model_at_end=False,
        logging_steps=5, logging_first_step=True, report_to="none", remove_unused_columns=False,
        label_names=["labels"], dataloader_num_workers=2, dataloader_pin_memory=True,
        seed=config["seed"], data_seed=config["seed"], max_grad_norm=1.0)
    trainer = trainer_class()(model=model, args=args, train_dataset=Dataset("train"), eval_dataset=Dataset("validation"),
                          data_collator=AssistantCollator(tokenizer.pad_token_id), callbacks=[Progress()])
    write(run / "run_status.json", dict(status="running", resumed_from=checkpoint))
    commit()
    start = time.perf_counter()
    try:
        result = trainer.train(resume_from_checkpoint=checkpoint)
        # This is the full final epoch, not an implicitly selected early checkpoint.
        trainer.save_model(str(run / "adapter"))
        tokenizer.save_pretrained(run / "adapter")
        write(run / "download_manifest.json", {"sha256": {
            str(p.relative_to(run)): sha(p) for p in (run / "adapter").iterdir() if p.is_file()}})
        write(run / "training_metrics.json", result.metrics)
        write(run / "trainer_log.json", trainer.state.log_history)
        save_loss_plot(run, trainer.state.log_history)
        write(run / "summary.json", dict(status="completed", model=config["model"], revision=config["revision"],
            technique="LoRA BF16", final_epoch=trainer.state.epoch, global_step=trainer.state.global_step,
            adapter="adapter", selected_for_deployment=False, selection_basis=None,
            elapsed_this_session_seconds=time.perf_counter()-start,
            note="Train complete; generation evaluation is a separate action. Loss alone does not select a deployment model.",
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            gpu=torch.cuda.get_device_name(0), peak_vram_gib=torch.cuda.max_memory_allocated()/2**30,
            resumed_from=checkpoint, bundle_fingerprint=manifest["fingerprint"]))
        write(run / "run_status.json", dict(status="completed", step=trainer.state.global_step, epoch=trainer.state.epoch))
    except BaseException as exc:
        write(run / "run_status.json", dict(status="interrupted", error=type(exc).__name__+": "+str(exc),
                                           step=trainer.state.global_step, epoch=trainer.state.epoch))
        raise
    finally:
        commit()
    return read(run / "summary.json")


def evaluate(bundle, run, model_dir, variant="adapter", checkpoint="adapter", split="validation", commit=lambda: None):
    """Batched generation; status/citation metrics are not a clinical accuracy score."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from src.agents.contracts import Evidence
    from src.agents.internal_answer import parse_answer
    from src.training.a2_v5_protocol import parse_context_blocks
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
        raise ValueError("Chưa có adapter: " + str(adapter))
    adapter_sha = sha(adapter / "adapter_model.safetensors") if variant == "adapter" else None
    tag = f"{split}_{variant}_{checkpoint if variant == 'adapter' else 'original'}"
    out = run / "evaluations" / tag
    out.mkdir(parents=True, exist_ok=True)
    identity = dict(bundle_fingerprint=manifest["fingerprint"], split=split, variant=variant,
                    adapter_sha256=adapter_sha, checkpoint=checkpoint,
                    max_new_tokens=config["max_new_tokens"], quantization="NF4", compute_dtype="float16")
    if (out / "identity.json").exists() and read(out / "identity.json") != identity:
        raise ValueError("Kết quả đánh giá cũ thuộc cấu hình khác")
    write(out / "identity.json", identity)
    records, encoded = lines(bundle / f"{split}.jsonl"), lines(bundle / f"{split}.tokens.jsonl")
    cached = {r["sample_id"]: r for r in lines(out / "predictions.jsonl")} if (out / "predictions.jsonl").exists() else {}
    pending = sorted((i for i, r in enumerate(records) if r["metadata"]["sample_id"] not in cached),
                     key=lambda i: encoded[i]["prompt_length"])
    started = time.perf_counter()
    if pending:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
            dtype=torch.float16, attn_implementation="sdpa", device_map={"": 0},
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16))
        if variant == "adapter":
            model = PeftModel.from_pretrained(model, adapter, is_trainable=False, local_files_only=True)
        model.eval()
        model.config.use_cache = True
        for start in range(0, len(pending), config["eval_batch_size"]):
            selected = pending[start:start + config["eval_batch_size"]]
            inputs = tokenizer.pad([{"input_ids": encoded[i]["input_ids"][:encoded[i]["prompt_length"]],
                                     "attention_mask": [1] * encoded[i]["prompt_length"]} for i in selected],
                                   return_tensors="pt", padding=True).to("cuda")
            n = inputs["input_ids"].shape[1]
            with torch.inference_mode():
                outputs = model.generate(**inputs, max_new_tokens=config["max_new_tokens"],
                    do_sample=False, temperature=None, top_p=None, top_k=None,
                    eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            with (out / "predictions.jsonl").open("a", encoding="utf-8") as stream:
                for i, output in zip(selected, outputs):
                    ids = output[n:].tolist()
                    finished = tokenizer.eos_token_id in ids
                    raw = tokenizer.decode(ids, skip_special_tokens=True).strip()
                    record = records[i]; meta = record["metadata"]
                    contexts = parse_context_blocks(record["messages"][1]["content"])
                    evidence = [Evidence(evidence_id=key, source_id=meta["source_document_ids"][j],
                        chunk_id=meta["source_chunk_ids"][j], warehouse="internal", title="", content=text,
                        metadata={"warehouse": "internal"}) for j, (key, text) in enumerate(contexts.items())]
                    status, error = "invalid", None
                    try:
                        if not finished:
                            raise ValueError("Output reached token limit")
                        status = {"answered": "sufficient", "partial": "partial", "insufficient_evidence": "insufficient"}[parse_answer(raw, evidence).status]
                    except ValueError as exc:
                        error = str(exc)
                    row = dict(sample_id=meta["sample_id"], question=record["messages"][1]["content"].split("\n\nTài liệu:")[0],
                        question_aspect=meta["question_aspect"], sample_group=meta["sample_group"],
                        expected_status=meta["evidence_status"], predicted_status=status,
                        expected_citations=meta["gold_context_ids"], predicted_citations=prediction_citations(raw),
                        reference_answer=record["messages"][2]["content"], raw_output=raw,
                        truncated=not finished, error=error)
                    cached[row["sample_id"]] = row
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"{tag}: {len(cached)}/{len(records)}", flush=True)
            if (start // config["eval_batch_size"]) % 5 == 0:
                commit()
    rows = [cached[r["metadata"]["sample_id"]] for r in records]
    metrics = evaluation_metrics(rows)
    metrics.update(identity, elapsed_this_session_seconds=time.perf_counter()-started,
                   scope="Status classification, output format and gold citation matching only; not semantic/clinical answer accuracy.")
    write(out / "metrics.json", metrics)
    write(out / "errors.json", [r for r in rows if r["error"] or r["predicted_status"] != r["expected_status"]
                               or set(r["expected_citations"]) != set(r["predicted_citations"])])
    save_evaluation_plots(out, metrics)
    save_comparison_plot(run, split, checkpoint)
    commit()
    return metrics


def prediction_citations(raw):
    return list(dict.fromkeys(key.strip() for group in re.findall(r"\[(I\d+(?:\s*,\s*I\d+)*)\]", raw)
                             for key in group.split(",")))


def evaluation_metrics(rows):
    labels = ["sufficient", "partial", "insufficient"]
    confusion = [[0] * 4 for _ in labels]
    tp = predicted = gold = exact = 0
    for row in rows:
        actual, guess = row["expected_status"], row["predicted_status"]
        confusion[labels.index(actual)][labels.index(guess) if guess in labels else 3] += 1
        a, b = set(row["expected_citations"]), set(row["predicted_citations"])
        tp += len(a & b); predicted += len(b); gold += len(a)
        if actual != "insufficient":
            exact += int(a == b and guess != "invalid")
    f1 = {}
    for i, label in enumerate(labels):
        true_positive = confusion[i][i]
        false_positive = sum(confusion[j][i] for j in range(3) if j != i)
        false_negative = sum(confusion[i]) - true_positive
        f1[label] = 2 * true_positive / max(1, 2 * true_positive + false_positive + false_negative)
    answerable = sum(r["expected_status"] != "insufficient" for r in rows)
    return dict(samples=len(rows), status_accuracy=sum(confusion[i][i] for i in range(3))/max(1, len(rows)),
        status_macro_f1=sum(f1.values())/3, f1_by_decision=f1, confusion_matrix=confusion,
        true_labels=labels, predicted_labels=[*labels, "invalid"],
        valid_output_rate=sum(r["predicted_status"] != "invalid" for r in rows)/max(1, len(rows)),
        truncated_outputs=sum(r["truncated"] for r in rows),
        citation_micro_precision=tp/max(1, predicted), citation_micro_recall=tp/max(1, gold),
        citation_micro_f1=2*tp/max(1, predicted+gold),
        answerable_exact_citation_set_accuracy=exact/max(1, answerable))


def save_evaluation_plots(out, metrics):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    matrix = metrics["confusion_matrix"]
    ax.imshow(matrix, cmap="Blues")
    ax.set(xticks=range(4), xticklabels=metrics["predicted_labels"], yticks=range(3),
           yticklabels=metrics["true_labels"], xlabel="Predicted status", ylabel="Expected status",
           title="A2 evidence decision — confusion matrix")
    for i in range(3):
        for j in range(4):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center")
    fig.tight_layout(); fig.savefig(Path(out) / "04_confusion_matrix.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    values = metrics["f1_by_decision"]
    bars = ax.bar(list(values), list(values.values()), color="#168b80")
    ax.set(ylim=(0, 1.1), ylabel="F1", title="A2 F1 by evidence decision")
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in values.values()])
    fig.tight_layout(); fig.savefig(Path(out) / "05_f1_by_decision.png", dpi=180); plt.close(fig)


def save_comparison_plot(run, split, checkpoint="adapter"):
    base_path = Path(run) / "evaluations" / f"{split}_base_original/metrics.json"
    adapter_path = Path(run) / "evaluations" / f"{split}_adapter_{checkpoint}/metrics.json"
    if not base_path.exists() or not adapter_path.exists():
        return
    baseline, adapter = read(base_path), read(adapter_path)
    for key in ("bundle_fingerprint", "split", "max_new_tokens", "quantization", "compute_dtype"):
        if baseline[key] != adapter[key]:
            raise ValueError("Không so sánh hai cấu hình đánh giá khác nhau: " + key)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = ["status_accuracy", "status_macro_f1", "valid_output_rate", "citation_micro_f1"]
    names = ["Status accuracy", "Status macro F1", "Valid output", "Gold citation F1"]
    fig, ax = plt.subplots(figsize=(9, 4))
    x = list(range(len(keys)))
    ax.bar([v-.18 for v in x], [baseline[k] for k in keys], .36, label="Base model", color="#8996a5")
    ax.bar([v+.18 for v in x], [adapter[k] for k in keys], .36, label="LoRA adapter", color="#168b80")
    ax.set(xticks=x, xticklabels=names, ylim=(0, 1.1), title="Before / after A2 fine-tuning — format, status and citations")
    ax.legend(); fig.tight_layout()
    fig.savefig(adapter_path.parent / "03_before_after.png", dpi=180); plt.close(fig)
