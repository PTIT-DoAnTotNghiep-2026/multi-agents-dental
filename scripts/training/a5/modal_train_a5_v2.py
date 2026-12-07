"""Modal GPU Training & Evaluation for Agent A5 v2 (Qwen2-VL-2B-Instruct QLoRA).

Trains on data/training/vision_v2/{train,validation,test}.jsonl built from all 3 datasets:
  - OralSDv1 (clinical oral photos, no guessed FDI codes)
  - Gingivitis_Image_Captioning (clean Vietnamese GI annotations)
  - synthetic_prescription_dataset (Run-2 ground truth OCR extracted_text)

Usage:
  # 1. Upload dataset + train + evaluate + pull adapter locally:
  modal run scripts/training/a5/modal_train_a5_v2.py --epochs 2

  # 2. Evaluate an already-trained adapter on Modal:
  modal run scripts/training/a5/modal_train_a5_v2.py --skip-train
"""
from __future__ import annotations

import io
import json
import os
import re
import tarfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import modal

_resolved = Path(__file__).resolve()
ROOT = _resolved.parents[3] if len(_resolved.parents) > 3 else _resolved.parent
DATA_DIR = ROOT / "data" / "training" / "vision_v2"
LOCAL_ADAPTER_OUT = ROOT / "outputs" / "a5_v2_adapter"
REPORT_OUT = ROOT / "data" / "reports" / "a5_v2_modal_eval_report.json"

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
VOL_NAME = "dental-vl-volume"
VOL_DATA_REL = "data_v2"
VOL_ADAPTER_REL = "adapter_v2"
VOL_DATA_DIR = f"/vol/dental_vl/{VOL_DATA_REL}"
VOL_ADAPTER_DIR = f"/vol/dental_vl/{VOL_ADAPTER_REL}"

app = modal.App("dental-a5-v2-qwen2-vl")
dental_volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0",
        "torchvision",
        "transformers>=4.46.0",
        "accelerate>=0.30.0",
        "peft>=0.11.0",
        "bitsandbytes>=0.43.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "pillow>=10.0.0",
        "qwen-vl-utils>=0.0.8",
        "pydantic>=2.7.0",
    )
)


def _extract_bundle_if_needed(bundle_path: str, extract_dir: str) -> None:
    marker = Path(extract_dir) / ".extracted_ok"
    if marker.exists():
        return
    Path(extract_dir).mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle_path, "r:gz") as tar:
        tar.extractall(extract_dir)
    marker.write_text("ok", encoding="utf-8")


@app.function(
    gpu="A100",
    image=image,
    timeout=7200,
    volumes={"/vol/dental_vl": dental_volume},
    secrets=[modal.Secret.from_dotenv()],
)
def train_a5_v2_on_modal(
    num_epochs: int = 2,
    learning_rate: float = 1.5e-4,
    grad_accum_steps: int = 8,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
) -> dict:
    import math
    import random
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration, get_cosine_schedule_with_warmup

    dental_volume.reload()
    work_dir = Path("/tmp/vision_v2")
    _extract_bundle_if_needed(f"{VOL_DATA_DIR}/vision_v2_bundle.tar.gz", str(work_dir))

    train_rows = [json.loads(l) for l in (work_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (work_dir / "validation.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_train_samples > 0:
        train_rows = train_rows[:max_train_samples]
    if max_val_samples > 0:
        val_rows = val_rows[:max_val_samples]

    hf_token = os.environ.get("HF_TOKEN")
    print("=" * 70)
    print(f"🚀 [Modal A100] A5 v2 Qwen2-VL-2B QLoRA Training")
    print(f"📦 Train: {len(train_rows)} | Val: {len(val_rows)} | Epochs: {num_epochs} | GradAccum: {grad_accum_steps}")
    print("=" * 70)

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    min_pixels = 256 * 28 * 28
    max_pixels = 1600 * 1600
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, token=hf_token, min_pixels=min_pixels, max_pixels=max_pixels, trust_remote_code=True
    )
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, token=hf_token, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    total_opt_steps = max(1, (len(train_rows) * num_epochs) // grad_accum_steps)
    warmup_steps = max(1, int(total_opt_steps * 0.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    def _prepare_inputs(row: dict):
        img_path = work_dir / row["image"]
        pil_img = Image.open(img_path).convert("RGB")
        pil_img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        user_text = next(c["text"] for c in row["conversations"][0]["content"] if c["type"] == "text")
        assistant_text = row["conversations"][1]["content"][0]["text"]

        prompt_msgs = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": user_text}]}]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": assistant_text}]}]

        prompt_str = processor.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
        full_str = processor.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
        image_inputs, video_inputs = process_vision_info(full_msgs)

        prompt_ids = processor(text=[prompt_str], images=image_inputs, videos=video_inputs, padding=False, return_tensors="pt")["input_ids"]
        inputs = processor(text=[full_str], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")

        labels = inputs["input_ids"].clone()
        prompt_len = prompt_ids.shape[1]
        labels[:, :prompt_len] = -100
        if processor.tokenizer.pad_token_id is not None:
            labels[labels == processor.tokenizer.pad_token_id] = -100
        return inputs, labels

    t_start = time.perf_counter()
    best_val_loss = float("inf")
    history = []
    rng = random.Random(42)

    for epoch in range(1, num_epochs + 1):
        model.train()
        rng.shuffle(train_rows)
        running_loss = 0.0
        optimizer.zero_grad()

        for idx, row in enumerate(train_rows, 1):
            inputs, labels = _prepare_inputs(row)
            outputs = model(**inputs, labels=labels)
            loss = outputs.loss / grad_accum_steps
            loss.backward()
            running_loss += float(outputs.loss.item())

            if idx % grad_accum_steps == 0 or idx == len(train_rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            if idx % 100 == 0 or idx == len(train_rows):
                avg_so_far = running_loss / idx
                print(f"  [Epoch {epoch}/{num_epochs} | {idx}/{len(train_rows)}] Train Loss: {avg_so_far:.4f}")

        avg_train_loss = round(running_loss / max(1, len(train_rows)), 4)

        # Validation pass
        model.eval()
        val_loss_sum = 0.0
        with torch.inference_mode():
            for row in val_rows:
                inputs, labels = _prepare_inputs(row)
                val_loss_sum += float(model(**inputs, labels=labels).loss.item())
        avg_val_loss = round(val_loss_sum / max(1, len(val_rows)), 4)
        print(f"✅ Epoch {epoch} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        ep_dir = f"{VOL_ADAPTER_DIR}/epoch_{epoch:02d}"
        os.makedirs(ep_dir, exist_ok=True)
        model.save_pretrained(ep_dir)
        processor.save_pretrained(ep_dir)

        is_best = avg_val_loss < best_val_loss
        if is_best:
            best_val_loss = avg_val_loss
            best_dir = f"{VOL_ADAPTER_DIR}/best"
            os.makedirs(best_dir, exist_ok=True)
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            print(f"🏆 Saved new best adapter to {best_dir} (val_loss={best_val_loss:.4f})")

        dental_volume.commit()
        history.append({"epoch": epoch, "train_loss": avg_train_loss, "val_loss": avg_val_loss, "is_best": is_best})

    total_sec = round(time.perf_counter() - t_start, 2)
    return {
        "status": "success",
        "model_id": MODEL_ID,
        "train_samples": len(train_rows),
        "val_samples": len(val_rows),
        "epochs": num_epochs,
        "best_val_loss": best_val_loss,
        "total_time_sec": total_sec,
        "best_adapter_dir": f"{VOL_ADAPTER_DIR}/best",
        "history": history,
    }


@app.function(
    gpu="A100",
    image=image,
    timeout=3600,
    volumes={"/vol/dental_vl": dental_volume},
    secrets=[modal.Secret.from_dotenv()],
)
def evaluate_a5_v2_on_modal(max_test_samples: int = 0) -> dict:
    import torch
    from PIL import Image
    from peft import PeftModel
    from pydantic import BaseModel, ConfigDict
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration
    from typing import Literal

    class StrictModel(BaseModel):
        model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    class Pathology(StrictModel):
        name: str
        location: str
        severity: Literal["mild", "moderate", "severe"]
        visual_evidence: str

    class VisionFindings(StrictModel):
        image_type: Literal["clinical_photo", "panoramic_xray", "periapical_xray", "anatomical_diagram", "other"]
        anatomical_regions: list[str]
        teeth_involved: list[str]
        detected_pathologies: list[Pathology]
        preliminary_impression: str
        clinical_urgency: Literal["low", "medium", "high"] | None = None
        extracted_text: str = ""

    def _parse_json_block(text: str) -> dict:
        s = text.strip()
        if s.startswith("```json"):
            s = s[7:]
        elif s.startswith("```"):
            s = s[3:]
        if s.endswith("```"):
            s = s[:-3]
        s = s.strip()
        start, end = s.find("{"), s.rfind("}")
        if start != -1 and end > start:
            s = s[start : end + 1]
        return json.loads(s)

    def _levenshtein(a: str, b: str) -> int:
        if len(a) < len(b):
            return _levenshtein(b, a)
        if not b:
            return len(a)
        prev = list(range(len(b) + 1))
        for i, ca in enumerate(a):
            curr = [i + 1]
            for j, cb in enumerate(b):
                curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (ca != cb)))
            prev = curr
        return prev[-1]

    def _char_sim(pred: str, gold: str) -> float:
        p, g = re.sub(r"\s+", " ", pred.strip().lower()), re.sub(r"\s+", " ", gold.strip().lower())
        if not g and not p:
            return 1.0
        if not g or not p:
            return 0.0
        return max(0.0, 1.0 - _levenshtein(p, g) / max(len(p), len(g)))

    CLASS_KEYWORDS = {
        "Calculus": ["cao răng", "vôi răng", "calculus"],
        "Caries": ["sâu răng", "caries"],
        "Gingivitis": ["viêm nướu", "viêm lợi", "gingivitis"],
        "Hypodontia": ["khuyết thiếu răng", "mất răng", "thiếu răng", "hypodontia"],
        "Mouth_Ulcers": ["loét niêm mạc", "loét miệng", "ulcer"],
        "Tooth_Discoloration": ["nhiễm màu", "đổi màu", "discoloration"],
    }

    dental_volume.reload()
    work_dir = Path("/tmp/vision_v2")
    _extract_bundle_if_needed(f"{VOL_DATA_DIR}/vision_v2_bundle.tar.gz", str(work_dir))

    test_rows = [json.loads(l) for l in (work_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    if max_test_samples > 0:
        test_rows = test_rows[:max_test_samples]

    best_dir = f"{VOL_ADAPTER_DIR}/best"
    hf_token = os.environ.get("HF_TOKEN")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    processor = AutoProcessor.from_pretrained(best_dir, trust_remote_code=True)
    base_model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_ID, token=hf_token, quantization_config=bnb_config, device_map="auto", trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base_model, best_dir).eval()
    vram_mb = round(torch.cuda.memory_allocated() / (1024 * 1024), 2)

    results = []
    latencies = []
    for idx, row in enumerate(test_rows, 1):
        img_path = work_dir / row["image"]
        pil_img = Image.open(img_path).convert("RGB")
        pil_img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
        user_text = next(c["text"] for c in row["conversations"][0]["content"] if c["type"] == "text")
        gold_json = json.loads(row["conversations"][1]["content"][0]["text"])

        msgs = [{"role": "user", "content": [{"type": "image", "image": pil_img}, {"type": "text", "text": user_text}]}]
        prompt_str = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(msgs)
        inputs = processor(text=[prompt_str], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt").to("cuda")

        t0 = time.perf_counter()
        with torch.inference_mode():
            gen_ids = model.generate(**inputs, max_new_tokens=512, do_sample=False)
        lat_ms = round((time.perf_counter() - t0) * 1000, 2)
        latencies.append(lat_ms)

        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, gen_ids)]
        raw_out = processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0].strip()

        valid_schema = False
        pred_obj = None
        try:
            parsed = _parse_json_block(raw_out)
            pred_obj = VisionFindings.model_validate(parsed).model_dump()
            valid_schema = True
        except Exception:
            pred_obj = None

        rec = {
            "id": row["id"],
            "source": row["source"],
            "label_class": row["label_class"],
            "valid_schema": valid_schema,
            "latency_ms": lat_ms,
        }
        if pred_obj is not None:
            if row["source"] in ("OralSDv1", "Gingivitis_Image_Captioning"):
                cls_name = row["label_class"]
                kws = CLASS_KEYWORDS.get(cls_name, [])
                blob = " ".join(
                    [p["name"] for p in pred_obj["detected_pathologies"]] + [pred_obj["preliminary_impression"]]
                ).lower()
                rec["class_correct"] = any(k in blob for k in kws)
                rec["no_guessed_fdi"] = len(pred_obj["teeth_involved"]) == 0
                ev_blob = " ".join(p["visual_evidence"] for p in pred_obj["detected_pathologies"]).lower()
                rec["clean_vi"] = not any(w in ev_blob for w in ("upper jaw", "lower jaw", "level of gingivitis"))
            elif row["source"] == "synthetic_prescription_dataset":
                pred_txt = pred_obj["extracted_text"].strip()
                gold_txt = gold_json["extracted_text"].strip()
                rec["ocr_non_empty"] = bool(pred_txt)
                rec["ocr_char_sim"] = round(_char_sim(pred_txt, gold_txt), 4)
                pred_lines = {l.strip().lower() for l in pred_txt.splitlines() if l.strip() and l.strip().lower() != "rx"}
                gold_lines = {l.strip().lower() for l in gold_txt.splitlines() if l.strip() and l.strip().lower() != "rx"}
                tp = len(pred_lines & gold_lines)
                rec["ocr_line_f1"] = round((2 * tp / (len(pred_lines) + len(gold_lines))) if (pred_lines or gold_lines) else 1.0, 4)
                rec["ocr_no_hallucinated_pathology"] = len(pred_obj["detected_pathologies"]) == 0

        results.append(rec)
        if idx % 40 == 0 or idx == len(test_rows):
            print(f"  [Eval {idx}/{len(test_rows)}] valid_schema={sum(r['valid_schema'] for r in results)}/{idx}")

    clinical = [r for r in results if r["source"] in ("OralSDv1", "Gingivitis_Image_Captioning")]
    oralsd = [r for r in results if r["source"] == "OralSDv1"]
    ging = [r for r in results if r["source"] == "Gingivitis_Image_Captioning"]
    rx = [r for r in results if r["source"] == "synthetic_prescription_dataset"]
    rx_clear = [r for r in rx if r["label_class"] == "prescription_clear"]
    rx_blur = [r for r in rx if r["label_class"] == "prescription_blur"]

    def _rate(items: list[dict], key: str) -> float:
        vals = [r[key] for r in items if key in r]
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    lat_sorted = sorted(latencies)
    summary = {
        "test_total": len(results),
        "vram_mb": vram_mb,
        "mean_latency_ms": round(sum(latencies) / max(1, len(latencies)), 2),
        "p95_latency_ms": lat_sorted[int(0.95 * (len(lat_sorted) - 1))] if lat_sorted else 0.0,
        "overall_json_valid_rate": _rate(results, "valid_schema"),
        "clinical": {
            "count": len(clinical),
            "json_valid_rate": _rate(clinical, "valid_schema"),
            "class_accuracy": _rate(clinical, "class_correct"),
            "oralsd_no_guessed_fdi_rate": _rate(oralsd, "no_guessed_fdi"),
            "gingivitis_clean_vi_rate": _rate(ging, "clean_vi"),
        },
        "prescription_ocr": {
            "count": len(rx),
            "json_valid_rate": _rate(rx, "valid_schema"),
            "ocr_non_empty_rate": _rate(rx, "ocr_non_empty"),
            "ocr_char_similarity": _rate(rx, "ocr_char_sim"),
            "ocr_line_f1": _rate(rx, "ocr_line_f1"),
            "ocr_clear_char_similarity": _rate(rx_clear, "ocr_char_sim"),
            "ocr_blur_char_similarity": _rate(rx_blur, "ocr_char_sim"),
            "no_hallucinated_pathology_rate": _rate(rx, "ocr_no_hallucinated_pathology"),
        },
    }
    return {"summary": summary, "per_sample": results}


def _build_and_upload_bundle() -> None:
    bundle_path = DATA_DIR / "vision_v2_bundle.tar.gz"
    needed_images = set()
    for split in ("train", "validation", "test"):
        for line in (DATA_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                needed_images.add(json.loads(line)["image"])

    print(f"📦 Packing {len(needed_images)} images + 3 JSONL splits into {bundle_path}...")
    with tarfile.open(bundle_path, "w:gz") as tar:
        for split in ("train", "validation", "test"):
            tar.add(DATA_DIR / f"{split}.jsonl", arcname=f"{split}.jsonl")
        for rel_img in sorted(needed_images):
            tar.add(ROOT / rel_img, arcname=rel_img)

    size_mb = round(bundle_path.stat().st_size / (1024 * 1024), 2)
    print(f"☁️ Uploading {bundle_path.name} ({size_mb} MB) to Modal Volume '{VOL_NAME}'...")
    with dental_volume.batch_upload(force=True) as batch:
        batch.put_file(str(bundle_path), f"{VOL_DATA_REL}/vision_v2_bundle.tar.gz")
    print("✅ Upload complete.")


@app.local_entrypoint()
def main(
    epochs: int = 2,
    lr: float = 1.5e-4,
    grad_accum: int = 8,
    skip_train: bool = False,
    skip_upload: bool = False,
    max_train_samples: int = 0,
    max_val_samples: int = 0,
    max_test_samples: int = 0,
):
    if not skip_train:
        if not skip_upload:
            _build_and_upload_bundle()
        train_res = train_a5_v2_on_modal.remote(
            num_epochs=epochs,
            learning_rate=lr,
            grad_accum_steps=grad_accum,
            max_train_samples=max_train_samples,
            max_val_samples=max_val_samples,
        )
        print("🎉 Training summary:", json.dumps(train_res, ensure_ascii=False, indent=2))
    else:
        train_res = {"status": "skipped"}

    eval_res = evaluate_a5_v2_on_modal.remote(max_test_samples=max_test_samples)
    print("📊 Evaluation summary:", json.dumps(eval_res["summary"], ensure_ascii=False, indent=2))

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(
        json.dumps({"training": train_res, "evaluation": eval_res["summary"], "samples": eval_res["per_sample"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"💾 Saved evaluation report to {REPORT_OUT}")

    # Download best adapter locally (all files in best/)
    LOCAL_ADAPTER_OUT.mkdir(parents=True, exist_ok=True)
    for entry in dental_volume.listdir(f"{VOL_ADAPTER_REL}/best"):
        remote_p = entry.path
        fname = Path(remote_p).name
        data = b"".join(dental_volume.read_file(remote_p))
        (LOCAL_ADAPTER_OUT / fname).write_bytes(data)
    print(f"📥 Synced best adapter files to {LOCAL_ADAPTER_OUT}")
