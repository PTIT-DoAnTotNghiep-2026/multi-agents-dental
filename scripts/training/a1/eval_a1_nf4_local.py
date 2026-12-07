"""Fair apples-to-apples benchmark of A1 v4 vs A1 v5 (ep3 & ep2) in the EXACT local
production 4-bit NF4 FP16 runtime (identical to scripts/qwen_worker.py) on RTX 3050 4 GB.
"""
from __future__ import annotations

import os

import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a1_dataset_v5/scripts"))
from train_a1_v5_colab import compute_suite_metrics

TR = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a1_dataset_v5/train_ready")
RUN_DIR = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a1_dataset_v5/runs/colab_a1_v5")
OUT_DIR = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a1_dataset_v5/runs/local_nf4_eval")
OUT_DIR.mkdir(parents=True, exist_ok=True)

V4_ADAPTER = REPO / r"outputs\a1_training\qwen3_17b_v4_20261106_213145_386069\epoch_02\adapter"
V5_EP3_ADAPTER = RUN_DIR / "adapter_epoch_3"
V5_EP2_ADAPTER = RUN_DIR / "adapter_epoch_2"


def load_suite(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text("utf-8").splitlines() if l.strip()]


def main():
    cfg = json.loads((REPO / "config/assistant_local.json").read_text("utf-8"))
    model_dir = REPO / cfg["text_models"]["model_dir"]

    suites = {
        "val59": load_suite(TR / "validation.metadata.jsonl"),
        "test59_v4": load_suite(TR / "test_v4.metadata.jsonl"),
        "test_mt_v5": load_suite(TR / "test_multiturn_v5.metadata.jsonl"),
    }

    dtype = torch.float16
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    print(f"Loading local Qwen3-1.7B NF4 FP16 on {torch.cuda.get_device_name(0)}...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        trust_remote_code=False,
        device_map={"": 0},
        dtype=dtype,
        attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        ),
    )
    base.requires_grad_(False)
    base.gradient_checkpointing_disable()

    model = PeftModel.from_pretrained(base, str(V4_ADAPTER), adapter_name="a1_v4", is_trainable=False, local_files_only=True)
    model.load_adapter(str(V5_EP3_ADAPTER), adapter_name="a1_v5_ep3", is_trainable=False, local_files_only=True)
    model.load_adapter(str(V5_EP2_ADAPTER), adapter_name="a1_v5_ep2", is_trainable=False, local_files_only=True)
    model.eval()
    model.config.use_cache = True

    all_summary = {}
    for label in ("a1_v4", "a1_v5_ep3", "a1_v5_ep2"):
        model.set_adapter(label)
        all_summary[label] = {}
        for sname, rows in suites.items():
            prompts = [
                tokenizer.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                for r in rows
            ]
            indexed = sorted(enumerate(prompts), key=lambda x: len(x[1]))
            raws = [""] * len(prompts)
            bs = 4
            t0 = time.perf_counter()
            for st in range(0, len(indexed), bs):
                batch = indexed[st : st + bs]
                enc = tokenizer([p for _, p in batch], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                plen = enc["input_ids"].shape[1]
                with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
                    out = model.generate(
                        **enc,
                        max_new_tokens=256,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        use_cache=True,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                for j, (oi, _) in enumerate(batch):
                    gen = out[j, plen:]
                    eos = (gen == tokenizer.eos_token_id).nonzero(as_tuple=True)[0]
                    if len(eos) > 0:
                        gen = gen[: int(eos[0])]
                    raws[oi] = tokenizer.decode(gen, skip_special_tokens=True).strip()
                del enc, out
            torch.cuda.empty_cache()
            metrics, preds = compute_suite_metrics(rows, raws)
            metrics["eval_seconds"] = round(time.perf_counter() - t0, 2)
            all_summary[label][sname] = metrics
            (OUT_DIR / f"preds_{label}_nf4_{sname}.json").write_text(
                json.dumps({"metrics": metrics, "predictions": preds}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            print(
                f"  [NF4 {label} | {sname}] ctrl={metrics['control_exact']} | dec={metrics['decision_correct']} | "
                f"sch={metrics['schema_valid']} | f1={metrics['decision_macro_f1']} | {metrics['eval_seconds']}s",
                flush=True,
            )

    (OUT_DIR / "nf4_eval_summary.json").write_text(json.dumps(all_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== LOCAL NF4 PRODUCTION BENCHMARK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
