"""Fallback: Train A2 v4 (a2_thinking_v2) on Modal NVIDIA A100-40GB with max GPU utilization
(SDPA + TF32 + Liger-Kernel + LengthBucketBatchSampler) + standalone vLLM val120 eval.
Run with: MODAL_PROFILE=extra-account modal run modal_train_a2_v4_a100.py
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import modal

OUT_BASE = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a2_dataset_v4_parent_child")
TRAIN_JSONL = OUT_BASE / "train_ready/train_a2_v4_thinking.jsonl"
VAL_JSONL = OUT_BASE / "train_ready/val_a2_v4_120.jsonl"
WORKER_SCRIPT = OUT_BASE / "scripts/train_a2_v4_worker.py"
RUN_DIR = OUT_BASE / "runs/a2_v4_train"

app = modal.App("dental-train-a2-v4-a100-40gb")
hf_vol = modal.Volume.from_name("dental-a2-v2-bench", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.8.0",
        "vllm==0.11.0",
        "transformers==4.57.6",
        "huggingface-hub==0.36.2",
        "peft==0.18.1",
        "accelerate>=1.2.0",
        "liger-kernel==0.6.5",
        "bitsandbytes>=0.45.0",
        "sentencepiece",
        "protobuf",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_file(str(TRAIN_JSONL), "/opt/a2_v4/train_a2_v4_thinking.jsonl")
    .add_local_file(str(VAL_JSONL), "/opt/a2_v4/val_a2_v4_120.jsonl")
    .add_local_file(str(WORKER_SCRIPT), "/opt/a2_v4/train_a2_v4_worker.py")
)


@app.function(
    image=image,
    gpu="A100-40GB",
    cpu=8,
    memory=32768,
    timeout=10800,
    volumes={"/vol": hf_vol},
    retries=0,
)
def train_a2_v4_remote() -> dict:
    out_dir = Path("/vol/a2_v4_train_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "/opt/a2_v4/train_a2_v4_worker.py",
        "--train-jsonl", "/opt/a2_v4/train_a2_v4_thinking.jsonl",
        "--val-jsonl", "/opt/a2_v4/val_a2_v4_120.jsonl",
        "--out-dir", str(out_dir),
        "--no-pack",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for ln in proc.stdout:
        print(ln, end="", flush=True)
        if "[epoch_end] Saved" in ln or "[VAL120 " in ln:
            hf_vol.commit()
            print("  [modal] Committed volume checkpoint.", flush=True)
    rc = proc.wait()
    hf_vol.commit()
    if rc != 0:
        raise RuntimeError(f"train_a2_v4_worker exited with code {rc}")

    bundle: dict[str, dict[str, str]] = {"files": {}}
    for rel in (
        "result.json",
        "val120_a2_v4_epoch2_predictions.json",
        "val120_a2_v4_epoch3_predictions.json",
    ):
        p = out_dir / rel
        if p.is_file():
            bundle["files"][rel] = base64.b64encode(p.read_bytes()).decode("ascii")

    for ep in ("adapter_epoch_2", "adapter_epoch_3"):
        d = out_dir / ep
        if d.is_dir():
            for f in sorted(d.iterdir()):
                if f.is_file():
                    bundle["files"][f"{ep}/{f.name}"] = base64.b64encode(f.read_bytes()).decode("ascii")
    return bundle


@app.local_entrypoint()
def main():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    bundle = train_a2_v4_remote.remote()
    for rel, b64 in bundle["files"].items():
        dst = RUN_DIR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(base64.b64decode(b64))
        print(f"SAVED {dst} ({dst.stat().st_size/1e6:.2f} MB)", flush=True)
    print(f"\nALL A2 V4 ARTIFACTS SAVED TO {RUN_DIR}", flush=True)
