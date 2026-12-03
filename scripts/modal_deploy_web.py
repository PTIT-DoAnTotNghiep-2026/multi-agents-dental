"""Serverless Web + API deployment of the best Dental Multi-Agent pipeline on Modal NVIDIA A100-40GB.

Stack deployed (latest verified adapters & corpora):
  - A1: Qwen/Qwen3-1.7B NF4 + qwen3_17b_v5_qlora_modal (epoch_03)
  - A2: Qwen/Qwen3-4B BF16 vLLM multi-LoRA + a2_qwen3_4b_v4_modal (epoch_3, a2_thinking_v2)
  - A3: Qwen/Qwen3-4B BF16 vLLM multi-LoRA + a3_qwen3_4b_v5_colab (a3_thinking_v5_vi, BYT v2 + PubMed live)
  - A4: Qwen/Qwen3-4B BF16 vLLM multi-LoRA + a4_qwen3_4b_v2_colab (a4_synthesis_v2 + single-source bypass)
  - A5: Qwen/Qwen2-VL-2B-Instruct NF4 + adapters/a5_qwen2_vl_2b (lazy GPU load + base OCR fallback)
  - RAG: internal_v4 (Parent-Child, 3000 tok) + public_byt_v2 (Parent-Child, 3000 tok)
         + intfloat/multilingual-e5-small + BAAI/bge-reranker-v2-m3 (CUDA) + NLLB-200-600M (lazy CPU)
  - Scale-to-Zero: min_containers=0, max_containers=1, scaledown_window=120s ($0 when idle).

Deploy command:
  $env:PYTHONIOENCODING = "utf-8"
  $env:MODAL_PROFILE = "extra-account"
  D:\\Project\\DATN\\.venv-modal\\Scripts\\modal.exe deploy D:\\Project\\DATN\\Multi-Agent-System-Using-Dental-Data-main\\scripts\\modal_deploy_web.py
"""
import base64
import binascii
from contextlib import nullcontext
import hashlib
import inspect
from io import BytesIO
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal

REPO = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main")

app = modal.App("dental-assistant-a100-web")
hf_vol = modal.Volume.from_name("dental-a2-v2-bench", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm==0.11.0",
        "transformers==4.57.6",
        "huggingface-hub==0.36.2",
        "bitsandbytes>=0.45.0",
        "peft==0.18.1",
        "langchain-core",
        "langgraph",
        "sentence-transformers",
        "rank-bm25",
        "pydantic-settings",
        "python-dotenv",
        "httpx",
        "fastapi[standard]>=0.115.0",
    )
    .env({
        "HF_HOME": "/vol/hf_cache",
        "TOKENIZERS_PARALLELISM": "false",
        "DENTAL_RAG_DEVICE": "cuda",
        "VLLM_LOGGING_LEVEL": "WARNING",
    })
    .add_local_dir(str(REPO / "src"), "/opt/dental/src", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(str(REPO / "config/assistant_local.json"), "/opt/dental/config/assistant_local.json")
    .add_local_file(str(REPO / "config/dental_search_terms.json"), "/opt/dental/config/dental_search_terms.json")
    .add_local_file(str(REPO / "data/cache/pubmed_en2vi_cache.json"), "/opt/dental/data/cache/pubmed_en2vi_cache.json")
    .add_local_dir(str(REPO / "data/vectorstore/e5_small_internal_v4"), "/opt/dental/data/vectorstore/e5_small_internal_v4")
    .add_local_dir(str(REPO / "data/vectorstore/e5_small_public_byt_v2"), "/opt/dental/data/vectorstore/e5_small_public_byt_v2")
    .add_local_file(str(REPO / "data/processed/internal_v4/corpus/chunks.jsonl"), "/opt/dental/data/processed/internal_v4/corpus/chunks.jsonl")
    .add_local_file(str(REPO / "data/processed/internal_v4/corpus/documents.jsonl"), "/opt/dental/data/processed/internal_v4/corpus/documents.jsonl")
    .add_local_file(str(REPO / "data/processed/internal_v4/corpus/parents.jsonl"), "/opt/dental/data/processed/internal_v4/corpus/parents.jsonl")
    .add_local_file(str(REPO / "data/processed/public_byt_v2/corpus/chunks.jsonl"), "/opt/dental/data/processed/public_byt_v2/corpus/chunks.jsonl")
    .add_local_file(str(REPO / "data/processed/public_byt_v2/corpus/byt_documents.jsonl"), "/opt/dental/data/processed/public_byt_v2/corpus/byt_documents.jsonl")
    .add_local_file(str(REPO / "data/processed/public_byt_v2/corpus/parents.jsonl"), "/opt/dental/data/processed/public_byt_v2/corpus/parents.jsonl")
    .add_local_dir(
        str(REPO / "adapters/a1_qwen3_17b_v5/epoch_03/adapter"),
        "/opt/dental/adapters/a1_qwen3_17b_v5/epoch_03/adapter",
    )
    .add_local_dir(
        str(REPO / "adapters/a2_qwen3_4b_v4/adapter"),
        "/opt/dental/adapters/a2_qwen3_4b_v4/adapter",
    )
    .add_local_dir(
        str(REPO / "adapters/a3_qwen3_4b_v5/adapter"),
        "/opt/dental/adapters/a3_qwen3_4b_v5/adapter",
    )
    .add_local_dir(
        str(REPO / "adapters/a4_qwen3_4b_v2/adapter"),
        "/opt/dental/adapters/a4_qwen3_4b_v2/adapter",
    )
    .add_local_dir(
        str(REPO / "adapters/a5_qwen2_vl_2b"),
        "/opt/dental/adapters/a5_qwen2_vl_2b",
    )
)

STAGES = {
    "a1_plan": "A1 tiếp nhận & phân luồng câu hỏi",
    "a1_validate": "Đang truy xuất tài liệu nội bộ & công khai",
    "a5_extract": "A5 đã đọc ảnh, chuyển về A1 xử lý",
    "a2_retrieve": "A2 & A3 đang phân tích bằng chứng",
    "a2_answer": "A2 đang trả lời từ kho nội bộ",
    "a2_a3_parallel": "A2 & A3 đang chạy song song trên GPU A100-40GB",
    "a3_supplement": "A3 đang bổ sung từ nguồn công khai",
    "a2_a3": "A4 đang tổng hợp câu trả lời",
    "a4_synthesize": "Hoàn tất",
}


def _save_upload(payload: Any, key: str) -> Path:
    from PIL import Image, ImageOps

    if not isinstance(payload, dict) or not isinstance(payload.get("data"), str):
        raise ValueError("Dữ liệu ảnh không hợp lệ")
    try:
        data = base64.b64decode(payload["data"], validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Mã hóa ảnh không hợp lệ") from exc
    if not 0 < len(data) <= 6 * 1024**2:
        raise ValueError("Ảnh cần nhỏ hơn 6 MB")
    try:
        with Image.open(BytesIO(data)) as source:
            if source.format not in ("JPEG", "PNG", "WEBP") or source.width * source.height > 20_000_000:
                raise ValueError("Chỉ nhận ảnh JPG, PNG, WEBP, tối đa 20 triệu điểm ảnh")
            image = ImageOps.exif_transpose(source).convert("RGB")
            image.thumbnail((1600, 1600))
    except (OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Không đọc được ảnh") from exc
    folder = Path("/tmp/web_uploads")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.png"
    image.save(path)
    return path


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _wait_for_vllm(base_url: str, proc: subprocess.Popen, timeout_s: int = 240) -> None:
    import httpx

    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            tail = ""
            if Path("/tmp/vllm_server.log").is_file():
                tail = Path("/tmp/vllm_server.log").read_text("utf-8", errors="ignore")[-2000:]
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            r = httpx.get(f"{base_url}/v1/models", timeout=3.0)
            if r.status_code == 200:
                models = [m["id"] for m in r.json().get("data", [])]
                print(f"[Modal L4] vLLM READY! Models/LoRAs: {models}", flush=True)
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError("Timed out waiting for vLLM server on L4")


@app.cls(
    image=image,
    gpu="A100-40GB",
    cpu=4,
    memory=32768,
    volumes={"/vol": hf_vol},
    secrets=[modal.Secret.from_dotenv(str(REPO))],
    min_containers=0,
    max_containers=1,
    scaledown_window=120,
    timeout=600,
    startup_timeout=360,
)
@modal.concurrent(max_inputs=32)
class DentalWebServer:
    @modal.enter()
    def startup(self) -> None:
        self.proj = Path("/opt/dental")
        os.chdir(str(self.proj))
        if str(self.proj) not in sys.path:
            sys.path.insert(0, str(self.proj))

        self.lock = threading.RLock()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dental-a100")
        self.sessions: dict[str, dict[str, Any]] = {}
        self.jobs: dict[str, dict[str, Any]] = {}
        self.vllm_proc: subprocess.Popen | None = None
        self.vllm_log = None
        self.http_client = None
        self.backend = None
        self.graph = None
        self.identity: dict[str, Any] | None = None
        self.status = "loading"
        self.warmup_stage = "Đang khởi động GPU A100-40GB..."
        self.error: str | None = None
        self.boot_started = time.perf_counter()
        self.executor.submit(self._warmup)

    def _set_stage(self, stage: str) -> None:
        with self.lock:
            self.warmup_stage = stage
        print(f"[Modal L4] {stage}", flush=True)

    def _warmup(self) -> None:
        try:
            self._warmup_impl()
            with self.lock:
                self.status = "ready"
                self.warmup_stage = "Model sẵn sàng"
        except Exception as exc:
            import traceback
            tb = traceback.format_exc()
            print(f"[Modal L4] WARMUP ERROR:\n{tb}", flush=True)
            with self.lock:
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
                self.warmup_stage = "Lỗi khởi động"

    def _warmup_impl(self) -> None:
        import httpx
        import torch
        from dotenv import load_dotenv
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        load_dotenv(self.proj / ".env", override=False)
        t0 = time.perf_counter()
        gpu_name = torch.cuda.get_device_name(0)
        vram_gib = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        self._set_stage(f"Đang kiểm tra cache model trên {gpu_name} ({vram_gib} GiB)...")

        # 1. Ensure RAG + NLLB models are cached in /vol and symlinked into /opt/dental/data/models
        snapshot_download("intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3")

        rr_repo, rr_rev = "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
        rr_vol = Path("/vol/rag_models/bge_reranker_v2_m3")
        if not (rr_vol / "download_manifest.json").exists():
            rr_vol.mkdir(parents=True, exist_ok=True)
            snapshot_download(rr_repo, revision=rr_rev, local_dir=str(rr_vol))
            hashes = {f.name: _sha256_file(f) for f in sorted(rr_vol.iterdir()) if f.is_file() and f.name != "download_manifest.json"}
            (rr_vol / "download_manifest.json").write_text(json.dumps({"repo": rr_repo, "revision": rr_rev, "sha256": hashes}, indent=2), encoding="utf-8")
            hf_vol.commit()
        rr_link = self.proj / "data/models" / rr_repo.replace("/", "--") / rr_rev
        rr_link.parent.mkdir(parents=True, exist_ok=True)
        if not rr_link.exists():
            rr_link.symlink_to(rr_vol)

        nllb_repo, nllb_rev = "facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
        nllb_vol = Path("/vol/rag_models/nllb_200_600m")
        if not (nllb_vol / "download_manifest.json").exists():
            nllb_vol.mkdir(parents=True, exist_ok=True)
            if not (nllb_vol / "config.json").exists():
                snapshot_download(nllb_repo, revision=nllb_rev, local_dir=str(nllb_vol))
            hashes = {f.name: _sha256_file(f) for f in sorted(nllb_vol.iterdir()) if f.is_file() and f.name != "download_manifest.json"}
            (nllb_vol / "download_manifest.json").write_text(json.dumps({"repo": nllb_repo, "revision": nllb_rev, "sha256": hashes}, indent=2), encoding="utf-8")
            hf_vol.commit()
        nllb_link = self.proj / "data/models" / nllb_repo.replace("/", "--") / nllb_rev
        nllb_link.parent.mkdir(parents=True, exist_ok=True)
        if not nllb_link.exists():
            nllb_link.symlink_to(nllb_vol)

        # 2. Prepare sanitized LoRA dirs and start vLLM multi-LoRA server (Qwen3-4B BF16 + a2/a3/a4)
        self._set_stage("Đang khởi động vLLM Qwen3-4B multi-LoRA (A2/A3/A4)...")
        vllm_lora_root = Path("/tmp/vllm_loras")
        vllm_lora_root.mkdir(parents=True, exist_ok=True)
        lora_srcs = {
            "a2": self.proj / "adapters/a2_qwen3_4b_v4/adapter",
            "a3": self.proj / "adapters/a3_qwen3_4b_v5/adapter",
            "a4": self.proj / "adapters/a4_qwen3_4b_v2/adapter",
        }
        lora_args = []
        for name, src_dir in lora_srcs.items():
            dst = vllm_lora_root / name
            dst.mkdir(parents=True, exist_ok=True)
            for f in src_dir.iterdir():
                if not f.is_file():
                    continue
                if f.name == "adapter_config.json":
                    cfg_d = json.loads(f.read_text("utf-8"))
                    for bad_k in ("kasa_config", "lora_ga_config", "monteclora_config", "use_bdlora", "velora_config"):
                        cfg_d.pop(bad_k, None)
                    (dst / f.name).write_text(json.dumps(cfg_d, indent=2), encoding="utf-8")
                else:
                    target_link = dst / f.name
                    if not target_link.exists():
                        target_link.symlink_to(f)
            lora_args.append(f"{name}={dst}")

        self.vllm_max_model_len = 8192
        vllm_cmd = [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model", "Qwen/Qwen3-4B",
            "--revision", "1cfa9a7208912126459214e8b04321603b3df60c",
            "--dtype", "bfloat16",
            "--max-model-len", str(self.vllm_max_model_len),
            "--generation-config", "vllm",
            "--no-enable-prefix-caching",
            "--gpu-memory-utilization", "0.60",
            "--max-num-seqs", "1",
            "--enable-lora",
            "--max-loras", "3",
            "--max-lora-rank", "32",
            "--lora-modules", *lora_args,
            "--host", "127.0.0.1",
            "--port", "8000",
        ]
        self.vllm_log = open("/tmp/vllm_server.log", "w", encoding="utf-8")
        self.vllm_proc = subprocess.Popen(vllm_cmd, stdout=self.vllm_log, stderr=subprocess.STDOUT)
        _wait_for_vllm("http://127.0.0.1:8000", self.vllm_proc, timeout_s=240)

        # 3. Load A1 (Qwen3-1.7B NF4 + v5 QLoRA adapter)
        self._set_stage("Đang nạp A1 Qwen3-1.7B NF4 + kho RAG...")
        a1_repo, a1_rev = "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
        tok17 = AutoTokenizer.from_pretrained(a1_repo, revision=a1_rev)
        if tok17.pad_token_id is None:
            tok17.pad_token_id = tok17.eos_token_id
        base17 = AutoModelForCausalLM.from_pretrained(
            a1_repo, revision=a1_rev, device_map={"": 0}, dtype=torch.bfloat16, attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16
            ),
        )
        m17 = PeftModel.from_pretrained(
            base17, str(self.proj / "adapters/a1_qwen3_17b_v5/epoch_03/adapter"),
            adapter_name="a1", is_trainable=False,
        ).eval()
        m17.config.use_cache = True
        a1_lock = threading.Lock()

        a1_max_in = int(json.loads((self.proj / "config/assistant_local.json").read_text("utf-8")).get("text_models", {}).get("max_input_tokens", 4096))

        class _A1Runner:
            def plan(self, a1_context: dict) -> dict:
                from src.data.a1_dataset import A1Input, SYSTEM_PROMPT

                t_a1 = time.perf_counter()
                ctx = A1Input.model_validate(a1_context).model_dump()
                while True:
                    msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
                    ]
                    pt = tok17.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    enc = tok17(pt, return_tensors="pt", add_special_tokens=False)
                    plen = int(enc["input_ids"].shape[1])
                    if plen <= a1_max_in:
                        break
                    if ctx.get("history"):
                        ctx["history"] = ctx["history"][2:] if len(ctx["history"]) >= 2 else []
                        continue
                    raise ValueError(f"A1_INPUT_TOO_LONG: {plen} > {a1_max_in}")
                with a1_lock:
                    enc = enc.to("cuda")
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        out = m17.generate(
                            **enc, max_new_tokens=256, do_sample=False, temperature=None, top_p=None, top_k=None,
                            use_cache=True, eos_token_id=tok17.eos_token_id, pad_token_id=tok17.pad_token_id,
                        )
                    gen = out[0, plen:]
                    eos = (gen == tok17.eos_token_id).nonzero(as_tuple=True)[0]
                    limit_reached = len(eos) == 0 and len(gen) >= 256
                    if len(eos) > 0:
                        gen = gen[: int(eos[0])]
                    raw = tok17.decode(gen, skip_special_tokens=True).strip()
                dt = round(time.perf_counter() - t_a1, 2)
                return {
                    "raw_output": raw,
                    "limit_reached": bool(limit_reached),
                    "meta": {"prompt_tokens": int(plen), "gen_tokens": int(len(gen)), "seconds": dt},
                }

        # 4. Build vLLM multi-LoRA clients for A2 / A3 / A4
        self.http_client = httpx.Client(base_url="http://127.0.0.1:8000", timeout=180.0, limits=httpx.Limits(max_connections=16))
        tok4 = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")
        max_len = self.vllm_max_model_len
        http_client = self.http_client

        def make_vllm_4b(role: str, max_tokens_budget: int = 2048):
            model_name = role.lower()

            class _VLLMChat:
                _llm_type = "vllm_multi_lora"
                identity = {"model": "Qwen/Qwen3-4B", "engine": "modal_a100_40gb_vllm_multi_lora", "adapter": model_name}

                def invoke(self, lc_messages):
                    t_c = time.perf_counter()
                    msgs = []
                    for m in lc_messages:
                        mt = getattr(m, "type", "user")
                        r = "system" if mt == "system" else ("assistant" if mt == "ai" else "user")
                        msgs.append({"role": r, "content": m.content})
                    prompt_toks = len(tok4.apply_chat_template(
                        msgs, tokenize=True, add_generation_prompt=True, enable_thinking=True
                    ))
                    avail_tokens = max_len - prompt_toks - 64
                    if avail_tokens < 128:
                        raise ValueError(f"{role}_INPUT_TOO_LONG: prompt {prompt_toks} vượt cửa sổ {max_len}")
                    safe_max_tokens = min(max_tokens_budget, avail_tokens)
                    payload = {
                        "model": model_name,
                        "messages": msgs,
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "seed": 42,
                        "max_tokens": safe_max_tokens,
                        "chat_template_kwargs": {"enable_thinking": True},
                    }
                    try:
                        resp = http_client.post("/v1/chat/completions", json=payload)
                        resp.raise_for_status()
                    except httpx.HTTPError as exc:
                        raise RuntimeError(f"vLLM {role} error ({type(exc).__name__}): {exc}") from exc
                    data = resp.json()
                    choice = data["choices"][0]
                    raw = (choice["message"]["content"] or "").strip()
                    if "</think>" in raw and not raw.startswith("<think>"):
                        raw = "<think>\n" + raw
                    finish_reason = choice.get("finish_reason")
                    usage = data.get("usage") or {}
                    comp_tok = int(usage.get("completion_tokens", 0))
                    dt = round(time.perf_counter() - t_c, 2)
                    tps = round(comp_tok / max(dt, 0.01), 1)
                    return SimpleNamespace(
                        content=raw,
                        response_metadata={
                            "limit_reached": finish_reason == "length",
                            "gen_tokens": comp_tok,
                            "seconds": dt,
                            "tok_per_s": tps,
                        },
                    )

            return _VLLMChat()

        # 5. Build active knowledge pipeline (Parent-Child v4 + BYT v2 + PubMed live; sequential A2->A3 for deterministic outputs)
        cfg = json.loads((self.proj / "config/assistant_local.json").read_text("utf-8"))
        k = dict(cfg["knowledge"])
        k["parallel_a2_a3"] = False

        tmp_cache = Path("/tmp/pubmed_en2vi_cache.json")
        src_cache = self.proj / "data/cache/pubmed_en2vi_cache.json"
        if src_cache.is_file() and not tmp_cache.exists():
            shutil.copy2(src_cache, tmp_cache)
        if isinstance(k.get("pubmed_translation"), dict):
            k["pubmed_translation"] = {**k["pubmed_translation"], "cache_path": str(tmp_cache)}

        spec_4b = cfg["a2_a3_4b"]
        gen_budgets = spec_4b.get("generation_tokens") or {}
        a2_llm = make_vllm_4b("A2", max(2048, int(gen_budgets.get("A2", 2048))))
        a3_llm = make_vllm_4b("A3", max(2048, int(gen_budgets.get("A3", 1792))))
        a4_llm = make_vllm_4b("A4", max(3072, int(gen_budgets.get("A4", 3072))))

        from src.agents.supplement_synthesis import SupplementSynthesisAgent
        from src.graph.assistant_pipeline import create_assistant_pipeline
        from src.graph.assistant_runtime import LazyKnowledgeBackend
        from src.graph.runtime import load_runtime

        def loader(paths, candidate_k, provider):
            return load_runtime(
                paths,
                candidate_k,
                provider,
                draft_llm=a2_llm,
                workflow="internal_answer_v1",
                supplementation_llm=a3_llm,
                open_config=k,
                a2_protocol=spec_4b["a2_protocol"],
                a3_protocol=spec_4b["a3_protocol"],
            )

        self.backend = LazyKnowledgeBackend(
            self.proj / k["index_dir"],
            self.proj / k["internal_index"],
            self.proj / k["public_index"],
            k.get("candidate_k", 30),
            loader=loader,
            internal_only=False,
            use_routing_hint=bool(k.get("use_a1_resolved_request", False)),
        )
        self.backend.warmup()

        # 6. Lazy A5 Vision client (Qwen2-VL-2B-Instruct NF4 + dental_qwen2_vl_adapter)
        vision_spec = cfg.get("vision") or {}
        v_repo = vision_spec.get("base_model", "Qwen/Qwen2-VL-2B-Instruct")
        v_rev = vision_spec.get("revision", "895c3a49bc3fa70a340399125c650a463535e71c")
        v_adapter_src = self.proj / vision_spec.get("adapter_dir", "adapters/a5_qwen2_vl_2b")
        v_max_new = int(vision_spec.get("max_new_tokens", 768))
        v_max_in = int(vision_spec.get("max_input_tokens", 4096))

        class _VisionA5Client:
            def __init__(self) -> None:
                self._lock = threading.Lock()
                self._model = None
                self._tokenizer = None
                self._processor = None

            def _ensure_loaded(self) -> None:
                if self._model is not None:
                    return
                from peft import LoraConfig, PeftModel
                from transformers import (
                    AutoTokenizer,
                    BitsAndBytesConfig,
                    Qwen2VLForConditionalGeneration,
                    Qwen2VLImageProcessor,
                    Qwen2VLProcessor,
                    Qwen2VLVideoProcessor,
                )

                t_v = time.perf_counter()
                print(f"[Modal A100-40GB] Lazy-loading A5 {v_repo} (NF4 + dental_qwen2_vl_adapter)...", flush=True)
                hf_cache_marker = Path(f"/vol/hf_cache/hub/models--{v_repo.replace('/', '--')}/snapshots/{v_rev}")
                needs_commit = not hf_cache_marker.exists()
                local_base = snapshot_download(v_repo, revision=v_rev)
                if needs_commit:
                    hf_vol.commit()

                # Sanitize adapter_config.json (peft 0.21 -> peft 0.18) into /tmp/a5_adapter
                sanitized_dir = Path("/tmp/a5_adapter")
                sanitized_dir.mkdir(parents=True, exist_ok=True)
                allowed_lora_keys = set(inspect.signature(LoraConfig.__init__).parameters) | {
                    "peft_type", "base_model_name_or_path", "task_type", "inference_mode", "revision",
                }
                for f in v_adapter_src.iterdir():
                    if not f.is_file():
                        continue
                    dst_f = sanitized_dir / f.name
                    if f.name == "adapter_config.json":
                        raw_cfg = json.loads(f.read_text("utf-8"))
                        clean_cfg = {k_c: v_c for k_c, v_c in raw_cfg.items() if k_c in allowed_lora_keys}
                        dst_f.write_text(json.dumps(clean_cfg, indent=2), encoding="utf-8")
                    elif not dst_f.exists():
                        dst_f.symlink_to(f)

                tok_v = AutoTokenizer.from_pretrained(str(v_adapter_src), local_files_only=True, extra_special_tokens={})
                if tok_v.pad_token_id is None:
                    tok_v.pad_token_id = tok_v.eos_token_id
                proc_cfg = json.loads((v_adapter_src / "processor_config.json").read_text("utf-8"))
                img_proc = Qwen2VLImageProcessor.from_dict(proc_cfg["image_processor"])
                vid_proc = Qwen2VLVideoProcessor.from_dict(proc_cfg["video_processor"])
                proc_v = Qwen2VLProcessor(
                    image_processor=img_proc,
                    tokenizer=tok_v,
                    video_processor=vid_proc,
                    chat_template=(v_adapter_src / "chat_template.jinja").read_text("utf-8"),
                )
                q_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                base_v = Qwen2VLForConditionalGeneration.from_pretrained(
                    local_base,
                    local_files_only=True,
                    trust_remote_code=False,
                    quantization_config=q_cfg,
                    device_map={"": 0},
                    dtype=torch.bfloat16,
                    attn_implementation="sdpa",
                )
                model_v = PeftModel.from_pretrained(base_v, str(sanitized_dir), local_files_only=True, is_trainable=False).eval()
                from peft import get_peft_model_state_dict
                from safetensors.torch import load_file as _load_sf
                saved_keys = set(_load_sf(str(v_adapter_src / "adapter_model.safetensors")).keys())
                loaded_keys = set(get_peft_model_state_dict(model_v).keys())
                print(f"[Modal A100-40GB] A5 adapter keys matched={saved_keys == loaded_keys} ({len(loaded_keys)}/{len(saved_keys)})", flush=True)
                self._tokenizer = tok_v
                self._processor = proc_v
                self._model = model_v
                print(f"[Modal A100-40GB] A5 Vision READY in {time.perf_counter() - t_v:.1f}s!", flush=True)

            def generate(self, role: str, *, image_path: str, prompt: str, variant: str | None = None) -> dict[str, Any]:
                from PIL import Image, ImageOps

                with self._lock:
                    self._ensure_loaded()
                    with Image.open(image_path) as source:
                        img = ImageOps.exif_transpose(source).convert("RGB")
                        img.thumbnail((768, 768))
                    chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                    text = self._processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                    inputs = self._processor(text=[text], images=[img], return_tensors="pt").to("cuda")
                    in_len = int(inputs["input_ids"].shape[1])
                    if in_len > v_max_in:
                        raise ValueError("A5_INPUT_TOO_LONG: cần rút gọn ngữ cảnh")
                    base_vision = variant == "base"
                    adapter_ctx = self._model.disable_adapter() if base_vision else nullcontext()
                    eos_ids = sorted({t for t in (self._tokenizer.eos_token_id, self._tokenizer.pad_token_id, 151645, 151643) if t is not None})
                    t_g = time.perf_counter()
                    with adapter_ctx, torch.inference_mode():
                        out = self._model.generate(
                            **inputs,
                            max_new_tokens=v_max_new,
                            do_sample=False,
                            temperature=None,
                            top_p=None,
                            top_k=None,
                            eos_token_id=eos_ids,
                            pad_token_id=self._tokenizer.pad_token_id,
                        )
                    gen = out[0, in_len:]
                    raw = self._tokenizer.decode(gen, skip_special_tokens=True).strip()
                    if not raw:
                        raise RuntimeError("A5 trả nội dung rỗng")
                    limit_reached = len(gen) >= v_max_new and int(out[0, -1]) not in eos_ids
                    dt_v = round(time.perf_counter() - t_g, 2)
                    print(
                        f"[Modal A100-40GB] A5 ({'base' if base_vision else 'adapter'}) "
                        f"in={in_len} out={len(gen)} dt={dt_v}s trunc={limit_reached} raw={raw[:200]!r}",
                        flush=True,
                    )
                    return {
                        "role": role,
                        "status": "ok",
                        "raw_output": raw,
                        "identity": {"repo": v_repo, "revision": v_rev, "variant": "base" if base_vision else "finetuned"},
                        "input_tokens": in_len,
                        "output_tokens": int(len(gen)),
                        "generation_seconds": dt_v,
                        "limit_reached": bool(limit_reached),
                    }

        from src.agents.local_vision import analyze_image

        self.vision_client = _VisionA5Client()
        synthesis = SupplementSynthesisAgent(a4_llm, protocol=spec_4b["a4_protocol"])
        self.graph = create_assistant_pipeline(
            _A1Runner(),
            self.backend,
            synthesis_agent=synthesis,
            vision_runner=lambda path, q: analyze_image(self.vision_client, path, q),
        )
        self.identity = {
            "platform": "modal_a100_40gb_serverless",
            "gpu": gpu_name,
            "vram_gib": vram_gib,
            "image_agent": True,
            "agents": {
                "A1": "Qwen/Qwen3-1.7B NF4 + qwen3_17b_v5_qlora_modal",
                "A2": "Qwen/Qwen3-4B BF16 vLLM + a2_qwen3_4b_v4_modal (epoch_3)",
                "A3": "Qwen/Qwen3-4B BF16 vLLM + a3_qwen3_4b_v5_colab",
                "A4": "Qwen/Qwen3-4B BF16 vLLM + a4_qwen3_4b_v2_colab",
                "A5": "Qwen/Qwen2-VL-2B-Instruct NF4 + dental_qwen2_vl_adapter",
            },
            "knowledge": {
                "internal": "internal_v4 (Parent-Child, 3000 tok)",
                "public": "public_byt_v2 (Parent-Child, 3000 tok) + PubMed/EuropePMC live",
            },
        }
        print(f"[Modal A100-40GB] READY in {time.perf_counter() - t0:.1f}s!", flush=True)

    @modal.exit()
    def shutdown(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=False, cancel_futures=True)
        if self.http_client is not None:
            try:
                self.http_client.close()
            except Exception:
                pass
        if self.vllm_proc is not None:
            self.vllm_proc.terminate()
            try:
                self.vllm_proc.wait(timeout=10)
            except Exception:
                self.vllm_proc.kill()
        if self.vllm_log is not None:
            try:
                self.vllm_log.close()
            except Exception:
                pass

    def _run_job(self, job_id: str, message: str, image_path: Path | None = None) -> None:
        with self.lock:
            job = self.jobs[job_id]
            session = self.sessions[job["session_id"]]
            history = list(session["history"])
            job.update(
                status="running",
                stage="A1 tiếp nhận ảnh & phân luồng" if image_path else "A1 tiếp nhận & phân luồng câu hỏi",
                started=time.time(),
            )

        def progress(node: str, status: str | None) -> None:
            with self.lock:
                job["stage"] = STAGES.get(node, node)

        self.backend.progress_callback = progress
        try:
            result: dict[str, Any] = {"input": {"message": message, "history": history}}
            if image_path is not None:
                result["input"]["attachments"] = [
                    {"id": "image_1", "filename": image_path.name, "kind": "document", "readable": True}
                ]
                result["image_paths"] = {"image_1": str(image_path)}
            for event in self.graph.stream(result, stream_mode="updates"):
                for node, update in event.items():
                    result.update(update)
                    progress(node, update.get("status"))
            result["run_at"] = datetime.now(timezone.utc).isoformat()
            result["models"] = self.identity
            result["display_message"] = result.get("message") or "Chưa có câu trả lời. Xem chi tiết kết quả xử lý."
            with self.lock:
                session["turn"] += 1
                turn_no = session["turn"]
                turn_failed = result.get("status") in ("error", "blocked")
                result_status = (
                    result.get("result_status")
                    or (result.get("final_answer") or {}).get("status")
                    or result.get("status")
                )
                if not turn_failed:
                    session["history"] = (
                        history
                        + [
                            {"role": "user", "content": message},
                            {"role": "assistant", "content": result["display_message"]},
                        ]
                    )[-12:]
                job.update(
                    status="failed" if turn_failed else "completed",
                    result_status=result_status,
                    stage="Xử lý chưa hoàn tất" if turn_failed else "Hoàn tất",
                    finished=time.time(),
                    result=result,
                    output=f"modal_a100/{job['session_id'][:8]}/turn_{turn_no:03d}",
                    **({"error": result.get("error") or result["display_message"]} if turn_failed else {}),
                )
        except Exception as exc:
            with self.lock:
                job.update(
                    status="failed",
                    stage="Xử lý chưa hoàn tất",
                    finished=time.time(),
                    error=f"{type(exc).__name__}: {exc}",
                )
        finally:
            self.backend.progress_callback = None
            if image_path is not None:
                try:
                    image_path.unlink(missing_ok=True)
                except Exception:
                    pass

    @modal.asgi_app()
    def web(self):
        from fastapi import FastAPI, HTTPException, Request
        from fastapi.responses import HTMLResponse, JSONResponse, Response

        web_dir = self.proj / "src/web"
        api = FastAPI(title="Dental Multi-Agent (Modal A100-40GB)")

        @api.get("/")
        def index():
            html = (web_dir / "index.html").read_text("utf-8")
            html = (
                html.replace("Qwen3 1.7B · Fine tuned</small></div></div>\r\n    <div class=\"agent\"><span class=\"agent-id\">A2</span><div><strong>Trả lời từ kho nội bộ</strong><small>Qwen3 1.7B · Fine tuned", "Qwen3 1.7B v5 · Fine-tuned</small></div></div>\n    <div class=\"agent\"><span class=\"agent-id\">A2</span><div><strong>Trả lời từ kho nội bộ</strong><small>Qwen3 4B v4 · Parent–Child 3k")
                .replace("Qwen3 1.7B · Fine tuned</small></div></div>\n    <div class=\"agent\"><span class=\"agent-id\">A2</span><div><strong>Trả lời từ kho nội bộ</strong><small>Qwen3 1.7B · Fine tuned", "Qwen3 1.7B v5 · Fine-tuned</small></div></div>\n    <div class=\"agent\"><span class=\"agent-id\">A2</span><div><strong>Trả lời từ kho nội bộ</strong><small>Qwen3 4B v4 · Parent–Child 3k")
                .replace("<strong>Bổ sung từ nguồn công khai</strong><small>Qwen3 1.7B · Fine tuned", "<strong>Bổ sung từ nguồn công khai</strong><small>Qwen3 4B v5 · BYT v2 + PubMed")
                .replace("<strong>Tổng hợp câu trả lời</strong><small>Qwen2.5 1.5B · Fine tuned", "<strong>Tổng hợp câu trả lời</strong><small>Qwen3 4B v2 · Synthesis")
                .replace("Chạy trên máy của bạn", "Modal GPU A100-40GB · Scale-to-Zero (tự ngủ sau 2p)")
                .replace("A5 đọc ảnh thành chữ và chuyển lại A1 xử lý.", "A5 đọc ảnh (Qwen2-VL 2B) và chuyển lại A1 xử lý trên GPU A100-40GB.")
            )
            return HTMLResponse(content=html, headers={"Cache-Control": "no-store"})

        @api.get("/app.js")
        def app_js():
            return Response(content=(web_dir / "app.js").read_bytes(), media_type="text/javascript; charset=utf-8", headers={"Cache-Control": "no-store"})

        @api.get("/style.css")
        def style_css():
            return Response(content=(web_dir / "style.css").read_bytes(), media_type="text/css; charset=utf-8", headers={"Cache-Control": "no-store"})

        @api.get("/favicon.ico")
        def favicon():
            return Response(content=b"", media_type="image/x-icon")

        @api.get("/api/status")
        def status():
            with self.lock:
                return {
                    "status": self.status,
                    "stage": self.warmup_stage,
                    "boot_elapsed_s": round(time.perf_counter() - self.boot_started, 1),
                    "error": self.error,
                    "models": self.identity,
                    "active_jobs": sum(j["status"] in ("queued", "running") for j in self.jobs.values()),
                    "image_agent": True,
                    "can_shutdown": True,
                }

        @api.post("/api/shutdown")
        def shutdown_now():
            with self.lock:
                if self.status == "stopped":
                    return {"ok": True, "message": "Container đang tắt."}
                active = sum(j["status"] in ("queued", "running") for j in self.jobs.values())
                if active > 0:
                    return JSONResponse(
                        status_code=409,
                        content={"error": f"Đang có {active} câu hỏi đang xử lý; vui lòng đợi hoàn tất trước khi tắt server."},
                    )
                self.status = "stopped"
                self.warmup_stage = "Đang tắt GPU A100-40GB..."

            def _do_stop() -> None:
                time.sleep(0.6)
                try:
                    modal.experimental.stop_fetching_inputs()
                except Exception as exc:
                    print(f"[Modal A100-40GB] stop_fetching_inputs note: {exc}", flush=True)
                try:
                    self.shutdown()
                except Exception:
                    pass
                print("[Modal A100-40GB] Manual shutdown triggered from Web UI -> exiting.", flush=True)
                os._exit(0)

            threading.Thread(target=_do_stop, daemon=True, name="manual-shutdown").start()
            return {"ok": True, "message": "Đang tắt container GPU A100-40GB về 0 container ($0)."}

        @api.post("/api/session", status_code=201)
        async def new_session(request: Request):
            seed_history: list[dict[str, str]] = []
            raw_body = await request.body()
            if len(raw_body) > 65536:
                return JSONResponse(status_code=400, content={"error": "Lịch sử hội thoại gửi lên quá dài"})
            if raw_body.strip():
                try:
                    payload = json.loads(raw_body)
                except Exception:
                    return JSONResponse(status_code=400, content={"error": "Cần gửi JSON hợp lệ"})
                if not isinstance(payload, dict):
                    return JSONResponse(status_code=400, content={"error": "Cần gửi một JSON object"})
                raw_hist = payload.get("history")
                if raw_hist is not None:
                    if not isinstance(raw_hist, list):
                        return JSONResponse(status_code=400, content={"error": "Lịch sử hội thoại không hợp lệ"})
                    for item in raw_hist[-24:]:
                        if not isinstance(item, dict):
                            continue
                        role = item.get("role")
                        content = item.get("content")
                        if role in ("user", "assistant") and isinstance(content, str) and content.strip():
                            seed_history.append({"role": role, "content": content.strip()[:4000]})
                    seed_history = seed_history[-12:]
            with self.lock:
                if len(self.sessions) >= 100:
                    active = {j["session_id"] for j in self.jobs.values() if j["status"] in ("queued", "running")}
                    old = next((k for k in self.sessions if k not in active), None)
                    if old is None:
                        return JSONResponse(status_code=400, content={"error": "Quá nhiều hội thoại đang xử lý"})
                    del self.sessions[old]
                    self.jobs = {k: j for k, j in self.jobs.items() if j["session_id"] != old}
                sid = uuid.uuid4().hex
                self.sessions[sid] = {"history": seed_history, "turn": len(seed_history) // 2}
                return {"session_id": sid}

        @api.post("/api/chat", status_code=202)
        async def chat(request: Request):
            raw_body = await request.body()
            if not 0 < len(raw_body) <= 65536:
                return JSONResponse(status_code=400, content={"error": "Kích thước yêu cầu không hợp lệ"})
            try:
                payload = json.loads(raw_body)
            except Exception:
                return JSONResponse(status_code=400, content={"error": "Cần gửi JSON hợp lệ"})
            if not isinstance(payload, dict):
                return JSONResponse(status_code=400, content={"error": "Cần gửi một JSON object"})
            sid = payload.get("session_id")
            message = payload.get("message")
            if not isinstance(sid, str) or not sid:
                return JSONResponse(status_code=400, content={"error": "Thiếu mã hội thoại hợp lệ"})
            if not isinstance(message, str) or not message.strip() or len(message) > 2000:
                return JSONResponse(status_code=400, content={"error": "Câu hỏi cần có từ 1 đến 2.000 ký tự"})
            with self.lock:
                if self.status != "ready":
                    return JSONResponse(status_code=400, content={"error": f"Model chưa sẵn sàng ({self.warmup_stage}); đợi thêm vài giây rồi thử lại."})
                if sid not in self.sessions:
                    return JSONResponse(status_code=400, content={"error": "Hội thoại không tồn tại; bấm Hội thoại mới"})
                active = [j for j in self.jobs.values() if j["status"] in ("queued", "running")]
                if any(j["session_id"] == sid for j in active):
                    return JSONResponse(status_code=400, content={"error": "Hội thoại đang xử lý một câu hỏi"})
                if len(active) >= 4:
                    return JSONResponse(status_code=400, content={"error": "Đang có nhiều yêu cầu; vui lòng thử lại sau"})
                finished = [k for k, j in self.jobs.items() if j["status"] in ("completed", "failed")]
                for k_old in finished[:-50]:
                    del self.jobs[k_old]
                jid = uuid.uuid4().hex
                self.jobs[jid] = {
                    "id": jid,
                    "session_id": sid,
                    "status": "queued",
                    "stage": "Đang chờ xử lý",
                    "created": time.time(),
                    "result": None,
                }
                self.executor.submit(self._run_job, jid, message.strip())
                return {"job_id": jid}

        @api.post("/api/vision", status_code=202)
        async def vision(request: Request):
            raw_body = await request.body()
            if not 0 < len(raw_body) <= 9 * 1024**2:
                return JSONResponse(status_code=400, content={"error": "Kích thước dữ liệu ảnh vượt giới hạn"})
            try:
                payload = json.loads(raw_body)
            except Exception:
                return JSONResponse(status_code=400, content={"error": "Cần gửi JSON hợp lệ"})
            if not isinstance(payload, dict) or not isinstance(payload.get("image"), dict):
                return JSONResponse(status_code=400, content={"error": "Cần chọn ảnh hợp lệ"})
            sid = payload.get("session_id")
            if not isinstance(sid, str) or not sid:
                return JSONResponse(status_code=400, content={"error": "Thiếu mã hội thoại hợp lệ"})
            message = payload.get("message") or "Mô tả hình ảnh nha khoa."
            if not isinstance(message, str) or not message.strip() or len(message) > 2000:
                return JSONResponse(status_code=400, content={"error": "Câu hỏi cần có từ 1 đến 2.000 ký tự"})
            with self.lock:
                if self.status != "ready":
                    return JSONResponse(status_code=400, content={"error": f"Model chưa sẵn sàng ({self.warmup_stage}); đợi thêm vài giây rồi thử lại."})
                if sid not in self.sessions:
                    return JSONResponse(status_code=400, content={"error": "Hội thoại không tồn tại; bấm Hội thoại mới"})
                active = [j for j in self.jobs.values() if j["status"] in ("queued", "running")]
                if any(j["session_id"] == sid for j in active):
                    return JSONResponse(status_code=400, content={"error": "Hội thoại đang xử lý một câu hỏi"})
                if len(active) >= 4:
                    return JSONResponse(status_code=400, content={"error": "Đang có nhiều yêu cầu; vui lòng thử lại sau"})
                finished = [k for k, j in self.jobs.items() if j["status"] in ("completed", "failed")]
                for k_old in finished[:-50]:
                    del self.jobs[k_old]
                jid = uuid.uuid4().hex
                try:
                    image_path = _save_upload(payload["image"], jid)
                except ValueError as exc:
                    return JSONResponse(status_code=400, content={"error": str(exc)})
                self.jobs[jid] = {
                    "id": jid,
                    "session_id": sid,
                    "status": "queued",
                    "stage": "Đang chờ xử lý ảnh",
                    "created": time.time(),
                    "result": None,
                }
                self.executor.submit(self._run_job, jid, message.strip(), image_path)
                return {"job_id": jid}

        @api.get("/api/jobs/{job_id}")
        def get_job(job_id: str, session_id: str = ""):
            with self.lock:
                job = self.jobs.get(job_id)
                if job is None or job["session_id"] != session_id:
                    return JSONResponse(status_code=404, content={"error": "Không tìm thấy lượt xử lý"})
                return {
                    **job,
                    "elapsed_seconds": round(job.get("finished", time.time()) - job.get("started", job["created"]), 1),
                }

        return api
