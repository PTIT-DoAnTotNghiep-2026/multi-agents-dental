"""Run 30-conversation (98 turns) live E2E evaluation in parallel on Modal NVIDIA A100-80GB.

Uses workspace `lamtanphuoc123` (invoke with MODAL_PROFILE=extra-account):
  - Single vLLM multi-LoRA server (Qwen3-4B BF16 + LoRAs a2, a3, a4, max_num_seqs=24, prefix caching)
  - Shared thread-safe A1 (Qwen3-1.7B NF4 + a1 v5 LoRA), E5-small (CUDA), BGE-reranker (CUDA),
    NLLB query translator, and PubMedViTranslator
  - Per-worker isolated KnowledgeRuntime/graph instances (6 parallel conversations) so there is zero
    shared mutable state (`last_run`, `last_trace`, `turn_llm_calls`) across threads.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import modal

REPO = Path(__file__).resolve().parents[2]
OUT_BASE = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[3] / "outputs"))) / "a1_dataset_v5")
SUITE_SCRIPT = OUT_BASE / "scripts/eval_30conv_suite.py"
LOCAL_OUT = OUT_BASE / "live_e2e_30conv_a100_v4_a2v4.json"

app = modal.App("dental-live-e2e-30conv-a100")
# Reuse existing volume on lamtanphuoc123 (already has /hf_cache)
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
    .add_local_file(str(REPO / ".env"), "/opt/dental/.env")
    .add_local_file(str(SUITE_SCRIPT), "/opt/dental/eval_30conv_suite.py")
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
)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def wait_for_vllm(base_url: str, proc: subprocess.Popen, timeout_s: int = 360) -> None:
    import httpx

    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
        try:
            r = httpx.get(f"{base_url}/v1/models", timeout=3.0)
            if r.status_code == 200:
                models = [m["id"] for m in r.json().get("data", [])]
                print(f"vLLM READY! Loaded models/LoRAs: {models}", flush=True)
                return
        except Exception:
            pass
        time.sleep(2.0)
    raise RuntimeError("Timed out waiting for vLLM server")


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/vol": hf_vol},
    retries=0,
)
def run_a100_30conv(conv_ids: list[str] | None = None, workers: int = 6) -> dict:
    import httpx
    import torch
    from dotenv import load_dotenv
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    proj = Path("/opt/dental")
    os.chdir(str(proj))
    sys.path.insert(0, str(proj))
    load_dotenv(proj / ".env", override=False)

    from eval_30conv_suite import CONVERSATIONS_30, extract_turn_record

    t_boot = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} ({vram_total:.1f} GiB) | workers={workers}", flush=True)

    # 1. Pre-download small RAG/NLLB models to volume & symlink into /opt/dental/data/models
    snapshot_download("intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3")

    rr_repo, rr_rev = "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    rr_vol = Path("/vol/rag_models/bge_reranker_v2_m3")
    if not (rr_vol / "download_manifest.json").exists():
        rr_vol.mkdir(parents=True, exist_ok=True)
        snapshot_download(rr_repo, revision=rr_rev, local_dir=str(rr_vol))
        hashes = {f.name: sha256_file(f) for f in sorted(rr_vol.iterdir()) if f.is_file() and f.name != "download_manifest.json"}
        (rr_vol / "download_manifest.json").write_text(json.dumps({"repo": rr_repo, "revision": rr_rev, "sha256": hashes}, indent=2), encoding="utf-8")
        hf_vol.commit()
    rr_link = proj / "data/models" / rr_repo.replace("/", "--") / rr_rev
    rr_link.parent.mkdir(parents=True, exist_ok=True)
    if not rr_link.exists():
        rr_link.symlink_to(rr_vol)

    nllb_repo, nllb_rev = "facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d"
    nllb_vol = Path("/vol/rag_models/nllb_200_600m")
    if not (nllb_vol / "download_manifest.json").exists():
        nllb_vol.mkdir(parents=True, exist_ok=True)
        if not (nllb_vol / "config.json").exists():
            snapshot_download(nllb_repo, revision=nllb_rev, local_dir=str(nllb_vol))
        hashes = {f.name: sha256_file(f) for f in sorted(nllb_vol.iterdir()) if f.is_file() and f.name != "download_manifest.json"}
        (nllb_vol / "download_manifest.json").write_text(json.dumps({"repo": nllb_repo, "revision": nllb_rev, "sha256": hashes}, indent=2), encoding="utf-8")
        hf_vol.commit()
    nllb_link = proj / "data/models" / nllb_repo.replace("/", "--") / nllb_rev
    nllb_link.parent.mkdir(parents=True, exist_ok=True)
    if not nllb_link.exists():
        nllb_link.symlink_to(nllb_vol)

    # 2. Launch vLLM multi-LoRA server on A100-80GB (massive KV cache + high concurrency)
    lora_args = [
        f"a2={proj / 'adapters/a2_qwen3_4b_v4/adapter'}",
        f"a3={proj / 'adapters/a3_qwen3_4b_v5/adapter'}",
        f"a4={proj / 'adapters/a4_qwen3_4b_v2/adapter'}",
    ]
    vllm_cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", "Qwen/Qwen3-4B",
        "--revision", "1cfa9a7208912126459214e8b04321603b3df60c",
        "--dtype", "bfloat16",
        "--max-model-len", "8192",
        "--enable-prefix-caching",
        "--gpu-memory-utilization", "0.72",
        "--max-num-seqs", "24",
        "--enable-lora",
        "--max-loras", "3",
        "--max-lora-rank", "32",
        "--lora-modules", *lora_args,
        "--host", "127.0.0.1",
        "--port", "8000",
    ]
    print("Starting vLLM multi-LoRA server (Qwen3-4B BF16 + a2/a3/a4, max_num_seqs=24) on A100-80GB...", flush=True)
    vllm_log = open("/tmp/vllm_server.log", "w", encoding="utf-8")
    vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT)

    try:
        wait_for_vllm("http://127.0.0.1:8000", vllm_proc, timeout_s=360)

        # 3. Load A1 (Qwen3-1.7B NF4 + v5 QLoRA adapter) guarded by a1_lock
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
            base17, str(proj / "adapters/a1_qwen3_17b_v5/epoch_03/adapter"),
            adapter_name="a1", is_trainable=False,
        ).eval()
        m17.config.use_cache = True
        a1_lock = threading.Lock()

        class A1Runner:
            def plan(self, a1_context: dict) -> dict:
                from src.data.a1_dataset import A1Input, SYSTEM_PROMPT
                with a1_lock:
                    t0 = time.perf_counter()
                    ctx = A1Input.model_validate(a1_context).model_dump()
                    msgs = [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": json.dumps(ctx, ensure_ascii=False, separators=(",", ":"))},
                    ]
                    pt = tok17.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    enc = tok17(pt, return_tensors="pt", add_special_tokens=False).to("cuda")
                    plen = enc["input_ids"].shape[1]
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                        out = m17.generate(
                            **enc, max_new_tokens=256, do_sample=False, temperature=None, top_p=None, top_k=None,
                            use_cache=True, eos_token_id=tok17.eos_token_id, pad_token_id=tok17.pad_token_id,
                        )
                    gen = out[0, plen:]
                    eos = (gen == tok17.eos_token_id).nonzero(as_tuple=True)[0]
                    if len(eos) > 0:
                        gen = gen[: int(eos[0])]
                    raw = tok17.decode(gen, skip_special_tokens=True).strip()
                    dt = round(time.perf_counter() - t0, 2)
                return {"raw_output": raw, "meta": {"prompt_tokens": int(plen), "gen_tokens": int(len(gen)), "seconds": dt}}

        a1_runner = A1Runner()

        # 4. Shared HTTP client + tokenizer lock for vLLM
        http_client = httpx.Client(
            base_url="http://127.0.0.1:8000",
            timeout=240.0,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )
        tok4 = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B", revision="1cfa9a7208912126459214e8b04321603b3df60c")
        tok4_lock = threading.Lock()
        VLLM_MAX_MODEL_LEN = 8192

        def make_vllm_4b(role: str, max_tokens_budget: int, calls_bucket: list[dict], bucket_lock: threading.Lock):
            model_name = role.lower()

            class _VLLMChat:
                _llm_type = "vllm_multi_lora_a100_bf16"
                identity = {"engine": "vllm_multi_lora_a100_bf16", "role": role, "adapter": model_name}

                def invoke(self, messages):
                    t0 = time.perf_counter()
                    chat_msgs = []
                    for m in messages:
                        r_type = getattr(m, "type", "human")
                        r_str = "system" if r_type == "system" else ("assistant" if r_type == "ai" else "user")
                        chat_msgs.append({"role": r_str, "content": getattr(m, "content", str(m))})
                    with tok4_lock:
                        prompt_str = tok4.apply_chat_template(
                            chat_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=True
                        )
                        prompt_toks = len(tok4.encode(prompt_str, add_special_tokens=False))
                    avail = max(128, VLLM_MAX_MODEL_LEN - prompt_toks - 16)
                    effective_max = min(max_tokens_budget, avail)
                    resp = http_client.post(
                        "/v1/completions",
                        json={
                            "model": model_name,
                            "prompt": prompt_str,
                            "max_tokens": effective_max,
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "stop_token_ids": [tok4.eos_token_id],
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    choice = data["choices"][0]
                    raw = choice.get("text") or ""
                    finish_reason = choice.get("finish_reason")
                    usage = data.get("usage") or {}
                    comp_tok = int(usage.get("completion_tokens", 0))
                    dt = round(time.perf_counter() - t0, 2)
                    tps = round(comp_tok / max(dt, 0.01), 1)
                    meta = {
                        "role": role,
                        "prompt_tokens": int(prompt_toks),
                        "gen_tokens": comp_tok,
                        "seconds": dt,
                        "tok_per_s": tps,
                        "limit_reached": finish_reason == "length",
                    }
                    with bucket_lock:
                        calls_bucket.append(meta)
                    return SimpleNamespace(content=raw, response_metadata=meta)

            return _VLLMChat()

        # 5. Load shared read-only RAG assets ONCE and wrap GPU calls with locks
        cfg = json.loads((proj / "config/assistant_local.json").read_text("utf-8"))
        k = dict(cfg["knowledge"])
        k["parallel_a2_a3"] = True
        if isinstance(k.get("pubmed_translation"), dict):
            bundled_cache = proj / "data/cache/pubmed_en2vi_cache.json"
            tmp_cache = Path("/tmp/pubmed_en2vi_cache.json")
            if bundled_cache.is_file() and not tmp_cache.exists():
                tmp_cache.write_text(bundled_cache.read_text("utf-8"), encoding="utf-8")
            k["pubmed_translation"] = {**k["pubmed_translation"], "cache_path": "/tmp/pubmed_en2vi_cache.json"}
        spec_4b = cfg["a2_a3_4b"]
        gen_budgets = spec_4b.get("generation_tokens", {})

        from src.agents.internal_answer import PROTOCOL as DEFAULT_A2_PROTOCOL
        from src.agents.open_supplement import OpenSupplementAgent
        from src.agents.supplement_synthesis import SupplementSynthesisAgent
        from src.graph.assistant_pipeline import create_assistant_pipeline
        from src.graph.assistant_runtime import LazyKnowledgeBackend
        from src.graph.internal_answer_pipeline import create_internal_answer_pipeline
        from src.graph.runtime import KnowledgeRuntime, index_paths
        from src.rag.hybrid_retriever import HybridRetriever
        from src.rag.internal_hybrid import InternalHybridRetriever
        from src.rag.local_embeddings import LocalE5Embeddings, file_sha256
        from src.rag.open_public import LazyQueryTranslator
        from src.rag.parent_store import ParentStore
        from src.rag.public_retriever import TwoSourcePublicRetriever
        from src.rag.pubmed_live import PubMedLiveSearcher
        from src.rag.pubmed_translator import PubMedViTranslator
        from src.rag.reranked_retriever import RerankedRetriever
        from src.rag.reranker import LocalReranker
        from src.rag.vector_store import DenseVectorRetriever

        raw_encoder = LocalE5Embeddings()
        raw_reranker = LocalReranker()
        e5_lock = threading.Lock()
        rerank_lock = threading.Lock()

        class LockedEncoder:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def encode_inputs(self, inputs):
                with e5_lock:
                    return self._inner.encode_inputs(inputs)

            def embed_query(self, text):
                with e5_lock:
                    return self._inner.embed_query(text)

            def embed_documents(self, texts):
                with e5_lock:
                    return self._inner.embed_documents(texts)

            def token_lengths(self, texts):
                with e5_lock:
                    return self._inner.token_lengths(texts)

        class LockedTokenizer:
            def __init__(self, inner_tok):
                self._tok = inner_tok

            def __call__(self, *args, **kwargs):
                with rerank_lock:
                    return self._tok(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._tok, name)

        class LockedReranker:
            def __init__(self, inner):
                self._inner = inner
                self.tokenizer = LockedTokenizer(inner.tokenizer)

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def rerank(self, query, documents, top_k=5):
                with rerank_lock:
                    return self._inner.rerank(query, documents, top_k=top_k)

        shared_encoder = LockedEncoder(raw_encoder)
        shared_reranker = LockedReranker(raw_reranker)

        paths = index_paths(proj / k["index_dir"], proj / k["internal_index"], proj / k["public_index"], internal_only=False)
        int_dense = DenseVectorRetriever.from_disk(paths["internal"], encoder=shared_encoder)
        int_parent_store = ParentStore.from_directory(paths["internal"]) if k.get("parent_child_retrieval", True) else None
        int_disk = int_dense._disk_index
        int_disk.encoder
        for rel, sha in int_disk.manifest["source_files"].items():
            if file_sha256(proj / rel.replace("\\", "/")) != sha:
                raise ValueError("Internal corpus mismatch: " + rel)

        pub_hybrid = HybridRetriever.from_disk(
            paths["public"], encoder=shared_encoder, candidate_k=k.get("public_candidate_k", 16)
        )
        pub_parent_store = ParentStore.from_directory(paths["public"]) if k.get("parent_child_retrieval", True) else None
        pub_disk = pub_hybrid.dense_retriever._disk_index
        pub_disk.encoder
        for rel, sha in pub_disk.manifest["source_files"].items():
            if file_sha256(proj / rel.replace("\\", "/")) != sha:
                raise ValueError("Public BYT corpus mismatch: " + rel)

        shared_indices = {
            "internal": {"path": str(paths["internal"]), "sha256": {f: file_sha256(paths["internal"] / f) for f in ("manifest.json", "records.jsonl", "vectors.npy")}},
            "public": {"path": str(paths["public"]), "sha256": {f: file_sha256(paths["public"] / f) for f in ("manifest.json", "records.jsonl", "vectors.npy")}},
        }

        shared_query_translator = LazyQueryTranslator(proj / k["query_translation_dir"])
        # Pre-warm NLLB once on boot so parallel workers never stall waiting on model load
        try:
            _ = shared_query_translator("sâu răng ở trẻ em")
        except Exception as exc:
            print(f"WARN NLLB prewarm: {exc}", flush=True)

        trans_cfg = k.get("pubmed_translation") or {}
        shared_pubmed_translator = None
        if trans_cfg.get("enabled", False):
            shared_pubmed_translator = PubMedViTranslator(
                cache_path=Path(trans_cfg["cache_path"]),
                model=trans_cfg.get("model", "gemini-3-8-flash"),
                fallback_model=trans_cfg.get("fallback_model", "gemini-3-8-flash"),
                timeout=float(trans_cfg.get("timeout_seconds", 25.0)),
                rpm_per_key=int(trans_cfg.get("rpm_per_key", 24)),
            )
            shared_pubmed_translator._get_client()

        # Gentle NCBI rate pacing (max ~2.5 req/s across 6 parallel workers to prevent HTTP 429)
        ncbi_lock = threading.Lock()
        ncbi_last = [0.0]

        class PacedPubMedSearcher(PubMedLiveSearcher):
            def search(self, *args, **kwargs):
                with ncbi_lock:
                    gap = 0.42 - (time.monotonic() - ncbi_last[0])
                    if gap > 0:
                        time.sleep(gap)
                    ncbi_last[0] = time.monotonic()
                return super().search(*args, **kwargs)

        print(
            f"BOOT COMPLETE in {time.perf_counter()-t_boot:.1f}s | "
            f"RAG devices: e5={raw_encoder.runtime['device']}, reranker={raw_reranker.device} | "
            f"int_docs={len(int_disk.documents)}, pub_docs={len(pub_disk.documents)}",
            flush=True,
        )

        # 6. Per-conversation isolated worker pipeline factory (zero shared mutable state!)
        def run_one_conversation(c_idx: int, total_c: int, conv: dict) -> dict:
            conv_id = conv["conv_id"]
            calls_bucket: list[dict] = []
            bucket_lock = threading.Lock()

            a2_llm = make_vllm_4b("A2", max(2048, int(gen_budgets.get("A2", 1536))), calls_bucket, bucket_lock)
            a3_llm = make_vllm_4b("A3", max(2048, int(gen_budgets.get("A3", 1792))), calls_bucket, bucket_lock)
            a4_llm = make_vllm_4b("A4", int(gen_budgets.get("A4", 2048)), calls_bucket, bucket_lock)

            int_max_ev_tokens = int(k.get("internal_max_evidence_tokens", k.get("max_evidence_tokens", 3000)))
            pub_max_ev_tokens = int(k.get("max_evidence_tokens", 3000))

            def isolated_loader(_paths, _candidate_k, _provider):
                internal = InternalHybridRetriever(
                    int_dense.documents,
                    int_dense,
                    candidate_k=k.get("candidate_k", 30),
                    reranker=shared_reranker if k.get("internal_rerank", False) else None,
                    rerank_candidates=int(k.get("internal_rerank_candidates", 16)),
                    max_web_articles=k.get("internal_max_web_articles"),
                    use_synonyms=bool(k.get("dental_synonyms", False)),
                    multi_aspect=bool(k.get("multi_aspect_retrieval", False)),
                    parent_store=int_parent_store,
                    max_evidence_tokens=int_max_ev_tokens,
                    min_rerank_logit=k.get("internal_min_rerank_logit"),
                    score_drop_margin=k.get("internal_score_drop_margin"),
                )
                pub_local = RerankedRetriever(
                    pub_hybrid,
                    shared_reranker,
                    candidate_k=k.get("public_candidate_k", 16),
                    use_synonyms=bool(k.get("dental_synonyms", False)),
                    multi_aspect=bool(k.get("multi_aspect_retrieval", False)),
                    parent_store=pub_parent_store,
                    max_evidence_tokens=pub_max_ev_tokens,
                )
                pm_cfg = k.get("pubmed_live") or {}
                searcher = (
                    PacedPubMedSearcher(
                        timeout_seconds=pm_cfg.get("timeout_seconds", 12),
                        max_candidates=pm_cfg.get("max_candidates", 5),
                        query_translator=shared_query_translator,
                        recent_years=pm_cfg.get("recent_years", 10),
                        use_europepmc_fallback=pm_cfg.get("use_europepmc_fallback", True),
                    )
                    if pm_cfg.get("enabled", True)
                    else None
                )
                public = TwoSourcePublicRetriever(
                    pub_local,
                    searcher,
                    min_rerank_logit=k.get("public_min_rerank_logit"),
                    pubmed_min_rerank_logit=pm_cfg.get("min_rerank_logit", -6.0),
                    priority_weight=pm_cfg.get("priority_weight", 0.35),
                )
                supplement = OpenSupplementAgent(
                    public,
                    a3_llm,
                    local_first=True,
                    protocol=spec_4b["a3_protocol"],
                    pubmed_translator=shared_pubmed_translator,
                )
                return KnowledgeRuntime(
                    create_internal_answer_pipeline(
                        internal,
                        a2_llm,
                        supplement,
                        protocol=spec_4b.get("a2_protocol") or DEFAULT_A2_PROTOCOL,
                        parallel_a3=True,
                    ),
                    internal,
                    public,
                    a2_llm,
                    None,
                    shared_reranker,
                    shared_encoder,
                    shared_indices,
                    a3_llm,
                )

            backend = LazyKnowledgeBackend(
                proj / k["index_dir"],
                proj / k["internal_index"],
                proj / k["public_index"],
                k.get("candidate_k", 30),
                loader=isolated_loader,
                internal_only=False,
                use_routing_hint=bool(k.get("use_a1_resolved_request", False)),
            )
            backend.warmup()
            synthesis = SupplementSynthesisAgent(a4_llm, protocol=spec_4b["a4_protocol"])
            graph = create_assistant_pipeline(a1_runner, backend, synthesis_agent=synthesis)
            caps = {"A2": True, "A5": False, "lookup_clinic_service": False}

            history = []
            turns_out = []
            c_t0 = time.perf_counter()
            for t_idx, msg in enumerate(conv["turns"], 1):
                with bucket_lock:
                    calls_bucket.clear()
                t0 = time.perf_counter()
                state = graph.invoke({"input": {"message": msg, "history": list(history), "attachments": [], "capabilities": caps}})
                dt = round(time.perf_counter() - t0, 2)
                with bucket_lock:
                    calls_snap = list(calls_bucket)
                entry = extract_turn_record(conv_id, t_idx, msg, dt, state, llm_calls=calls_snap)
                turns_out.append(entry)
                print(
                    f"  [{c_idx:02d}/{total_c}] {conv_id} T{t_idx} {dt:5.1f}s | dec={entry['a1']['decision']} | "
                    f"strat={entry['retrieval']['strategy']} | A2={entry['a2']['status']} | A3={entry['a3']['status']} | "
                    f"A4={entry['a4']['status']}(used={entry['a4']['model_used']}, bypass={entry['a4']['single_source_bypass']}, err={entry['a4']['rewrite_error']})",
                    flush=True,
                )
                if entry["status"] not in ("error", "blocked"):
                    history.append({"role": "user", "content": msg})
                    history.append({"role": "assistant", "content": entry["final_answer"]})

            c_dt = round(time.perf_counter() - c_t0, 2)
            print(f"=== FINISHED [{c_idx:02d}/{total_c}] {conv_id} ({len(turns_out)} turns) in {c_dt}s ===", flush=True)
            return {
                "conv_id": conv_id,
                "title": conv["title"],
                "conv_wall_s": c_dt,
                "turns": turns_out,
            }

        selected = [c for c in CONVERSATIONS_30 if c["conv_id"] in set(conv_ids)] if conv_ids else CONVERSATIONS_30
        order_map = {c["conv_id"]: idx for idx, c in enumerate(selected)}
        t_all = time.perf_counter()
        results_by_id: dict[str, dict] = {}
        ckpt_lock = threading.Lock()
        ckpt_path = Path("/vol/live_e2e_30conv_a100_v4_a2v4_ckpt.json")

        with ThreadPoolExecutor(max_workers=max(1, min(workers, len(selected)))) as pool:
            futs = {
                pool.submit(run_one_conversation, idx + 1, len(selected), conv): conv["conv_id"]
                for idx, conv in enumerate(selected)
            }
            for fut in as_completed(futs):
                res = fut.result()
                with ckpt_lock:
                    results_by_id[res["conv_id"]] = res
                    ordered = [results_by_id[cid] for cid in sorted(results_by_id, key=lambda x: order_map[x])]
                    payload = {
                        "platform": "modal_a100_80gb",
                        "gpu": gpu_name,
                        "vram_total_gib": round(vram_total, 1),
                        "parallel_workers": workers,
                        "engine": "modal_a100_80gb_vllm_multi_lora_4b_bf16 + a1_nf4 + rag_gpu + parallel_conv_and_a2_a3",
                        "completed_conversations": len(ordered),
                        "total_wall_s": round(time.perf_counter() - t_all, 2),
                        "conversations": ordered,
                    }
                    ckpt_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
                    if len(ordered) % 5 == 0 or len(ordered) == len(selected):
                        hf_vol.commit()

        print(f"\nALL {len(selected)} CONVERSATIONS COMPLETE in {payload['total_wall_s']}s!", flush=True)
        return payload
    except Exception:
        vllm_log.flush()
        log_tail = Path("/tmp/vllm_server.log").read_text("utf-8", errors="ignore")[-3000:]
        print("=== VLLM SERVER LOG TAIL ===\n" + log_tail, flush=True)
        raise
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=10)
        except Exception:
            vllm_proc.kill()
        vllm_log.close()


@app.local_entrypoint()
def main(convs: str = "", workers: int = 6, out: str = ""):
    conv_ids = [s.strip() for s in convs.split(",") if s.strip()] or None
    res = run_a100_30conv.remote(conv_ids=conv_ids, workers=workers)
    out_path = Path(out) if out else LOCAL_OUT
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path}", flush=True)
