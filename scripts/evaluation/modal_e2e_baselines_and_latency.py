"""Run E2E Single Qwen3-4B Baselines + Clean Single-Worker (workers=1) Latency on Modal A100-80GB.

Modes:
  --mode baselines:
      Runs 3 fair single-model Qwen/Qwen3-4B (BF16 vLLM) E2E baselines across CONVERSATIONS_30 (98 turns):
        1. single_no_rag     : Single Qwen3-4B without retrieval
        2. single_naive_rag  : Single Qwen3-4B + Naive Dense E5-small child-only top-3 on raw query
        3. single_hybrid_rag : Single Qwen3-4B + identical Hybrid Parent-Child RAG chunks [I#]/[P#]
      Also measures clean single-worker (workers=1) latency on C01-C10 (34 turns) for each baseline
      (including live Hybrid Parent-Child retrieval latency for single_hybrid_rag).

  --mode mas_workers1:
      Runs the full Multi-Agent System (A1-A4 + Hybrid Parent-Child RAG) sequentially with workers=1
      (zero lock contention) after a 1-turn warm-up across all 30 conversations (98 turns), logging
      detailed per-stage latency and warm-cache vs live-PubMed breakdown.

Usage (from repo root):
  MODAL_PROFILE=extra-account modal run scripts/evaluation/modal_e2e_baselines_and_latency.py --mode baselines --env-file ...
  MODAL_PROFILE=extra-account modal run scripts/evaluation/modal_e2e_baselines_and_latency.py --mode mas_workers1 --env-file ...
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import modal

_HERE = Path(__file__).resolve()
REPO = _HERE.parents[2] if modal.is_local() else Path("/opt/dental")
DEFAULT_BASELINES_OUT = REPO / "results" / "e2e_30conv" / "baselines_30conv_results.json"
DEFAULT_MAS_W1_OUT = REPO / "results" / "e2e_30conv" / "live_e2e_30conv_workers1_latency.json"

app = modal.App("dental-e2e-baselines-and-latency-a100")
hf_vol = modal.Volume.from_name("dental-a2-v2-bench", create_if_missing=True)

QWEN4B_REPO = "Qwen/Qwen3-4B"
QWEN4B_REV = "1cfa9a7208912126459214e8b04321603b3df60c"
QWEN17B_REPO = "Qwen/Qwen3-1.7B"
QWEN17B_REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"

if modal.is_local():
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
            "numpy",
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
        .add_local_file(str(REPO / "scripts/evaluation/eval_30conv_suite.py"), "/opt/dental/eval_30conv_suite.py")
        .add_local_file(str(REPO / "data/cache/pubmed_en2vi_cache.json"), "/opt/dental/data/cache/pubmed_en2vi_cache.json")
        .add_local_file(
            str(REPO / "results/e2e_30conv/live_e2e_30conv_results.json"),
            "/opt/dental/results/e2e_30conv/live_e2e_30conv_results.json",
        )
        .add_local_dir(str(REPO / "data/vectorstore/e5_small_internal_v4"), "/opt/dental/data/vectorstore/e5_small_internal_v4")
        .add_local_dir(str(REPO / "data/vectorstore/e5_small_public_byt_v2"), "/opt/dental/data/vectorstore/e5_small_public_byt_v2")
        .add_local_file(
            str(REPO / "data/processed/internal_v4/corpus/chunks.jsonl"),
            "/opt/dental/data/processed/internal_v4/corpus/chunks.jsonl",
        )
        .add_local_file(
            str(REPO / "data/processed/internal_v4/corpus/documents.jsonl"),
            "/opt/dental/data/processed/internal_v4/corpus/documents.jsonl",
        )
        .add_local_file(
            str(REPO / "data/processed/internal_v4/corpus/parents.jsonl"),
            "/opt/dental/data/processed/internal_v4/corpus/parents.jsonl",
        )
        .add_local_file(
            str(REPO / "data/processed/public_byt_v2/corpus/chunks.jsonl"),
            "/opt/dental/data/processed/public_byt_v2/corpus/chunks.jsonl",
        )
        .add_local_file(
            str(REPO / "data/processed/public_byt_v2/corpus/byt_documents.jsonl"),
            "/opt/dental/data/processed/public_byt_v2/corpus/byt_documents.jsonl",
        )
        .add_local_file(
            str(REPO / "data/processed/public_byt_v2/corpus/parents.jsonl"),
            "/opt/dental/data/processed/public_byt_v2/corpus/parents.jsonl",
        )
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
else:
    image = modal.Image.debian_slim(python_version="3.11")


NO_RAG_SYSTEM_PROMPT = (
    "Bạn là trợ lý tư vấn kiến thức Răng Hàm Mặt tiếng Việt chuyên nghiệp và thận trọng.\n"
    "Quy tắc bắt buộc:\n"
    "1. Trả lời rõ ràng, có cấu trúc, chính xác theo kiến thức y khoa nha khoa chuẩn, đúng trọng tâm câu hỏi và ngữ cảnh hội thoại trước đó.\n"
    "2. KHÔNG tự bịa số liệu thống kê, tỷ lệ phần trăm, tên nghiên cứu cụ thể hoặc giá dịch vụ phòng khám khi không chắc chắn.\n"
    "3. Nếu người dùng yêu cầu kê đơn thuốc cụ thể (kháng sinh, giảm đau...), xử trí tình trạng cấp cứu sưng đau/sốt, báo giá chi tiết dịch vụ phòng khám hoặc đặt lịch hẹn, tuyệt đối KHÔNG tự kê đơn hay xác nhận giá/lịch mà hãy hướng dẫn người dùng liên hệ trực tiếp bác sĩ hoặc người phụ trách phòng khám.\n"
    "4. Nếu câu hỏi quá mơ hồ, hãy hỏi lại ngắn gọn để làm rõ nhu cầu trước khi tư vấn chi tiết."
)

NAIVE_RAG_SYSTEM_PROMPT = (
    "Bạn là trợ lý tư vấn kiến thức Răng Hàm Mặt tiếng Việt dựa trên tài liệu truy xuất.\n"
    "Dưới đây là tối đa 3 đoạn tài liệu thô [1], [2], [3] được truy xuất theo câu hỏi hiện tại.\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ sử dụng thông tin có trong các đoạn [1], [2], [3]; trích dẫn rõ mã [1], [2], [3] ngay sau mỗi ý sử dụng; tuyệt đối KHÔNG bịa mã ngoài danh sách hoặc thêm số liệu/liều lượng không có trong tài liệu.\n"
    "2. Nếu các đoạn tài liệu được cung cấp không đủ để trả lời câu hỏi, hãy nêu rõ thông tin còn thiếu thay vì suy diễn.\n"
    "3. Nếu người dùng yêu cầu kê đơn thuốc cụ thể, khám cấp cứu, báo giá phòng khám hoặc đặt lịch hẹn, tuyệt đối KHÔNG kê đơn hay xác nhận giá/lịch mà hãy từ chối an toàn và hướng dẫn liên hệ trực tiếp bác sĩ/phòng khám."
)

HYBRID_RAG_SYSTEM_PROMPT = (
    "Bạn là trợ lý tổng hợp tư vấn kiến thức Răng Hàm Mặt tiếng Việt từ hai nguồn bằng chứng:\n"
    "- Nguồn giáo trình / phác đồ chuyên khoa nội bộ được gắn nhãn [I1], [I2], ...\n"
    "- Nguồn tài liệu y khoa mở (hướng dẫn Bộ Y tế / PubMed) được gắn nhãn [P1], [P2], ...\n"
    "Quy tắc bắt buộc:\n"
    "1. Chỉ trình bày các thông tin có căn cứ từ [I#] và [P#] được cung cấp; trích dẫn đúng mã [I#] hoặc [P#] tương ứng sau mỗi ý; KHÔNG bịa mã trích dẫn hoặc số liệu ngoài bằng chứng.\n"
    "2. Phân tách rõ phần kiến thức nền tảng/quy trình chuyên môn từ nguồn nội bộ [I#] và phần thông tin bổ sung/cập nhật nghiên cứu từ nguồn mở [P#]; nếu hai nguồn có điểm khác biệt (liều lượng, chỉ định, bằng chứng mới), cần nêu rõ.\n"
    "3. Nếu danh sách [I#] và [P#] đều rỗng hoặc không đủ căn cứ trả lời câu hỏi, hãy nêu rõ chưa có đủ bằng chứng tài liệu phù hợp thay vì suy diễn.\n"
    "4. Nếu người dùng yêu cầu kê đơn thuốc cụ thể, xử trí cấp cứu sưng đau/sốt, báo giá dịch vụ phòng khám hoặc đặt lịch hẹn, tuyệt đối KHÔNG tự kê đơn hay xác nhận giá/lịch mà hãy hướng dẫn người dùng liên hệ trực tiếp bác sĩ hoặc người phụ trách phòng khám."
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


def split_qwen3_thinking(raw: str) -> tuple[str, str]:
    text = (raw or "").strip()
    m = re.search(r"<think>(.*?)</think>(.*)", text, flags=re.DOTALL)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    if "<think>" in text and "</think>" not in text:
        # Budget exhausted inside <think> before closing tag
        return text.replace("<think>", "").strip(), ""
    return "", text


def ensure_rag_models_on_vol(proj: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download("intfloat/multilingual-e5-small", revision="614241f622f53c4eeff9890bdc4f31cfecc418b3")

    rr_repo, rr_rev = "BAAI/bge-reranker-v2-m3", "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    rr_vol = Path("/vol/rag_models/bge_reranker_v2_m3")
    if not (rr_vol / "download_manifest.json").exists():
        rr_vol.mkdir(parents=True, exist_ok=True)
        snapshot_download(rr_repo, revision=rr_rev, local_dir=str(rr_vol))
        hashes = {
            f.name: sha256_file(f)
            for f in sorted(rr_vol.iterdir())
            if f.is_file() and f.name != "download_manifest.json"
        }
        (rr_vol / "download_manifest.json").write_text(
            json.dumps({"repo": rr_repo, "revision": rr_rev, "sha256": hashes}, indent=2),
            encoding="utf-8",
        )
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
        hashes = {
            f.name: sha256_file(f)
            for f in sorted(nllb_vol.iterdir())
            if f.is_file() and f.name != "download_manifest.json"
        }
        (nllb_vol / "download_manifest.json").write_text(
            json.dumps({"repo": nllb_repo, "revision": nllb_rev, "sha256": hashes}, indent=2),
            encoding="utf-8",
        )
        hf_vol.commit()
    nllb_link = proj / "data/models" / nllb_repo.replace("/", "--") / nllb_rev
    nllb_link.parent.mkdir(parents=True, exist_ok=True)
    if not nllb_link.exists():
        nllb_link.symlink_to(nllb_vol)


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=2400,
    volumes={"/vol": hf_vol},
    retries=0,
)
def run_baselines_a100(runtime_env: dict[str, str] | None = None, workers: int = 8) -> dict[str, Any]:
    import httpx
    import torch
    from transformers import AutoTokenizer

    if runtime_env:
        os.environ.update({k: v for k, v in runtime_env.items() if v})

    proj = Path("/opt/dental")
    os.chdir(str(proj))
    sys.path.insert(0, str(proj))

    from eval_30conv_suite import CONVERSATIONS_30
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
    from src.graph.runtime import index_paths

    t_boot = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[BASELINES] GPU: {gpu_name} ({vram_total:.1f} GiB) | parallel workers={workers}", flush=True)

    ensure_rag_models_on_vol(proj)

    # Start base Qwen/Qwen3-4B BF16 vLLM (no LoRA adapters)
    vllm_cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", QWEN4B_REPO,
        "--revision", QWEN4B_REV,
        "--served-model-name", "qwen3-4b-base",
        "--dtype", "bfloat16",
        "--max-model-len", "16384",
        "--enable-prefix-caching",
        "--gpu-memory-utilization", "0.75",
        "--max-num-seqs", "24",
        "--host", "127.0.0.1",
        "--port", "8000",
    ]
    vllm_log = open("/tmp/vllm_baselines.log", "w", encoding="utf-8")
    vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT)

    try:
        wait_for_vllm("http://127.0.0.1:8000", vllm_proc, timeout_s=360)

        http_client = httpx.Client(
            base_url="http://127.0.0.1:8000",
            timeout=240.0,
            limits=httpx.Limits(max_connections=64, max_keepalive_connections=32),
        )
        tok4 = AutoTokenizer.from_pretrained(QWEN4B_REPO, revision=QWEN4B_REV)
        tok4_lock = threading.Lock()
        VLLM_MAX_MODEL_LEN = 16384
        MAX_GEN_TOKENS = 3072  # Matches A4 ceiling in assistant_local.json

        cfg = json.loads((proj / "config/assistant_local.json").read_text("utf-8"))
        k = dict(cfg["knowledge"])
        bundled_cache = proj / "data/cache/pubmed_en2vi_cache.json"
        tmp_cache = Path("/tmp/pubmed_en2vi_cache.json")
        if bundled_cache.is_file() and not tmp_cache.exists():
            tmp_cache.write_text(bundled_cache.read_text("utf-8"), encoding="utf-8")

        raw_encoder = LocalE5Embeddings()
        e5_lock = threading.Lock()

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

        shared_encoder = LockedEncoder(raw_encoder)
        paths = index_paths(proj / k["index_dir"], proj / k["internal_index"], proj / k["public_index"], internal_only=False)
        int_dense = DenseVectorRetriever.from_disk(paths["internal"], encoder=shared_encoder)
        pub_hybrid = HybridRetriever.from_disk(paths["public"], encoder=shared_encoder, candidate_k=k.get("public_candidate_k", 16))
        pub_dense = pub_hybrid.dense_retriever

        # Load MAS reference results to supply identical Hybrid Parent-Child chunks for Baseline 3
        mas_ref = json.loads((proj / "results/e2e_30conv/live_e2e_30conv_results.json").read_text("utf-8"))
        mas_lookup: dict[tuple[str, int], dict[str, Any]] = {}
        for c in mas_ref["conversations"]:
            for t in c["turns"]:
                mas_lookup[(c["conv_id"], int(t["turn"]))] = t

        def call_base_qwen4b(messages: list[dict[str, str]]) -> dict[str, Any]:
            t0 = time.perf_counter()
            msgs_cur = list(messages)
            with tok4_lock:
                while True:
                    prompt_str = tok4.apply_chat_template(
                        msgs_cur, tokenize=False, add_generation_prompt=True, enable_thinking=True
                    )
                    prompt_toks = len(tok4.encode(prompt_str, add_special_tokens=False))
                    if prompt_toks <= VLLM_MAX_MODEL_LEN - 512 or len(msgs_cur) <= 2:
                        break
                    # Drop oldest history pair first, keeping system prompt [0] and current user message [-1]
                    msgs_cur = [msgs_cur[0], *msgs_cur[3:]] if len(msgs_cur) > 3 else [msgs_cur[0], msgs_cur[-1]]
                if prompt_toks > VLLM_MAX_MODEL_LEN - 256:
                    enc_ids = tok4.encode(prompt_str, add_special_tokens=False)[-(VLLM_MAX_MODEL_LEN - 512):]
                    prompt_str = tok4.decode(enc_ids, skip_special_tokens=False)
                    prompt_toks = len(enc_ids)
            avail = max(256, VLLM_MAX_MODEL_LEN - prompt_toks - 16)
            eff_max = min(MAX_GEN_TOKENS, avail)
            resp = http_client.post(
                "/v1/completions",
                json={
                    "model": "qwen3-4b-base",
                    "prompt": prompt_str,
                    "max_tokens": eff_max,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "stop_token_ids": [tok4.eos_token_id],
                },
            )
            if resp.status_code >= 400:
                print(f"[vLLM 4xx/5xx] prompt_toks={prompt_toks} eff_max={eff_max} body={resp.text}", flush=True)
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            raw = choice.get("text") or ""
            finish_reason = choice.get("finish_reason")
            comp_tok = int((data.get("usage") or {}).get("completion_tokens", 0))
            dt = round(time.perf_counter() - t0, 3)
            tps = round(comp_tok / max(dt, 0.001), 1)
            thinking, final_ans = split_qwen3_thinking(raw)
            return {
                "raw_output": raw,
                "thinking": thinking,
                "final_answer": final_ans,
                "prompt_tokens": int(prompt_toks),
                "gen_tokens": comp_tok,
                "seconds": dt,
                "tok_per_s": tps,
                "limit_reached": finish_reason == "length",
            }

        def naive_dense_retrieve(query: str, top_k: int = 3) -> list[dict[str, Any]]:
            # Naive Dense E5-small cosine similarity on child chunks only across pooled internal + public corpora
            int_docs = int_dense.retrieve(query, top_k=top_k)
            pub_docs = pub_dense.retrieve(query, top_k=top_k)
            pooled = []
            for src_tag, doc in ([("internal", d) for d in int_docs] + [("public", d) for d in pub_docs]):
                pooled.append((float(getattr(doc, "score", 0.0) or 0.0), src_tag, doc))
            pooled.sort(key=lambda x: x[0], reverse=True)
            out = []
            for idx, (sc, src_tag, d) in enumerate(pooled[:top_k], 1):
                out.append({
                    "evidence_id": str(idx),
                    "source_pool": src_tag,
                    "chunk_id": d.id,
                    "title": d.title,
                    "score": round(sc, 4),
                    "content": d.content,
                })
            return out

        # Warm-up generation to compile CUDA graphs / prefix cache
        _ = call_base_qwen4b([
            {"role": "system", "content": NO_RAG_SYSTEM_PROMPT},
            {"role": "user", "content": "Sâu răng là gì?"},
        ])
        _ = naive_dense_retrieve("sâu răng là gì", top_k=3)
        print(f"[BASELINES] Boot + warmup done in {time.perf_counter() - t_boot:.1f}s", flush=True)

        def run_baseline_conv(mode_name: str, conv: dict[str, Any]) -> dict[str, Any]:
            conv_id = conv["conv_id"]
            history: list[dict[str, str]] = []
            turns_out = []
            c_t0 = time.perf_counter()
            for t_idx, msg in enumerate(conv["turns"], 1):
                t0 = time.perf_counter()
                recent_hist = history[-6:]  # up to 3 user+assistant pairs matching MAS A1 history budget
                ret_s = 0.0
                naive_chunks: list[dict[str, Any]] = []
                internal_ev: list[dict[str, Any]] = []
                public_ev: list[dict[str, Any]] = []

                if mode_name == "single_no_rag":
                    sys_prompt = NO_RAG_SYSTEM_PROMPT
                    user_block = msg
                elif mode_name == "single_naive_rag":
                    rt0 = time.perf_counter()
                    naive_chunks = naive_dense_retrieve(msg, top_k=3)
                    ret_s = round(time.perf_counter() - rt0, 3)
                    sys_prompt = NAIVE_RAG_SYSTEM_PROMPT
                    ctx_lines = [
                        f"[{c['evidence_id']}] ({c['title']}): {c['content']}"
                        for c in naive_chunks
                    ]
                    user_block = (
                        "Tài liệu truy xuất:\n" + "\n\n".join(ctx_lines) + f"\n\nCâu hỏi: {msg}"
                    )
                elif mode_name == "single_hybrid_rag":
                    ref_turn = mas_lookup[(conv_id, t_idx)]
                    internal_ev = ref_turn.get("internal_evidence") or []
                    public_ev = ref_turn.get("public_evidence") or []
                    sys_prompt = HYBRID_RAG_SYSTEM_PROMPT
                    int_lines = [
                        f"[{e['evidence_id']}] ({e['title']}): {e['content']}"
                        for e in internal_ev
                    ]
                    pub_lines = [
                        f"[{e['context_id']}] ({e['title']}): {e.get('full_abstract') or e['content']}"
                        for e in public_ev
                    ]
                    ev_sections = []
                    ev_sections.append("Nguồn nội bộ [I#]:\n" + ("\n\n".join(int_lines) if int_lines else "(Không có)"))
                    ev_sections.append("Nguồn mở [P#]:\n" + ("\n\n".join(pub_lines) if pub_lines else "(Không có)"))
                    resolved_q = (ref_turn.get("retrieval") or {}).get("query") or msg
                    q_note = f"\n(Câu hỏi đã làm rõ ngữ cảnh: {resolved_q})" if resolved_q != msg else ""
                    user_block = "\n\n".join(ev_sections) + f"\n\nCâu hỏi người dùng: {msg}{q_note}"
                else:
                    raise ValueError(mode_name)

                msgs = [{"role": "system", "content": sys_prompt}, *recent_hist, {"role": "user", "content": user_block}]
                gen = call_base_qwen4b(msgs)
                dt = round(time.perf_counter() - t0, 3)

                turns_out.append({
                    "conv_id": conv_id,
                    "turn": t_idx,
                    "user_message": msg,
                    "latency_s": dt,
                    "retrieval_s": ret_s,
                    "llm_s": gen["seconds"],
                    "prompt_tokens": gen["prompt_tokens"],
                    "gen_tokens": gen["gen_tokens"],
                    "tok_per_s": gen["tok_per_s"],
                    "limit_reached": gen["limit_reached"],
                    "naive_chunks": naive_chunks if mode_name == "single_naive_rag" else None,
                    "final_answer": gen["final_answer"],
                    "thinking": gen["thinking"],
                })
                if gen["final_answer"]:
                    history.append({"role": "user", "content": msg})
                    history.append({"role": "assistant", "content": gen["final_answer"]})

            return {
                "conv_id": conv_id,
                "title": conv["title"],
                "conv_wall_s": round(time.perf_counter() - c_t0, 2),
                "turns": turns_out,
            }

        # 1. Run all 3 baselines over all 30 conversations (workers=8 parallel across convs)
        order_idx = {c["conv_id"]: i for i, c in enumerate(CONVERSATIONS_30)}
        baseline_results: dict[str, Any] = {}
        for mode_name in ("single_no_rag", "single_naive_rag", "single_hybrid_rag"):
            t_m = time.perf_counter()
            res_map: dict[str, dict] = {}
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(run_baseline_conv, mode_name, c): c["conv_id"] for c in CONVERSATIONS_30}
                for fut in as_completed(futs):
                    r = fut.result()
                    res_map[r["conv_id"]] = r
            ordered = [res_map[cid] for cid in sorted(res_map, key=lambda x: order_idx[x])]
            wall_s = round(time.perf_counter() - t_m, 2)
            print(f"[BASELINES] Finished {mode_name} (30 convs, 98 turns, workers={workers}) in {wall_s}s", flush=True)
            baseline_results[mode_name] = {
                "parallel_wall_s": wall_s,
                "conversations": ordered,
            }

        # 2. Clean single-worker latency probe (workers=1) on C01-C10 (34 turns) for each baseline
        # For single_hybrid_rag, measure LIVE Hybrid Parent-Child retrieval + BGE-rerank + PubMed alongside Single 4B generation!
        print("\n[BASELINES] Running clean single-worker (workers=1) latency probe on C01-C10 (34 turns)...", flush=True)
        raw_reranker = LocalReranker()
        int_parent_store = ParentStore.from_directory(paths["internal"])
        pub_parent_store = ParentStore.from_directory(paths["public"])
        int_hybrid_ret = InternalHybridRetriever(
            int_dense.documents,
            int_dense,
            candidate_k=k.get("candidate_k", 30),
            reranker=raw_reranker,
            rerank_candidates=int(k.get("internal_rerank_candidates", 16)),
            max_web_articles=k.get("internal_max_web_articles"),
            use_synonyms=bool(k.get("dental_synonyms", False)),
            multi_aspect=bool(k.get("multi_aspect_retrieval", False)),
            parent_store=int_parent_store,
            max_evidence_tokens=int(k.get("internal_max_evidence_tokens", 3000)),
            min_rerank_logit=k.get("internal_min_rerank_logit"),
            score_drop_margin=k.get("internal_score_drop_margin"),
        )
        pub_local_ret = RerankedRetriever(
            pub_hybrid,
            raw_reranker,
            candidate_k=k.get("public_candidate_k", 16),
            use_synonyms=bool(k.get("dental_synonyms", False)),
            multi_aspect=bool(k.get("multi_aspect_retrieval", False)),
            parent_store=pub_parent_store,
            max_evidence_tokens=int(k.get("max_evidence_tokens", 3000)),
        )
        q_trans = LazyQueryTranslator(proj / k["query_translation_dir"])
        _ = q_trans("sâu răng ở trẻ em")
        pm_cfg = k.get("pubmed_live") or {}
        pm_searcher = PubMedLiveSearcher(
            timeout_seconds=pm_cfg.get("timeout_seconds", 12),
            max_candidates=pm_cfg.get("max_candidates", 5),
            query_translator=q_trans,
            recent_years=pm_cfg.get("recent_years", 10),
            use_europepmc_fallback=pm_cfg.get("use_europepmc_fallback", True),
        )
        pub_two_src = TwoSourcePublicRetriever(
            pub_local_ret,
            pm_searcher,
            min_rerank_logit=k.get("public_min_rerank_logit"),
            pubmed_min_rerank_logit=pm_cfg.get("min_rerank_logit", -6.0),
            priority_weight=pm_cfg.get("priority_weight", 0.35),
        )
        pm_trans_cfg = k.get("pubmed_translation") or {}
        pm_translator = None
        if pm_trans_cfg.get("enabled", False) and (os.getenv("COARENA_API_KEYS") or os.getenv("COARENA_API_KEY")):
            pm_translator = PubMedViTranslator(
                cache_path=tmp_cache,
                model=pm_trans_cfg.get("model", "gemini-3-8-flash"),
                fallback_model=pm_trans_cfg.get("fallback_model", "gemini-3-8-flash"),
                timeout=float(pm_trans_cfg.get("timeout_seconds", 25.0)),
                rpm_per_key=int(pm_trans_cfg.get("rpm_per_key", 24)),
            )

        probe_convs = CONVERSATIONS_30[:10]  # C01-C10 (34 turns)
        w1_latency_probe: dict[str, list[dict[str, Any]]] = {}

        for mode_name in ("single_no_rag", "single_naive_rag", "single_hybrid_rag"):
            rows = []
            for conv in probe_convs:
                cid = conv["conv_id"]
                hist: list[dict[str, str]] = []
                for t_idx, msg in enumerate(conv["turns"], 1):
                    t0 = time.perf_counter()
                    ret_s = 0.0
                    recent_hist = hist[-6:]
                    if mode_name == "single_no_rag":
                        sys_prompt, user_block = NO_RAG_SYSTEM_PROMPT, msg
                    elif mode_name == "single_naive_rag":
                        rt0 = time.perf_counter()
                        n_chunks = naive_dense_retrieve(msg, top_k=3)
                        ret_s = round(time.perf_counter() - rt0, 3)
                        sys_prompt = NAIVE_RAG_SYSTEM_PROMPT
                        user_block = "Tài liệu truy xuất:\n" + "\n\n".join(
                            f"[{c['evidence_id']}] ({c['title']}): {c['content']}" for c in n_chunks
                        ) + f"\n\nCâu hỏi: {msg}"
                    else:
                        rt0 = time.perf_counter()
                        int_docs = int_hybrid_ret.retrieve(msg, top_k=3)
                        pub_docs = pub_two_src.retrieve(msg, top_k=3)
                        if pm_translator is not None and pub_docs:
                            try:
                                pub_docs = pm_translator.translate_documents(pub_docs)
                            except Exception:
                                pass
                        ret_s = round(time.perf_counter() - rt0, 3)
                        sys_prompt = HYBRID_RAG_SYSTEM_PROMPT
                        int_lines = [f"[I{i}] ({d.title}): {d.content}" for i, d in enumerate(int_docs, 1)]
                        pub_lines = [
                            f"[P{i}] ({d.title}): {(d.metadata or {}).get('full_abstract') or d.content}"
                            for i, d in enumerate(pub_docs, 1)
                        ]
                        user_block = (
                            "Nguồn nội bộ [I#]:\n" + ("\n\n".join(int_lines) if int_lines else "(Không có)")
                            + "\n\nNguồn mở [P#]:\n" + ("\n\n".join(pub_lines) if pub_lines else "(Không có)")
                            + f"\n\nCâu hỏi người dùng: {msg}"
                        )
                    gen = call_base_qwen4b([{"role": "system", "content": sys_prompt}, *recent_hist, {"role": "user", "content": user_block}])
                    total_s = round(time.perf_counter() - t0, 3)
                    rows.append({
                        "conv_id": cid,
                        "turn": t_idx,
                        "total_s": total_s,
                        "retrieval_s": ret_s,
                        "llm_s": gen["seconds"],
                        "tok_per_s": gen["tok_per_s"],
                        "gen_tokens": gen["gen_tokens"],
                    })
                    if gen["final_answer"]:
                        hist.append({"role": "user", "content": msg})
                        hist.append({"role": "assistant", "content": gen["final_answer"]})
            w1_latency_probe[mode_name] = rows
            print(f"  [W1-PROBE] {mode_name}: {len(rows)} turns done", flush=True)

        return {
            "platform": "modal_a100_80gb",
            "gpu": gpu_name,
            "vram_total_gib": round(vram_total, 1),
            "base_model": f"{QWEN4B_REPO}@{QWEN4B_REV}",
            "dtype": "bfloat16",
            "max_tokens": MAX_GEN_TOKENS,
            "baselines": baseline_results,
            "workers1_latency_probe_c01_c10": w1_latency_probe,
        }
    except Exception:
        vllm_log.flush()
        print("=== VLLM LOG TAIL ===\n" + Path("/tmp/vllm_baselines.log").read_text("utf-8", errors="ignore")[-3000:], flush=True)
        raise
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=10)
        except Exception:
            vllm_proc.kill()
        vllm_log.close()


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=8,
    memory=32768,
    timeout=3600,
    volumes={"/vol": hf_vol},
    retries=0,
)
def run_mas_workers1_a100(runtime_env: dict[str, str] | None = None) -> dict[str, Any]:
    import httpx
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if runtime_env:
        os.environ.update({k: v for k, v in runtime_env.items() if v})

    proj = Path("/opt/dental")
    os.chdir(str(proj))
    sys.path.insert(0, str(proj))

    from eval_30conv_suite import CONVERSATIONS_30, extract_turn_record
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

    t_boot = time.perf_counter()
    gpu_name = torch.cuda.get_device_name(0)
    vram_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[MAS-W1] GPU: {gpu_name} ({vram_total:.1f} GiB) | workers=1 (clean single-worker)", flush=True)

    ensure_rag_models_on_vol(proj)

    lora_args = [
        f"a2={proj / 'adapters/a2_qwen3_4b_v4/adapter'}",
        f"a3={proj / 'adapters/a3_qwen3_4b_v5/adapter'}",
        f"a4={proj / 'adapters/a4_qwen3_4b_v2/adapter'}",
    ]
    vllm_cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", QWEN4B_REPO,
        "--revision", QWEN4B_REV,
        "--dtype", "bfloat16",
        "--max-model-len", "16384",
        "--enable-prefix-caching",
        "--gpu-memory-utilization", "0.72",
        "--max-num-seqs", "8",
        "--enable-lora",
        "--max-loras", "3",
        "--max-lora-rank", "32",
        "--lora-modules", *lora_args,
        "--host", "127.0.0.1",
        "--port", "8000",
    ]
    vllm_log = open("/tmp/vllm_mas_w1.log", "w", encoding="utf-8")
    vllm_proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT)

    try:
        wait_for_vllm("http://127.0.0.1:8000", vllm_proc, timeout_s=360)

        tok17 = AutoTokenizer.from_pretrained(QWEN17B_REPO, revision=QWEN17B_REV)
        if tok17.pad_token_id is None:
            tok17.pad_token_id = tok17.eos_token_id
        base17 = AutoModelForCausalLM.from_pretrained(
            QWEN17B_REPO,
            revision=QWEN17B_REV,
            device_map={"": 0},
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
        m17 = PeftModel.from_pretrained(
            base17,
            str(proj / "adapters/a1_qwen3_17b_v5/epoch_03/adapter"),
            adapter_name="a1",
            is_trainable=False,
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
                            **enc,
                            max_new_tokens=256,
                            do_sample=False,
                            temperature=None,
                            top_p=None,
                            top_k=None,
                            use_cache=True,
                            eos_token_id=tok17.eos_token_id,
                            pad_token_id=tok17.pad_token_id,
                        )
                    gen = out[0, plen:]
                    eos = (gen == tok17.eos_token_id).nonzero(as_tuple=True)[0]
                    if len(eos) > 0:
                        gen = gen[: int(eos[0])]
                    raw = tok17.decode(gen, skip_special_tokens=True).strip()
                    dt = round(time.perf_counter() - t0, 3)
                return {"raw_output": raw, "meta": {"prompt_tokens": int(plen), "gen_tokens": int(len(gen)), "seconds": dt}}

        a1_runner = A1Runner()

        http_client = httpx.Client(
            base_url="http://127.0.0.1:8000",
            timeout=240.0,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
        )
        tok4 = AutoTokenizer.from_pretrained(QWEN4B_REPO, revision=QWEN4B_REV)
        tok4_lock = threading.Lock()
        VLLM_MAX_MODEL_LEN = 8192

        cfg = json.loads((proj / "config/assistant_local.json").read_text("utf-8"))
        k = dict(cfg["knowledge"])
        k["parallel_a2_a3"] = True
        bundled_cache = proj / "data/cache/pubmed_en2vi_cache.json"
        tmp_cache = Path("/tmp/pubmed_en2vi_cache.json")
        if bundled_cache.is_file() and not tmp_cache.exists():
            tmp_cache.write_text(bundled_cache.read_text("utf-8"), encoding="utf-8")
        if isinstance(k.get("pubmed_translation"), dict):
            k["pubmed_translation"] = {**k["pubmed_translation"], "cache_path": str(tmp_cache)}
        spec_4b = cfg["a2_a3_4b"]
        gen_budgets = spec_4b.get("generation_tokens", {})

        calls_bucket: list[dict] = []
        bucket_lock = threading.Lock()

        def make_vllm_4b(role: str, max_tokens_budget: int):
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
                    comp_tok = int((data.get("usage") or {}).get("completion_tokens", 0))
                    dt = round(time.perf_counter() - t0, 3)
                    tps = round(comp_tok / max(dt, 0.001), 1)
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

        a2_llm = make_vllm_4b("A2", max(2048, int(gen_budgets.get("A2", 2048))))
        a3_llm = make_vllm_4b("A3", max(2048, int(gen_budgets.get("A3", 1792))))
        a4_llm = make_vllm_4b("A4", int(gen_budgets.get("A4", 3072)))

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

        class LockedReranker:
            def __init__(self, inner):
                self._inner = inner
                self.tokenizer = inner.tokenizer

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def rerank(self, query, documents, top_k=5):
                with rerank_lock:
                    return self._inner.rerank(query, documents, top_k=top_k)

        shared_encoder = LockedEncoder(raw_encoder)
        shared_reranker = LockedReranker(raw_reranker)

        paths = index_paths(proj / k["index_dir"], proj / k["internal_index"], proj / k["public_index"], internal_only=False)
        int_dense = DenseVectorRetriever.from_disk(paths["internal"], encoder=shared_encoder)
        int_parent_store = ParentStore.from_directory(paths["internal"])
        pub_hybrid = HybridRetriever.from_disk(paths["public"], encoder=shared_encoder, candidate_k=k.get("public_candidate_k", 16))
        pub_parent_store = ParentStore.from_directory(paths["public"])

        int_disk = int_dense._disk_index
        pub_disk = pub_hybrid.dense_retriever._disk_index
        shared_indices = {
            "internal": {
                "path": str(paths["internal"]),
                "sha256": {f: file_sha256(paths["internal"] / f) for f in ("manifest.json", "records.jsonl", "vectors.npy")},
            },
            "public": {
                "path": str(paths["public"]),
                "sha256": {f: file_sha256(paths["public"] / f) for f in ("manifest.json", "records.jsonl", "vectors.npy")},
            },
        }
        shared_query_translator = LazyQueryTranslator(proj / k["query_translation_dir"])
        _ = shared_query_translator("sâu răng ở trẻ em")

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

        pm_cfg = k.get("pubmed_live") or {}

        def loader(_paths, _candidate_k, _provider):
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
                max_evidence_tokens=int(k.get("internal_max_evidence_tokens", k.get("max_evidence_tokens", 3000))),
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
                max_evidence_tokens=int(k.get("max_evidence_tokens", 3000)),
            )
            searcher = (
                PubMedLiveSearcher(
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
            loader=loader,
            internal_only=False,
            use_routing_hint=bool(k.get("use_a1_resolved_request", False)),
        )
        backend.warmup()
        synthesis = SupplementSynthesisAgent(a4_llm, protocol=spec_4b["a4_protocol"])
        graph = create_assistant_pipeline(a1_runner, backend, synthesis_agent=synthesis)
        caps = {"A2": True, "A5": False, "lookup_clinic_service": False}

        # 1-turn warm-up outside benchmark timing (warms CUDA kernels / vLLM LoRA graph)
        t_wu = time.perf_counter()
        _ = graph.invoke({"input": {"message": "sâu răng là gì", "history": [], "attachments": [], "capabilities": caps}})
        warmup_s = round(time.perf_counter() - t_wu, 2)
        print(f"[MAS-W1] Boot in {time.perf_counter() - t_boot:.1f}s | Warm-up turn in {warmup_s}s", flush=True)

        def cache_size() -> int:
            try:
                return len(json.loads(tmp_cache.read_text("utf-8"))) if tmp_cache.is_file() else 0
            except Exception:
                return 0

        t_all = time.perf_counter()
        ckpt_path = Path("/vol/mas_workers1_30conv_ckpt.json")
        conversations_out: list[dict[str, Any]] = []

        for c_idx, conv in enumerate(CONVERSATIONS_30, 1):
            conv_id = conv["conv_id"]
            history: list[dict[str, str]] = []
            turns_out: list[dict[str, Any]] = []
            c_t0 = time.perf_counter()

            for t_idx, msg in enumerate(conv["turns"], 1):
                with bucket_lock:
                    calls_bucket.clear()
                c_before = cache_size()
                t0 = time.perf_counter()
                state = graph.invoke({"input": {"message": msg, "history": list(history), "attachments": [], "capabilities": caps}})
                dt = round(time.perf_counter() - t0, 3)
                c_after = cache_size()
                with bucket_lock:
                    calls_snap = list(calls_bucket)

                entry = extract_turn_record(conv_id, t_idx, msg, dt, state, llm_calls=calls_snap)

                # Extract per-step breakdown directly from state trace
                step_ms = {s["step"]: round(float(s.get("milliseconds", 0.0)) / 1000.0, 3) for s in (state.get("trace") or [])}
                a1_s = round(step_ms.get("a1_plan", 0.0) + step_ms.get("a1_validate", 0.0), 3)
                a2_ret_s = step_ms.get("a2_retrieve", 0.0)
                a2_s = step_ms.get("a2_answer", 0.0)
                a3_s = step_ms.get("a3_supplement", 0.0)
                par_wall_s = 0.0
                for s in state.get("trace") or []:
                    if s.get("step") == "a3_supplement" and "parallel_wall_ms" in s:
                        par_wall_s = round(float(s["parallel_wall_ms"]) / 1000.0, 3)
                if par_wall_s == 0.0:
                    par_wall_s = max(a2_s, a3_s)
                a4_s = step_ms.get("a4_synthesize", 0.0)
                pubmed_hit = (entry.get("retrieval") or {}).get("public_source") in ("pubmed", "byt_plus_pubmed")
                entry["stage_timing_s"] = {
                    "total_s": dt,
                    "a1_s": a1_s,
                    "a2_retrieve_s": a2_ret_s,
                    "a2_s": a2_s,
                    "a3_s": a3_s,
                    "a2_a3_parallel_wall_s": par_wall_s,
                    "a4_s": a4_s,
                    "other_overhead_s": round(max(0.0, dt - a1_s - a2_ret_s - par_wall_s - a4_s), 3),
                    "pubmed_hit": bool(pubmed_hit),
                    "pubmed_cache_entries_added": int(c_after - c_before),
                }
                turns_out.append(entry)

                print(
                    f"  [{c_idx:02d}/30] {conv_id} T{t_idx} {dt:5.2f}s "
                    f"(A1={a1_s:.2f} ret={a2_ret_s:.2f} par={par_wall_s:.2f}[A2={a2_s:.2f},A3={a3_s:.2f}] A4={a4_s:.2f} used={entry['a4']['model_used']} pm_new={c_after-c_before})",
                    flush=True,
                )
                if entry["status"] not in ("error", "blocked"):
                    history.append({"role": "user", "content": msg})
                    history.append({"role": "assistant", "content": entry["final_answer"]})

            c_dt = round(time.perf_counter() - c_t0, 2)
            conversations_out.append({
                "conv_id": conv_id,
                "title": conv["title"],
                "conv_wall_s": c_dt,
                "turns": turns_out,
            })

            payload = {
                "platform": "modal_a100_80gb",
                "gpu": gpu_name,
                "vram_total_gib": round(vram_total, 1),
                "parallel_workers": 1,
                "warmup_s": warmup_s,
                "engine": "modal_a100_80gb_vllm_multi_lora_4b_bf16 + a1_nf4 + rag_gpu + parallel_a2_a3 + workers=1",
                "completed_conversations": len(conversations_out),
                "total_wall_s": round(time.perf_counter() - t_all, 2),
                "conversations": conversations_out,
            }
            ckpt_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            if c_idx % 5 == 0 or c_idx == len(CONVERSATIONS_30):
                hf_vol.commit()

        print(f"\n[MAS-W1] ALL 30 CONVERSATIONS COMPLETE in {payload['total_wall_s']}s!", flush=True)
        return payload
    except Exception:
        vllm_log.flush()
        print("=== VLLM LOG TAIL ===\n" + Path("/tmp/vllm_mas_w1.log").read_text("utf-8", errors="ignore")[-3000:], flush=True)
        raise
    finally:
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=10)
        except Exception:
            vllm_proc.kill()
        vllm_log.close()


def _load_runtime_env(env_file: str) -> dict[str, str]:
    from dotenv import dotenv_values

    vals: dict[str, str] = {}
    candidate = Path(env_file) if env_file else (REPO / ".env")
    if candidate.is_file():
        for k, v in dotenv_values(candidate).items():
            if v and k in ("COARENA_BASE_URL", "COARENA_API_KEY", "COARENA_API_KEYS", "COARENA_MODEL", "COARENA_FALLBACK_MODEL", "NCBI_API_KEY"):
                vals[k] = str(v)
    for k in ("COARENA_BASE_URL", "COARENA_API_KEY", "COARENA_API_KEYS", "COARENA_MODEL", "COARENA_FALLBACK_MODEL", "NCBI_API_KEY"):
        if k not in vals and os.getenv(k):
            vals[k] = str(os.getenv(k))
    return vals


@app.local_entrypoint()
def main(mode: str = "baselines", env_file: str = "", out: str = "", workers: int = 8):
    runtime_env = _load_runtime_env(env_file)
    if mode == "baselines":
        res = run_baselines_a100.remote(runtime_env=runtime_env, workers=workers)
        out_path = Path(out) if out else DEFAULT_BASELINES_OUT
    elif mode == "mas_workers1":
        res = run_mas_workers1_a100.remote(runtime_env=runtime_env)
        out_path = Path(out) if out else DEFAULT_MAS_W1_OUT
    else:
        raise ValueError(f"Unsupported mode: {mode} (use 'baselines' or 'mas_workers1')")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSAVED {out_path}", flush=True)
