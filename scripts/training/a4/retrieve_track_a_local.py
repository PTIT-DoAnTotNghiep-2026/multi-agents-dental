"""Two-stage ultra-fast real RAG retrieval for 1,320 Track A questions:
  Stage 1 (.venv): E5 + BM25 for internal_v3 (top-3) & public_byt_v1 (top-8 candidates) (~30s CPU).
  Stage 2 (.venv-a1 CUDA): bge-reranker-v2-m3 FP16 on RTX 3050 GPU + min_rerank_logit=0.4 (~45s GPU).
"""
from __future__ import annotations

import os

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

TA_DIR = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a4_dataset_v2_2400/track_a_real_rag")
IN_PATH = TA_DIR / "track_a_questions_1320.json"
CAND_PATH = TA_DIR / "track_a_candidates_1320.json"
OUT_PATH = TA_DIR / "track_a_retrieved_1320.json"
OUT_GZ = TA_DIR / "track_a_retrieved_1320.json.gz"


def run_candidates():
    from src.agents.contracts import evidence_bundle
    from src.agents.internal_answer import make_messages
    from src.rag.hybrid_retriever import HybridRetriever
    from src.rag.internal_hybrid import InternalHybridRetriever
    from src.rag.local_embeddings import LocalE5Embeddings, passage_body

    t0 = time.perf_counter()
    cfg = json.loads((REPO / "config/assistant_local.json").read_text("utf-8"))["knowledge"]
    questions = json.loads(IN_PATH.read_text("utf-8"))
    print(f"[Stage 1] Loading E5 + internal_v3 + public_byt_v1 for {len(questions)} questions...", flush=True)

    encoder = LocalE5Embeddings()
    internal = InternalHybridRetriever.from_disk(
        REPO / cfg["internal_index"], encoder=encoder, candidate_k=int(cfg.get("candidate_k", 30))
    )
    pub_cand_k = int(cfg.get("public_candidate_k", 8))
    public_hybrid = HybridRetriever.from_disk(
        REPO / cfg["public_index"], encoder=encoder, candidate_k=pub_cand_k
    )
    print(f"[Stage 1] Loaded in {time.perf_counter()-t0:.1f}s. Retrieving candidates...", flush=True)

    t_ret = time.perf_counter()
    records = []
    for idx, item in enumerate(questions, 1):
        q = item["question"]
        i_docs = internal.retrieve(q, top_k=3)
        p_cands = public_hybrid.retrieve(q, top_k=pub_cand_k)
        i_ev = evidence_bundle(i_docs, "I", "internal")
        a2_msgs = make_messages(q, i_ev)
        records.append({
            **item,
            "i_ids": [f"I{k}" for k in range(1, len(i_docs) + 1)],
            "a2_user": a2_msgs[1]["content"],
            "p_candidates": [
                {
                    "id": d.id,
                    "title": d.title,
                    "content": d.content,
                    "passage_body": passage_body(d),
                    "metadata": d.metadata,
                }
                for d in p_cands
            ],
        })
        if idx % 200 == 0 or idx == len(questions):
            print(f"  [Stage 1] {idx}/{len(questions)} ({time.perf_counter()-t_ret:.1f}s)", flush=True)

    CAND_PATH.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(f"[Stage 1 DONE] Saved {len(records)} candidate bundles in {time.perf_counter()-t0:.1f}s", flush=True)


def _format_pub_block(context_id: str, doc: dict) -> str:
    meta = dict(doc.get("metadata") or {})
    source = str(meta.get("source") or "").strip().lower()
    pmid = str(meta.get("pmid") or "").strip()
    doc_id = str(meta.get("document_id") or doc.get("id") or "").strip()
    if not pmid and doc_id.startswith("PMID-"):
        pmid = doc_id.split("PMID-", 1)[1]
    if not source and pmid:
        source = "pubmed"
    title = str(doc.get("title") or meta.get("title") or "Tài liệu công khai").strip()
    heading_path = meta.get("heading_path") or []
    content = str(doc.get("content") or "").strip()
    if source == "pubmed":
        heading = f"Tóm tắt bài báo (Abstract) - PMID: {pmid}" if pmid else "Tóm tắt bài báo (Abstract)"
        source_url = str(meta.get("source_url") or (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else "https://pubmed.ncbi.nlm.nih.gov/")).strip()
        body = str(meta.get("full_abstract") or "").strip() or content
    else:
        if isinstance(heading_path, list) and heading_path:
            tail = heading_path[1:] if len(heading_path) > 1 and str(heading_path[0]).strip() == title else heading_path
            heading = " > ".join(str(x).strip() for x in tail if str(x).strip()) or "Nội dung trích xuất"
        else:
            heading = str(meta.get("heading") or meta.get("section") or "Nội dung trích xuất").strip()
        source_url = str(meta.get("source_url") or doc_id or "").strip()
        body = content
    return f"[{context_id}]\nTên tài liệu: {title}\nMục: {heading}\nNguồn: {source_url}\nNội dung:\n{body}"


def run_rerank():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    t0 = time.perf_counter()
    cfg = json.loads((REPO / "config/assistant_local.json").read_text("utf-8"))["knowledge"]
    min_logit = float(cfg.get("public_min_rerank_logit", 0.4))
    records = json.loads(CAND_PATH.read_text("utf-8"))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    directory = REPO / "data/models/BAAI--bge-reranker-v2-m3/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    print(f"[Stage 2] Loading reranker on {device} ({dtype}) from {directory}...", flush=True)
    tok = AutoTokenizer.from_pretrained(str(directory), local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False, dtype=dtype
    ).to(device).eval()

    out = []
    empty_p = 0
    bs = 16 if device == "cuda" else 4
    t_rr = time.perf_counter()
    for idx, rec in enumerate(records, 1):
        q = rec["question"]
        cands = rec["p_candidates"]
        scores = []
        for off in range(0, len(cands), bs):
            batch = cands[off : off + bs]
            texts = [c["passage_body"] for c in batch]
            enc = tok([q] * len(texts), texts, padding=True, truncation="only_second", max_length=512, return_tensors="pt")
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.inference_mode():
                logits = model(**enc).logits.view(-1).float().cpu().tolist()
            scores.extend(logits)

        ranked = sorted(zip(cands, scores), key=lambda x: -x[1])
        kept = [c for c, sc in ranked if sc >= min_logit][:3]
        if kept:
            blocks = [_format_pub_block(f"P{k}", c) for k, c in enumerate(kept, 1)]
            a3_user = f"Câu hỏi: {q.strip()}\n\nTài liệu:\n" + "\n".join(blocks)
        else:
            empty_p += 1
            a3_user = ""
        out.append({
            "a4_id": rec["a4_id"],
            "split": rec["split"],
            "family_id": rec["family_id"],
            "question": q,
            "i_ids": rec["i_ids"],
            "p_ids": [f"P{k}" for k in range(1, len(kept) + 1)],
            "a2_user": rec["a2_user"],
            "a3_user": a3_user,
        })
        if idx % 200 == 0 or idx == len(records):
            print(f"  [Stage 2] {idx}/{len(records)} ({time.perf_counter()-t_rr:.1f}s) empty_p={empty_p}", flush=True)

    raw = json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8")
    OUT_PATH.write_bytes(raw)
    OUT_GZ.write_bytes(gzip.compress(raw, compresslevel=6))
    print(
        f"[Stage 2 DONE] {len(out)} pairs (with_public={len(out)-empty_p}, empty_public={empty_p}) "
        f"in {time.perf_counter()-t0:.1f}s | gz={OUT_GZ.stat().st_size/1e6:.2f}MB",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["candidates", "rerank"], required=True)
    args = ap.parse_args()
    if args.stage == "candidates":
        run_candidates()
    else:
        run_rerank()


if __name__ == "__main__":
    main()
