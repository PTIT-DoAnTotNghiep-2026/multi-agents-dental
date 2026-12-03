"""Strict turn-by-turn agent fault attribution across A1, Retrieval_Internal, Retrieval_Public, A2, A3, A4.

Audits every non-`tot` turn (kem, trung_binh, kha_con_san) PLUS any turn where A2 or A3 refused,
giving the evaluator model the full trace (parents, rerank_logits, agent outputs, strict_audit findings)
so we know precisely WHICH component caused each flaw and whether fine-tuning vs code/corpus fixes it.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
from src.training.coarena_client import CoarenaClient  # noqa: E402

PROMPT = """Bạn là kỹ sư trưởng đánh giá hệ thống RAG Multi-Agent Nha khoa gồm 6 thành phần:
- A1 (Qwen3-1.7B): giải tham chiếu câu hỏi đa lượt (`a1_resolved_request`) + guardrail chọn `retrieval_query`.
- Retrieval_Internal: tìm Parent nội bộ (`[I1..I3]`, kèm `rerank_logit`). Lỗi nếu kéo nhầm bài rác hoặc bỏ rơi bài đúng có trong kho.
- Retrieval_Public: tìm BYT (`[P1..P3]`, kèm `rerank_logit`) / PubMed. Lỗi nếu kéo nhầm bài BYT (vd viêm quanh răng thay vì viêm lợi) hoặc không kích hoạt PubMed khi cần.
- A2 (Qwen3-4B): đọc CHỈ `[I1..I3]` để trả lời phần nội bộ. Lỗi nếu (a) từ chối sai dù `[I1..I3]` có dữ kiện rõ, (b) bỏ sót ý quan trọng có trong `[I1..I3]`, (c) gộp nhầm bệnh/bịa/sai trích dẫn `[Ix]`.
- A3 (Qwen3-4B): đọc CHỈ `[P1..P3]` để bổ sung. Lỗi tương tự A2 trên phạm vi `[P1..P3]`.
- A4 (Qwen3-4B): chỉ tổng hợp câu trả lời A2 và A3 (hoặc bypass nếu chỉ có 1 nguồn). Lỗi nếu (a) đánh rơi ý A2/A3 đã viết, (b) gộp nhầm/tự chế/lặp nặng khi hợp nhất, (c) không xử lý phần từ chối đúng của nguồn kia khi nguồn này đã trả lời.
- Corpus_Gap: cả A1 & Retrieval đều hợp lý nhưng kho thực sự không có tài liệu đủ sâu/chuyên biệt.

Dựa vào toàn bộ trace thật của 1 lượt bên dưới (gồm các câu trước, câu hỏi, `a1_resolved_request`, `retrieval_query`, danh sách `internal_evidence` + `rerank_logit`, kết quả `a2_text`, `public_evidence` + `rerank_logit`, `a3_text`, `final_answer`, và kết quả `strict_audit`), hãy quy kết lỗi CHÍNH XÁC từng thành phần!

Trả về ĐÚNG 1 JSON object hợp lệ:
{
  "primary_culprit": "A1" | "Retrieval_Internal" | "Retrieval_Public" | "A2" | "A3" | "A4" | "Corpus_Gap" | "None",
  "secondary_culprits": ["..."],
  "a1_verdict": "1 câu ngắn tiếng Việt: OK hoặc chỉ rõ A1 sai gì",
  "retrieval_verdict": "1 câu ngắn tiếng Việt: OK hoặc chỉ rõ Retrieval kéo đúng/sai bài nào (nêu mã bài + rerank_logit nếu có)",
  "a2_verdict": "1 câu ngắn tiếng Việt: OK hoặc chỉ rõ A2 từ chối sai/sót ý/gộp nhầm gì dựa vào [Ix]",
  "a3_verdict": "1 câu ngắn tiếng Việt: OK hoặc chỉ rõ A3 sai/sót gì dựa vào [Px]",
  "a4_verdict": "1 câu ngắn tiếng Việt: OK (hoặc bypass) hoặc chỉ rõ A4 làm hỏng/lặp/rớt gì khi tổng hợp",
  "needs_finetune": "A2" | "A1" | "A3" | "A4" | "code_only" | "corpus_only" | "none",
  "exact_failure_pattern": "Nhãn <= 120 ký tự mô tả đúng bản chất lỗi để làm action item"
}"""


def run_one(client: CoarenaClient, item: dict[str, Any]) -> dict[str, Any]:
    t = item["turn"]
    sa = item["strict_audit"]
    payload = {
        "conv_id": item["conv_id"],
        "turn": t["turn"],
        "prior_user_turns": item["prior"],
        "user_message": t["user_message"],
        "a1_resolved_request": t["a1"].get("resolved_request"),
        "retrieval_query": t["retrieval"].get("query"),
        "retrieval_strategy": t["retrieval"].get("strategy"),
        "internal_evidence": [
            {
                "id": e["evidence_id"],
                "parent_id": e["chunk_id"],
                "rerank_logit": e.get("rerank_logit"),
                "token_count": e.get("token_count"),
                "title": e["title"],
                "content": e["content"],
            }
            for e in (t.get("internal_evidence") or [])
        ],
        "a2_status": t["a2"].get("status"),
        "a2_text": t["a2"].get("text") or "",
        "public_evidence": [
            {
                "id": e["context_id"],
                "doc_id": e["id"],
                "source": e.get("source"),
                "rerank_logit": e.get("rerank_logit"),
                "title": e["title"],
                "content": e.get("full_abstract") or e["content"],
            }
            for e in (t.get("public_evidence") or [])
        ],
        "a3_status": t["a3"].get("status"),
        "a3_text": t["a3"].get("text") or "",
        "a4_status": t["a4"].get("status"),
        "a4_bypass": t["a4"].get("single_source_bypass"),
        "final_answer": (t.get("final_answer") or "").split("\nNguồn tài liệu:")[0].strip(),
        "strict_audit": {
            "grade": sa["grade"],
            "scores": f"{sa['faithfulness']}/{sa['completeness']}/{sa['clarity']}",
            "root_causes": sa["root_causes"],
            "critique": sa["concise_critique"],
        },
    }
    parsed, _ = client.chat_json(
        [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        model="gemini-3-8-flash",
        fallback_model="gemini-3-8-flash",
        temperature=0.0,
        max_tokens=1000,
        max_retries=8,
    )
    return {
        "conv_id": item["conv_id"],
        "turn": t["turn"],
        "grade": sa["grade"],
        "scores": f"{sa['faithfulness']}/{sa['completeness']}/{sa['clarity']}",
        **parsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--audit-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--out-summary", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=19)
    args = parser.parse_args()

    data = json.loads(args.input.read_text("utf-8"))
    sa_map = {(r["conv_id"], r["turn"]): r for r in (json.loads(l) for l in args.audit_jsonl.read_text("utf-8").splitlines() if l.strip())}

    items = []
    for c in data["conversations"]:
        prior: list[str] = []
        for t in c["turns"]:
            sa = sa_map[(c["conv_id"], t["turn"])]
            a2s, a3s = t["a2"].get("status"), t["a3"].get("status")
            if sa["grade"] in ("kem", "trung_binh", "kha_con_san") or (sa["grade"] != "handoff_dung" and (a2s == "insufficient_evidence" or a3s == "insufficient_evidence")):
                items.append({"conv_id": c["conv_id"], "prior": list(prior), "turn": t, "strict_audit": sa})
            prior.append(t["user_message"])

    client = CoarenaClient(primary_model="gemini-3-8-flash", fallback_model="gemini-3-8-flash", rpm_per_key=28, timeout=90.0)
    print(f"Agent fault attribution starting: turns={len(items)} | keys={len(client.keys)}", flush=True)
    t0 = time.perf_counter()
    results = []
    try:
        with ThreadPoolExecutor(max_workers=min(args.workers, len(client.keys))) as pool:
            futs = [pool.submit(run_one, client, it) for it in items]
            for fut in as_completed(futs):
                results.append(fut.result())
    finally:
        client.close()

    results.sort(key=lambda r: (r["conv_id"], r["turn"]))
    args.out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results) + "\n", encoding="utf-8")

    summary = {
        "audited_turns": len(results),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "primary_culprit_all": dict(Counter(r["primary_culprit"] for r in results).most_common()),
        "primary_culprit_kem": dict(Counter(r["primary_culprit"] for r in results if r["grade"] == "kem").most_common()),
        "primary_culprit_trung_binh": dict(Counter(r["primary_culprit"] for r in results if r["grade"] == "trung_binh").most_common()),
        "needs_finetune_all": dict(Counter(r["needs_finetune"] for r in results if r["grade"] in ("kem", "trung_binh", "kha_con_san")).most_common()),
        "needs_finetune_kem": dict(Counter(r["needs_finetune"] for r in results if r["grade"] == "kem").most_common()),
    }
    args.out_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ATTRIBUTION SUMMARY:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
