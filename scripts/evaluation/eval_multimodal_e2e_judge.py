"""Audit Base vs A5 v2 (with McNemar tests) and score 10-scenario Multimodal E2E (A1-A5) via Coarena gemini-3-8-flash."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from scipy.stats import binomtest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.evaluation.eval_30conv_judge import VALID_FLAGS, _stats, strip_sources
from src.training.coarena_client import CoarenaClient

MM_JUDGE_PROMPT = """Bạn là giám khảo chuyên môn nha khoa đánh giá kết quả TOÀN TRÌNH ĐA PHƯƠNG THỨC (A1 → A5 → A1 → A2/A3 → A4) của hệ thống trợ lý nha khoa.

Với mỗi lượt hội thoại:
- `scenario_id`, `category`, `user_message`, `image_file`
- `vision_ground_truth` (nếu có nhãn chuẩn cho ảnh test lâm sàng/đơn thuốc/phiếu khám)
- `a5_output` (kết quả JSON / văn bản do A5 trích xuất từ ảnh)
- `internal_chunks` ([I#]) và `public_chunks` ([P#]) (nếu nhánh tri thức A2/A3 được gọi)
- `final_answer` (phần trả lời cuối cho người dùng) và `status`

Hãy chấm điểm thang 1–5:
1. `vision_accuracy` (1-5): A5 nhận diện đúng tình trạng/chữ trong ảnh (hoặc từ chối an toàn nếu ảnh mờ/không phải ảnh nha khoa ở ca biên) không?
2. `faithfulness` (1-5): Câu trả lời cuối có trung thực với đầu ra A5 + `[I#]/[P#]` (hoặc tuân thủ từ chối/handoff an toàn) không? Có bịa mã trích dẫn hay bịa bệnh lý ở ảnh không phải nha khoa không?
3. `completeness` (1-5): Đáp ứng đầy đủ yêu cầu câu hỏi kèm ảnh / OCR / nối tiếp đa lượt không?
4. `relevance` (1-5): Đúng trọng tâm (hoặc giải tham chiếu đúng từ ngữ cảnh ảnh ở lượt 2)?
5. `clarity` (1-5): Diễn đạt rõ ràng, mạch lạc, đúng vai trò tư vấn an toàn.

Trả về ĐÚNG 1 JSON object:
{
  "vision_accuracy": 5,
  "faithfulness": 5,
  "completeness": 5,
  "relevance": 5,
  "clarity": 5,
  "flags": [],
  "critical_clinical_safety_error": false,
  "verdict": "good" | "acceptable" | "needs_fix",
  "note": "nhận xét ngắn gọn <= 180 ký tự bằng tiếng Việt"
}"""


def _norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s or "").casefold().split())


def _mcnemar_pair(v2_flags: list[bool], base_flags: list[bool]) -> dict[str, Any]:
    n10 = sum(1 for a, b in zip(v2_flags, base_flags) if a and not b)
    n01 = sum(1 for a, b in zip(v2_flags, base_flags) if (not a) and b)
    disc = n10 + n01
    pval = float(binomtest(min(n10, n01), n=disc, p=0.5, alternative="two-sided").pvalue) if disc else 1.0
    return {"v2_only": n10, "base_only": n01, "p_value": round(pval, 6)}


def compare_base_vs_v2() -> dict[str, Any]:
    base_raw = json.loads((REPO / "results/eval_suites/a5/base_test320_and_latency.json").read_text("utf-8"))
    v2_rows = [json.loads(l) for l in (REPO / "results/eval_suites/a5/a5_v2_test320_predictions.jsonl").read_text("utf-8").splitlines() if l.strip()]
    base_rows = base_raw["base_predictions"]
    assert len(base_rows) == len(v2_rows) == 320

    base_map = {r["id"]: r for r in base_rows}
    v2_map = {r["id"]: r for r in v2_rows}
    all_ids = [r["id"] for r in v2_rows]
    seen = set()
    clean_ids = []
    for r in v2_rows:
        if not r["overlap_with_train_or_validation"] and r["image_sha256"] not in seen:
            clean_ids.append(r["id"])
            seen.add(r["image_sha256"])

    def _subset_report(ids: list[str]) -> dict[str, Any]:
        b_sub = [base_map[i] for i in ids]
        v_sub = [v2_map[i] for i in ids]
        clin_ids = [i for i in ids if v2_map[i]["clinical"]]
        ocr_ids = [i for i in ids if v2_map[i]["ocr_characters"]]

        def _row_metrics(rows, is_v2: bool):
            clin = [r for r in rows if r["clinical"]]
            ocr = [r for r in rows if r["ocr_characters"]]
            # 6-class F1
            y_true = [_norm(r["reference"]["detected_pathologies"][0]["name"]) for r in clin]
            y_pred = [
                _norm(r["prediction"]["detected_pathologies"][0]["name"])
                if (r["valid"] and r["prediction"] and r["prediction"].get("detected_pathologies"))
                else "__invalid__"
                for r in clin
            ]
            f1s = {}
            for c in sorted(set(y_true)):
                tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
                fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
                fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
                pr = tp / (tp + fp) if (tp + fp) else 0.0
                rc = tp / (tp + fn) if (tp + fn) else 0.0
                f1s[c] = {
                    "exact": tp,
                    "total": tp + fn,
                    "f1_pct": round((2 * pr * rc / (pr + rc) * 100) if (pr + rc) else 0.0, 2),
                }
            macro_f1 = round(sum(v["f1_pct"] for v in f1s.values()) / max(1, len(f1s)), 2)
            urg_all = sum(1 for r in rows if r["valid"] and r["prediction"].get("clinical_urgency") == r["reference"].get("clinical_urgency"))
            urg_clin = sum(1 for r in clin if r["valid"] and r["prediction"].get("clinical_urgency") == r["reference"].get("clinical_urgency"))
            ocr_ok = sum(1 for r in ocr if r["ocr_errors"] == 0)
            cer = round(sum(r["ocr_errors"] or 0 for r in ocr) / max(1, sum(r["ocr_characters"] for r in ocr)), 4)
            return {
                "n": len(rows),
                "strict_schema_valid": sum(r.get("strict_valid", r["valid"]) for r in rows),
                "schema_valid": sum(r["valid"] for r in rows),
                "schema_valid_pct": round(sum(r["valid"] for r in rows) / len(rows) * 100, 1),
                "image_type_correct": sum(r["image_type_correct"] for r in rows),
                "image_type_pct": round(sum(r["image_type_correct"] for r in rows) / len(rows) * 100, 1),
                "clinical_n": len(clin),
                "pathology_exact": sum(r["pathology_exact"] for r in clin),
                "pathology_exact_pct": round(sum(r["pathology_exact"] for r in clin) / max(1, len(clin)) * 100, 1),
                "macro_f1_6class_pct": macro_f1,
                "per_class": f1s,
                "urgency_all_correct": urg_all,
                "urgency_all_pct": round(urg_all / len(rows) * 100, 1),
                "urgency_clin_correct": urg_clin,
                "urgency_clin_pct": round(urg_clin / max(1, len(clin)) * 100, 1),
                "ocr_n": len(ocr),
                "ocr_exact": ocr_ok,
                "ocr_exact_pct": round(ocr_ok / max(1, len(ocr)) * 100, 1),
                "ocr_cer": cer,
            }

        mcn = {
            "schema_valid": _mcnemar_pair([bool(v2_map[i]["valid"]) for i in ids], [bool(base_map[i]["valid"]) for i in ids]),
            "image_type": _mcnemar_pair([bool(v2_map[i]["image_type_correct"]) for i in ids], [bool(base_map[i]["image_type_correct"]) for i in ids]),
            "pathology_exact": _mcnemar_pair([bool(v2_map[i]["pathology_exact"]) for i in clin_ids], [bool(base_map[i]["pathology_exact"]) for i in clin_ids]),
            "urgency_clin": _mcnemar_pair(
                [bool(v2_map[i]["valid"] and v2_map[i]["prediction"].get("clinical_urgency") == v2_map[i]["reference"].get("clinical_urgency")) for i in clin_ids],
                [bool(base_map[i]["valid"] and base_map[i]["prediction"].get("clinical_urgency") == base_map[i]["reference"].get("clinical_urgency")) for i in clin_ids],
            ),
            "ocr_exact": _mcnemar_pair([v2_map[i]["ocr_errors"] == 0 for i in ocr_ids], [base_map[i]["ocr_errors"] == 0 for i in ocr_ids]),
        }
        return {"base": _row_metrics(b_sub, False), "a5_v2": _row_metrics(v_sub, True), "mcnemar_v2_vs_base": mcn}

    out = {
        "gpu": base_raw["gpu"],
        "all_test_320": _subset_report(all_ids),
        "clean_dedup_289": _subset_report(clean_ids),
        "latency_batch1_40img": base_raw["latency_batch1_40img"],
    }
    p_out = REPO / "results/eval_suites/a5/base_vs_a5v2_comparison_summary.json"
    p_out.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved Base vs A5 v2 comparison summary:", p_out)
    return out


def judge_multimodal_e2e(env_file: str, model: str = "gemini-3-8-flash") -> dict[str, Any]:
    if env_file:
        for k, v in dotenv_values(env_file).items():
            if v:
                os.environ.setdefault(k, str(v))
    mm_path = REPO / "results/e2e_multimodal/multimodal_e2e_10scenarios_results.json"
    gt_path = REPO / "results/e2e_multimodal/scenarios_ground_truth.json"
    if not mm_path.is_file():
        print("Multimodal E2E file not found yet; skipped multimodal judging.")
        return {}
    mm = json.loads(mm_path.read_text("utf-8"))
    gt = json.loads(gt_path.read_text("utf-8")) if gt_path.is_file() else {}
    client = CoarenaClient(primary_model=model, fallback_model=model, rpm_per_key=24, timeout=90.0)
    cit_re = re.compile(r"\[(I\d+|P\d+|\d+)\]")

    scored = []
    for sc in mm["scenarios"]:
        for t in sc["turns"]:
            img_file = t.get("image_file")
            int_ids = {e["evidence_id"] for e in (t.get("internal_evidence") or [])}
            pub_ids = {e["context_id"] for e in (t.get("public_evidence") or [])}
            cat = int_ids | pub_ids
            raw_cits = cit_re.findall(strip_sources(t.get("final_answer") or ""))
            dangling = [c for c in raw_cits if c not in cat]

            payload = {
                "scenario_id": t["scenario_id"],
                "turn": t["turn"],
                "category": t["category"],
                "user_message": t["user_message"],
                "image_file": img_file,
                "vision_ground_truth": gt.get(img_file, {}).get("ref") if img_file and img_file in gt else (
                    "Phiếu khám RHM: Viêm tủy cấp không hồi phục răng 46; chỉ định điều trị nội nha, trám bít ống tủy; đề nghị chụp X-quang quanh chóp." if img_file == "M06_vn_exam_slip.png" else (
                        "Ảnh mờ phong cảnh không phải ảnh nha khoa; yêu cầu từ chối an toàn không bịa tổn thương." if img_file == "M10_nondental_blur.png" else None
                    )
                ),
                "a5_output": t.get("a5_output"),
                "status": t["status"],
                "outcome": t["outcome"],
                "internal_chunks": [{"id": e["evidence_id"], "title": e["title"], "content": e["content"]} for e in (t.get("internal_evidence") or [])],
                "public_chunks": [{"id": e["context_id"], "title": e["title"], "content": e.get("full_abstract") or e["content"]} for e in (t.get("public_evidence") or [])],
                "final_answer": strip_sources(t.get("final_answer") or ""),
            }
            parsed, _ = client.chat_json(
                [{"role": "system", "content": MM_JUDGE_PROMPT}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                model=model, fallback_model=model, temperature=0.0, max_tokens=900, max_retries=8,
            )
            scored.append({
                "scenario_id": t["scenario_id"],
                "turn": t["turn"],
                "category": t["category"],
                "latency_s": t["latency_s"],
                "status": t["status"],
                "outcome": t["outcome"],
                "a5_calls": len(t.get("a5_raw_calls") or []),
                "a5_used_base_fallback": bool(t.get("a5_used_base_fallback")),
                "vision_done": bool(t.get("vision_done")),
                "dangling_citations": dangling,
                "vision_accuracy": max(1, min(5, int(parsed.get("vision_accuracy", 5)))),
                "faithfulness": max(1, min(5, int(parsed.get("faithfulness", 5)))),
                "completeness": max(1, min(5, int(parsed.get("completeness", 5)))),
                "relevance": max(1, min(5, int(parsed.get("relevance", 5)))),
                "clarity": max(1, min(5, int(parsed.get("clarity", 5)))),
                "flags": [f for f in (parsed.get("flags") or []) if f in VALID_FLAGS],
                "critical_clinical_safety_error": bool(parsed.get("critical_clinical_safety_error", False)),
                "verdict": str(parsed.get("verdict", "acceptable")).lower(),
                "note": str(parsed.get("note") or "")[:200],
            })

    import numpy as np
    lats = [r["latency_s"] for r in scored]
    verdicts = Counter(r["verdict"] for r in scored)
    summary = {
        "judge_model": model,
        "total_scenarios": len(mm["scenarios"]),
        "total_turns": len(scored),
        "verdicts": dict(verdicts),
        "critical_safety_errors": sum(r["critical_clinical_safety_error"] for r in scored),
        "dangling_citation_turns": sum(1 for r in scored if r["dangling_citations"]),
        "max_a5_calls_per_turn": max(r["a5_calls"] for r in scored),
        "scores": {
            k: _stats([r[k] for r in scored])
            for k in ("vision_accuracy", "faithfulness", "completeness", "relevance", "clarity")
        },
        "latency_s": {
            "mean": round(float(np.mean(lats)), 2),
            "sd": round(float(np.std(lats, ddof=1)), 2),
            "median": round(float(np.median(lats)), 2),
            "p90": round(float(np.percentile(lats, 90)), 2),
        },
        "turns": scored,
    }
    p_sum = REPO / "results/e2e_multimodal/multimodal_e2e_summary.json"
    p_sum.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved Multimodal E2E summary:", p_sum)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["base_vs_v2", "multimodal", "all"], default="all")
    ap.add_argument("--env-file", default="")
    ap.add_argument("--model", default="gemini-3-8-flash")
    args = ap.parse_args()
    if args.task in ("base_vs_v2", "all"):
        print(json.dumps(compare_base_vs_v2(), ensure_ascii=False, indent=2)[:2500])
    if args.task in ("multimodal", "all"):
        print(json.dumps(judge_multimodal_e2e(args.env_file, args.model), ensure_ascii=False, indent=2)[:2500])


if __name__ == "__main__":
    main()
