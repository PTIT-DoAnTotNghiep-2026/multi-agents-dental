"""Stage 2: Generate teacher <think> + cited Vietnamese clinical answers for A2 v4 bundles via CoArena,
enforcing 100% deterministic parser, Qwen3-4B token length (<=6144 total, <=450 think), and rejected-source gates.
"""
from __future__ import annotations

import os

import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
OUT = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a2_dataset_v4_parent_child")
QWEN_DIR = REPO / "data/models/Qwen--Qwen3-4B/1cfa9a7208912126459214e8b04321603b3df60c"
sys.path.insert(0, str(REPO))

from src.agents.contracts import Evidence  # noqa: E402
from src.agents.internal_answer import (  # noqa: E402
    THINKING_V2_SYSTEM_PROMPT,
    extract_thinking_answer,
    make_messages,
    parse_answer,
)
from src.training.coarena_client import CoarenaClient  # noqa: E402

MAX_TOTAL_TOKENS = 6144
MAX_THINK_TOKENS = 450

_FOREIGN_SCRIPT_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_PUB_CITE_RE = re.compile(r"\[P\d+", re.IGNORECASE)
_THINK_REJECT_LINE_RE = re.compile(r"(?im)^.*\[(I\d+)\].*?(?:loại\b|không liên quan|lệch khía cạnh|sai đối tượng).*$")


TEACHER_SYSTEM = """Bạn là bác sĩ Răng Hàm Mặt chuyên tạo dữ liệu huấn luyện chuẩn mực cho Agent 2 (đọc tài liệu nội bộ [I1..I3]).
NHIỆM VỤ: Tạo cặp {"thinking": "...", "answer": "..."} tuân thủ TUYỆT ĐỐI giao thức a2_thinking_v2:

1. QUY TẮC CHO `thinking` (NGẮN GỌN <= 350 TỪ, CHẶT CHẼ):
   - Bước 1: Tách các ý cần trả lời của câu hỏi (nếu có câu hỏi trước để hiểu chủ đề thì dùng để hiểu đúng ngữ cảnh).
   - Bước 2: Duyệt TỪNG đoạn `[I1]`, `[I2]`, `[I3]` theo đúng mẫu:
     `- [I1]: Chọn - <tóm tắt ngắn dữ kiện khớp>` hoặc `- [I1]: Loại - <lý do ngắn: lệch bệnh / khác lứa tuổi răng sữa-vĩnh viễn / khác vật liệu / ngoài phạm vi>`.
   - Bước 3: Kết luận chọn đoạn nào và phần nào tài liệu chưa đề cập (nếu có).
   - LƯU Ý: Mọi `[Ix]` đã ghi `Loại` trong `thinking` thì TUYỆT ĐỐI KHÔNG dùng làm trích dẫn trong `answer` (trừ trường hợp từ chối toàn bộ và tóm tắt ngắn phạm vi).

2. QUY TẮC CHO `answer`:
   - Chỉ sử dụng kiến thức từ các `[Ix]` đã `Chọn`; KHÔNG bịa thêm ngoài văn bản; KHÔNG dùng `[P1..P3]`; KHÔNG lẫn chữ Hán/Nhật/Hàn.
   - ĐỐI CHIẾU NGUYÊN VĂN các đoạn đã chọn để giữ ĐẦY ĐỦ: các bước kỹ thuật, phân loại, tiêu chí, điều kiện áp dụng, đối tượng, ngoại lệ, con số, đơn vị; gắn `[Ix]` ngay sau thông tin tương ứng (ví dụ `... [I1].` hoặc `... [I1, I2].`).
   - Hành văn tiếng Việt y khoa tự nhiên, mạch lạc, bố cục rõ ràng, KHÔNG lặp ý nguyên văn giữa các mục.
   - CHỐNG TỪ CHỐI OAN:
     * Nếu câu hỏi dùng từ đồng nghĩa (vd `viêm nướu`/`viêm lợi`, `vôi răng`/`cao răng`, `hàn`/`trám`, `nhiệt miệng`/`loét áp-tơ`, `chỉnh nha`/`niềng răng`) -> phải trả lời bình thường từ `[Ix]`.
     * Nếu tài liệu ghi rõ "chưa rõ nguyên nhân" hoặc nêu nguyên tắc điều trị chung -> phải nêu rõ đúng thông tin đó kèm `[Ix]`, KHÔNG được từ chối.
   - Nếu là câu hỏi 2 vế mà tài liệu chỉ đủ 1 vế (`partial_two_part_answer`): trả lời ĐẦY ĐỦ vế có căn cứ `[Ix]`, rồi tách riêng 1 câu cuối nêu rõ phần còn thiếu (không gắn `[Ix]` cho câu báo thiếu đó).
   - Chỉ từ chối hoàn toàn (`clean_refusal_off_topic`) khi tài liệu thực sự không trả lời được trọng tâm câu hỏi: từ chối lịch sự, nêu ngắn gọn phạm vi hiện có và ghi rõ trong `thinking` là từ chối hoàn toàn.

Trả về ĐÚNG 1 JSON object hợp lệ:
{"thinking": "...", "answer": "..."}"""


def validate_candidate(
    row: dict[str, Any],
    evs: list[Evidence],
    thinking: str,
    answer: str,
    tok: Any,
    user_messages: list[dict[str, str]],
) -> tuple[bool, str, dict[str, Any]]:
    th = (thinking or "").strip()
    ans = (answer or "").strip()
    if not th or not ans:
        return False, "thinking hoặc answer rỗng", {}
    if _PUB_CITE_RE.search(th) or _PUB_CITE_RE.search(ans):
        return False, "lẫn trích dẫn [Px]", {}
    if _FOREIGN_SCRIPT_RE.search(th) or _FOREIGN_SCRIPT_RE.search(ans):
        return False, "lọt ký tự CJK/Kana/Hangul", {}

    raw_combined = f"<think>\n{th}\n</think>\n\n{ans}"
    try:
        ex_th, ex_ans = extract_thinking_answer(raw_combined)
        parsed = parse_answer(ex_ans, evs, thinking_mode=True, thinking_text=ex_th)
    except Exception as exc:
        return False, f"parse_answer lỗi: {exc}", {}

    sg = row["sample_group"]
    if sg == "clean_refusal_off_topic" and parsed.status != "insufficient_evidence":
        return False, f"nhóm clean_refusal_off_topic phải ra status=insufficient_evidence, nhận {parsed.status}", {}
    if sg == "partial_two_part_answer" and parsed.status != "partial":
        return False, f"nhóm partial_two_part_answer phải ra status=partial, nhận {parsed.status}", {}
    if sg in (
        "multi_parent_deep_synthesis",
        "direct_long_parent_full",
        "cross_doc_entity_isolation",
        "synonym_and_uncertainty_anti_false_refusal",
        "conversational_followup_resolved",
    ) and parsed.status == "insufficient_evidence":
        return False, f"nhóm {sg} không được từ chối hoàn toàn (insufficient_evidence)", {}

    # Check rejected-[Ix] leak into factual answer
    rejected_ids: set[str] = set()
    for m in _THINK_REJECT_LINE_RE.finditer(ex_th):
        line = m.group(0)
        if not re.search(r"\bchọn\b", line, re.IGNORECASE):
            for tag in re.findall(r"\[(I\d+)\]", line):
                rejected_ids.add(tag)
    if parsed.status != "insufficient_evidence" and rejected_ids:
        used_ids = {c.evidence_id for c in parsed.citations}
        leaked = rejected_ids & used_ids
        if leaked:
            return False, f"đoạn {sorted(leaked)} bị ghi Loại trong <think> nhưng vẫn trích dẫn trong answer", {}

    think_tok_len = len(tok.encode(ex_th, add_special_tokens=False))
    if think_tok_len > MAX_THINK_TOKENS:
        return False, f"<think> quá dài ({think_tok_len} > {MAX_THINK_TOKENS} tokens); hãy rút gọn <think>", {}

    full_msgs = [
        user_messages[0],
        user_messages[1],
        {"role": "assistant", "content": raw_combined},
    ]
    total_tok_len = len(tok.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False))
    if total_tok_len > MAX_TOTAL_TOKENS:
        return False, f"tổng số token {total_tok_len} > {MAX_TOTAL_TOKENS}; hãy viết súc tích hơn", {}

    meta = {
        "status": parsed.status,
        "think_tokens": think_tok_len,
        "total_tokens": total_tok_len,
        "used_citations": [c.evidence_id for c in parsed.citations],
        "rejected_in_think": sorted(rejected_ids),
    }
    return True, "ok", meta


def generate_one_sample(client: CoarenaClient, tok: Any, tok_lock: threading.Lock, bundle: dict[str, Any]) -> dict[str, Any] | None:
    evs = [Evidence.model_validate(e) for e in bundle["evidence"]]
    history = [{"role": "user", "content": bundle["prior_question"]}] if bundle.get("prior_question") else None
    msgs = make_messages(bundle["question"], evs, history=history)
    msgs[0] = {"role": "system", "content": THINKING_V2_SYSTEM_PROMPT}

    hint = f"Loại bài mẫu: {bundle['sample_group']}."
    base_user_content = f"{hint}\n\n{msgs[1]['content']}"
    feedback = ""

    for attempt in range(3):
        user_prompt = base_user_content if not feedback else f"{base_user_content}\n\n[SỬA LỖI LẦN TRƯỚC: {feedback}]"
        try:
            parsed_json, model_used = client.chat_json(
                [
                    {"role": "system", "content": TEACHER_SYSTEM},
                    {"role": "user", "content": user_prompt},
                ],
                model="gemini-3-8-flash",
                fallback_model="deepseek-v4-1-flash-1017",
                temperature=0.25 if attempt == 0 else 0.15,
                max_tokens=2600,
                max_retries=6,
            )
        except Exception as exc:
            feedback = f"API error: {exc}"
            continue

        th = str(parsed_json.get("thinking") or "").strip()
        ans = str(parsed_json.get("answer") or "").strip()
        with tok_lock:
            ok, reason, meta = validate_candidate(bundle, evs, th, ans, tok, msgs)
        if ok:
            assistant_content = f"<think>\n{th}\n</think>\n\n{ans}"
            return {
                "sample_id": bundle["sample_id"],
                "split": bundle["split"],
                "sample_group": bundle["sample_group"],
                "seed_parent_id": bundle["seed_parent_id"],
                "seed_book": bundle["seed_book"],
                "domain": "dental",
                "origin": "internal_v4_parent_child",
                "n_sources": bundle["n_sources"],
                "total_e5_tokens": bundle["total_e5_tokens"],
                "max_eval_cosine": bundle["max_eval_cosine"],
                "question": bundle["question"],
                "prior_question": bundle.get("prior_question", ""),
                "retrieval_query": bundle["retrieval_query"],
                "evidence_ids": [e.chunk_id for e in evs],
                "rerank_logits": [e.metadata.get("retrieval", {}).get("rerank_logit") for e in evs],
                "model_used": model_used,
                "attempts": attempt + 1,
                **meta,
                "messages": [
                    msgs[0],
                    msgs[1],
                    {"role": "assistant", "content": assistant_content},
                ],
            }
        feedback = reason
    return {"sample_id": bundle["sample_id"], "failed": True, "last_reason": feedback, "sample_group": bundle["sample_group"]}


def run_split(split_name: str, bundles_path: Path, out_path: Path, client: CoarenaClient, tok: Any) -> None:
    bundles = [json.loads(l) for l in bundles_path.read_text("utf-8").splitlines() if l.strip()]
    done_ids: set[str] = set()
    ok_rows = 0
    if out_path.is_file():
        for line in out_path.read_text("utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_ids.add(r["sample_id"])
                if not r.get("failed"):
                    ok_rows += 1
    pending = [b for b in bundles if b["sample_id"] not in done_ids]
    print(f"[{split_name}] Total={len(bundles)} | Already done={len(done_ids)} (ok={ok_rows}) | Pending={len(pending)}", flush=True)
    if not pending:
        return

    file_lock = threading.Lock()
    tok_lock = threading.Lock()
    t0 = time.perf_counter()
    new_ok = 0
    new_fail = 0
    fail_reasons: Counter[str] = Counter()

    with out_path.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=min(10, len(client.keys))) as pool:
            futs = {pool.submit(generate_one_sample, client, tok, tok_lock, b): b["sample_id"] for b in pending}
            for idx, fut in enumerate(as_completed(futs), 1):
                res = fut.result()
                if res is not None:
                    with file_lock:
                        fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                        fout.flush()
                    if res.get("failed"):
                        new_fail += 1
                        fail_reasons[res.get("last_reason", "unknown")[:80]] += 1
                    else:
                        new_ok += 1
                if idx % 100 == 0 or idx == len(pending):
                    print(
                        f"  [{split_name}] {idx}/{len(pending)} | ok={new_ok} fail={new_fail} | {time.perf_counter()-t0:.1f}s",
                        flush=True,
                    )
    print(f"[{split_name}] DONE: new_ok={new_ok}, new_fail={new_fail}, reasons={dict(fail_reasons.most_common(5))}", flush=True)


def main() -> None:
    tok = AutoTokenizer.from_pretrained(str(QWEN_DIR), local_files_only=True)
    client = CoarenaClient(primary_model="gemini-3-8-flash", fallback_model="deepseek-v4-1-flash-1017", rpm_per_key=14, timeout=90.0)
    client._key_sems = [threading.Semaphore(1) for _ in client.keys]
    try:
        run_split("val", OUT / "stage1_bundles_val.jsonl", OUT / "stage2_raw_val.jsonl", client, tok)
        run_split("train", OUT / "stage1_bundles_train.jsonl", OUT / "stage2_raw_train.jsonl", client, tok)
    finally:
        client.close()


if __name__ == "__main__":
    main()
