"""Final strict check over all 2,000 rows in train_a4_v2_thinking.jsonl matching runtime _run_v2 guardrails."""
import json, re, sys
import os
from pathlib import Path

P = (Path(os.getenv("DATN_OUTPUTS_DIR", str(Path(__file__).resolve().parents[4] / "outputs"))) / "a4_dataset_v2_2400/train_ready/train_a4_v2_thinking.jsonl")
CITE = re.compile(r"\[((?:I|P)\d+(?:\s*,\s*(?:I|P)\d+)*)\]")
GAP = ("chưa đủ", "chưa có", "còn thiếu", "không đủ", "không có căn cứ", "không đề cập", "chưa đề cập", "không nêu", "chưa nêu", "không có thông tin", "chưa có thông tin")
CONF = ("lưu ý xung đột", "xung đột giữa các nguồn", "mâu thuẫn giữa các nguồn")


def nums(t, strip_list=False):
    c = CITE.sub("", t)
    if strip_list:
        c = re.sub(r"(?m)^\s*(?:#+|\*+|-|\+)*\s*\d+[\.\):]\s+", " ", c)
    out = set()
    for m in re.findall(r"\d+(?:[.,]\d+)?", c):
        n = m.replace(",", ".").lstrip("0") or "0"
        if n.startswith("."):
            n = "0" + n
        out.add(n)
        if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", m):
            out.add(re.sub(r"[.,]", "", m))
    return out


rows = [json.loads(l) for l in P.read_text("utf-8").splitlines() if l.strip()]
issues = []
for r in rows:
    sid = r["sample_id"]
    if r["rendered_tokens"] > 4096:
        issues.append(f"{sid}: >4096 ({r['rendered_tokens']})")
    u = r["messages"][1]["content"]
    a = r["messages"][2]["content"]
    if not a.startswith("<think>") or "</think>" not in a:
        issues.append(f"{sid}: missing think")
        continue
    _, _, ans = a.partition("</think>")
    ans = ans.strip()
    valid = {k.strip() for m in CITE.finditer(u) for k in m.group(1).split(",")}
    used = {k.strip() for m in CITE.finditer(ans) for k in m.group(1).split(",")}
    if used - valid:
        issues.append(f"{sid}: bad cites {sorted(used - valid)}")
    if re.search(r"\[[^\]\n]+\]", CITE.sub("", ans)):
        issues.append(f"{sid}: malformed bracket")
    extra = sorted(nums(ans, True) - nums(u, False))
    if extra:
        issues.append(f"{sid}: extra nums {extra[:4]}")
    for blk in ans.split("\n\n"):
        st = blk.strip()
        if not st or re.fullmatch(r"(?:#{1,4}\s+.+|\*\*[^*\n]{2,120}\*\*:?)", st):
            continue
        if not CITE.search(st) and not any(g in st.lower() for g in GAP):
            issues.append(f"{sid}: uncited para {st[:60]!r}")
            break
    sc = r["scenario"]
    if sc == "pure_paraphrase_dup" and any(c.startswith("P") for c in used):
        issues.append(f"{sid}: pure_paraphrase_dup kept [Px]")
    if sc == "true_conflict" and not any(k in ans.lower() for k in CONF):
        issues.append(f"{sid}: true_conflict missing alert")
    if sc == "scope_diff_trap" and any(k in ans.lower() for k in CONF):
        issues.append(f"{sid}: scope_diff_trap false conflict")

print(f"Checked {len(rows)} rows | max_tokens={max(r['rendered_tokens'] for r in rows)} | issues={len(issues)}")
if issues:
    print("\n".join(issues[:30]))
    sys.exit(1)
print("ALL 2,000 A4 v2 TRAIN ROWS 100% VERIFIED CLEAN!")
