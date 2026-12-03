"""Apply all supervisor-verified fixes from the 47-chapter deep audit.

Applies:
  1. Removal of all 7 verified diagram text leaks (fixing RHM1 p237-238 Hanau/Quick-Master cleanly)
  2. Removal of all 4 leftover non-clinical blocks (boxed MỤC TIÊU, syllabus notes)
  3. Structural/table fixes (unwrapping YDS1 p224 boxed list, fixing mis-leveled headings & duplicate numbering)
  4. Removal of all standalone `[Hình ...]` placeholder lines (text-only RAG pipeline)
  5. Verified OCR typo & medical-term corrections (excluding supervisor-rejected false positives)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

CLEAN_ROOT = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main\data\processed\internal_books_clean_md")
AUDIT_JSONL = CLEAN_ROOT / "chapter_audit_results.jsonl"
MANIFEST_PATH = CLEAN_ROOT / "chapters_manifest.json"

# Supervisor-rejected OCR suggestions (valid original terms or ASCII preferred for search)
REJECT_SUBSTRINGS = (
    "citroxain",
    "thân trước cơ nhị thân",
    "thể bệnh đau",
    "H₂O₂",
    "[Hình",
)

# Exact targeted regex / literal removals and structural fixes per chapter_id
MANUAL_FIXES: dict[str, list[tuple[str, str, str]]] = {
    # (label, exact_old_or_regex_prefix, replacement) — use 'RE:' prefix for regex
    "RHM1_CH02": [
        ("drop_dup_fig_2_20", r"RE:(?m)^\*\*Hình 2-20\.\*\*.*(?:\n(?!\n|#|<!--).*)*", ""),
        ("drop_fig_heading_2_21", r"RE:(?m)^### Hình 2-21\..*(?:\n(?!\n|#|<!--).*)*", ""),
    ],
    "RHM1_CH08": [
        ("fix_dup_3_2", "### 3.2. Phát hiện cản trở ra trước bên làm việc", "### 3.3. Phát hiện cản trở ra trước bên làm việc"),
    ],
    "RHM1_CH11": [
        (
            "fix_p237_238_hanau_quickmaster",
            r"RE:CUNG MẶT HANAU[\s\S]*?8\. Cán nĩa cắn",
            (
                "**Cung mặt Hanau:** gồm 1. Cung chữ U (1a. Thanh dọc; 1b. Thanh ngang); 2. Trục bản lề của cung mặt; "
                "3. Thước đo; 4. Ốc khóa trục bản lề; 5. Vòng cố định nĩa cắn; 6. Ốc hãm nĩa cắn; 7. Ốc nâng đỡ cung; "
                "8. Cây chỉ điểm dưới ổ mắt; 9. Vòng cố định cây chỉ điểm dưới ổ mắt; 10. Cung nĩa cắn; 11. Cán nĩa cắn.\n\n"
                "**Cung mặt Quick-Master:** gồm 1. Cung chữ U có khớp ở giữa (1a. Thanh dọc; 1b. Thanh ngang); "
                "2. Ốc cố định thanh; 3. Trục ống tai của cung mặt; 4. Mũ tai; 5. Bộ phận cố định nĩa cắn "
                "(5a. Cành đứng; 5b. Cành ngang; 5c. Ốc cố định cành đứng; 5d. Ốc cố định cành ngang; 5e. Vòng cố định nĩa cắn; 5f. Ốc hãm nĩa cắn); "
                "6. Cây chống mũi; 7. Cung nĩa cắn; 8. Cán nĩa cắn."
            ),
        ),
        ("drop_leftover_obj_p252", r"RE:(?m)^.*Liệt kê và trình bày được các giai đoạn đánh giá việc lên giá khớp\.?\s*$", ""),
    ],
    "RHM1_CH13": [
        (
            "drop_p274_fig_subcaptions",
            r"RE:A\. Trong vận động ra trước\.\s*\n+B\. Trong vận động sang bên \(bên làm việc\)\.\s*\n+C\. Trong vận động sang bên \(bên không làm việc\)\.",
            "",
        ),
        ("fix_dup_h2_p277", "## 2. THỜI GIAN ĐIỀU TRỊ", "## 3. THỜI GIAN ĐIỀU TRỊ"),
    ],
    "TAP1_B01": [
        ("fix_h3_c_xquang", "### *c) Xquang:*", "*c) Xquang:*"),
    ],
    "TAP1_B03": [
        ("drop_syllabus_note_5_4", r"RE:(?m)^### 5\.4\. Bất thường về màu sắc:.*năm thứ 6.*$", ""),
    ],
    "TAP1_B08": [
        ("drop_boxed_muc_tieu_p126", r"RE:(?m)^\|[^\n]*MỤC TIÊU[^\n]*\|\n(?:\|[^\n]*\|\n?)+", ""),
        ("fix_h3_b_p134", "### *b) Mài chỉnh điểm chạm quá mức ở tư thế:*", "*b) Mài chỉnh điểm chạm quá mức ở tư thế:*"),
        ("fix_h3_c_p134", "### *c) Mài chỉnh các điểm cản trở cắn:*", "*c) Mài chỉnh các điểm cản trở cắn:*"),
    ],
    "TAP2_B02": [
        ("drop_p51_fig_labels", r"RE:(?m)^a\)\s+b\)\s*$", ""),
        ("drop_p53_fig_grid", r"RE:(?m)^a\s+b\s+c\s*\n+d\s+e\s+f\s*\n+g\s+h\s+i\s+j\s*\n+k\s+l\s*$", ""),
    ],
    "TAP2_B05": [
        ("drop_note_p97", "(trên đây là phần nguyên tắc bộ môn thông qua)", ""),
        ("fix_h3_3_5_2", "### 3.5.2. Kỹ thuật mở ống tuỷ", "#### *3.5.2. Kỹ thuật mở ống tuỷ*"),
        ("fix_h3_3_5_3", "### 3.5.3.", "#### *3.5.3.*"),
    ],
    "TAP2_B06": [
        ("drop_p104_fig_labels", r"RE:(?m)^a\)\s*\nb\)\s*$", ""),
    ],
    "TAP2_B08": [
        ("drop_boxed_muc_tieu_p127", r"RE:(?m)^\|[^\n]*MỤC TIÊU[^\n]*\|\n(?:\|[^\n]*\|\n?)+", ""),
        (
            "drop_p131_gallery_captions",
            r"RE:(?m)^Sinh men bất toàn thể thiểu sản men[\s\S]*?(?=<!-- PDF_PAGE: 132 -->)",
            "",
        ),
        (
            "drop_p132_gallery_captions",
            r"RE:(?m)^Nhiễm tetracycline\s*\n[\s\S]*?Đổi màu do thuốc lá, cà phê\s*$",
            "",
        ),
    ],
    "YDS1_C1_B01": [
        ("fix_dup_3_3_p24", "### 3.3. Tháo bỏ găng", "### 3.4. Tháo bỏ găng"),
    ],
    "YDS1_C3_B02": [
        ("fix_h3_5_2_3", "### 5.2.3. Kỹ thuật nạy", "#### *5.2.3. Kỹ thuật nạy*"),
    ],
    "YDS1_C4_B04": [
        (
            "unwrap_p224_table_box",
            r"RE:\|\s*(1-\s*Hoãn can thiệp[\s\S]*?kháng viêm AINS)\s*\|\s*\n\|\s*:---\s*\|",
            lambda m: "\n".join(ln.strip() for ln in m.group(1).split("<br>") if ln.strip()),
        ),
    ],
}

# Standalone `[Hình ...]` placeholder lines (single-line or multi-line wrapped inside [...])
_FIG_LINE_RE = re.compile(r"(?m)^\s*\[Hình[^\]]*\]\s*$")


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    audit_rows = [json.loads(l) for l in AUDIT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]

    # Group verified OCR replacements by chapter_id
    ocr_by_ch: dict[str, list[tuple[str, str, str]]] = {}
    for r in audit_rows:
        cid = r["chapter_id"]
        for err in (r["audit"].get("ocr_errors") or []):
            before = (err.get("before") or "").strip()
            after = (err.get("after") or "").strip()
            sev = err.get("severity") or "low"
            if not before or not after or before == after:
                continue
            if any(tok in before or tok in after for tok in REJECT_SUBSTRINGS):
                continue
            ocr_by_ch.setdefault(cid, []).append((before, after, sev))

    report = {"chapters": {}, "totals": {"manual_applied": 0, "ocr_applied": 0, "ocr_skipped_not_found": 0, "fig_lines_removed": 0}}

    for bk, chapters in manifest.items():
        for ch in chapters:
            cid = ch["chapter_id"]
            fpath = Path(ch["file"])
            txt = fpath.read_text(encoding="utf-8")
            ch_log = {"manual": [], "ocr_applied": 0, "ocr_skipped": [], "figs_removed": 0}

            # 1. Apply manual verified fixes (diagram leaks, leftovers, structure/tables)
            for label, pat, repl in MANUAL_FIXES.get(cid, []):
                if isinstance(pat, str) and pat.startswith("RE:"):
                    rx = pat[3:]
                    new_txt, n = re.subn(rx, repl, txt)
                else:
                    n = txt.count(pat)
                    new_txt = txt.replace(pat, repl) if n else txt
                if n:
                    txt = new_txt
                    ch_log["manual"].append(f"{label} (x{n})")
                    report["totals"]["manual_applied"] += n
                else:
                    ch_log["manual"].append(f"MISS:{label}")

            # 2. Apply verified OCR replacements
            seen_pairs = set()
            for before, after, sev in ocr_by_ch.get(cid, []):
                if (before, after) in seen_pairs:
                    continue
                seen_pairs.add((before, after))
                if before in txt:
                    txt = txt.replace(before, after, 1)
                    ch_log["ocr_applied"] += 1
                    report["totals"]["ocr_applied"] += 1
                else:
                    ch_log["ocr_skipped"].append({"before": before[:70], "sev": sev})
                    report["totals"]["ocr_skipped_not_found"] += 1

            # 3. Strip standalone `[Hình ...]` lines cleanly
            txt, n_fig = _FIG_LINE_RE.subn("", txt)
            ch_log["figs_removed"] = n_fig
            report["totals"]["fig_lines_removed"] += n_fig

            # 4. Normalize excess blank lines and stray empty page markers (page that only had a figure)
            txt = re.sub(r"\n{3,}", "\n\n", txt).strip() + "\n"
            fpath.write_text(txt, encoding="utf-8")
            ch["chars"] = len(txt)
            report["chapters"][cid] = ch_log

    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (CLEAN_ROOT / "clean_fixes_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== FIX APPLICATION SUMMARY ===")
    print(json.dumps(report["totals"], ensure_ascii=False, indent=2))
    # Print any missed manual fixes or high-sev skipped OCR fixes
    for cid, lg in report["chapters"].items():
        misses = [m for m in lg["manual"] if m.startswith("MISS:")]
        high_skips = [s for s in lg["ocr_skipped"] if s["sev"] == "high"]
        if misses or high_skips:
            print(f"  Check {cid}: manual_misses={misses} | high_ocr_skips={high_skips}")


if __name__ == "__main__":
    main()
