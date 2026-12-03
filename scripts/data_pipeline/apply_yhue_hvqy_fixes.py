"""Apply all supervisor-verified fixes from `yhue_hvqy_vision_audit_results.jsonl` across YHUE (13) + HVQY (17)."""
from __future__ import annotations

import json
import re
from pathlib import Path

CLEAN_ROOT = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main\data\processed\internal_books_clean_md")
AUDIT_JSONL = CLEAN_ROOT / "yhue_hvqy_vision_audit_results.jsonl"
MANIFEST_PATH = CLEAN_ROOT / "chapters_manifest.json"

REJECT_SUBSTRINGS = (
    "Năng xảy ra",  # Valid Central-VN (Huế) dialect meaning 'thường xảy ra'
    "[Hình",
    "H₂O₂",
)

MANUAL_FIXES: dict[str, list[tuple[str, str, str]]] = {
    "HVQY_B01": [
        ("unhead_tay_khoan", "#### - TAY KHOAN CONG:", "- Tay khoan cong:"),
        ("unhead_dung_cu", "#### - CÁC DỤNG CỤ KHÁC NHƯ:", "- Các dụng cụ khác như:"),
        ("unhead_p15_cont", "## SAU ĐÓ KHÁM TỪ PHẢI SANG TRÁI", "Sau đó khám từ phải sang trái"),
    ],
    "HVQY_B02": [
        ("unhead_p18", "## NHỮNG BỆNH TOÀN THÂN ẢNH HƯỞNG ĐẾN RĂNG - HÀM - MẶT TƯƠNG ĐỐI NHIỀU VÀ SỚM", "Những bệnh toàn thân ảnh hưởng đến răng - hàm - mặt tương đối nhiều và sớm"),
        ("unhead_p19", "## MỘT SỐ BỆNH THƯỜNG GẶP, ĐƯỢC CHIA RA LÀM MẤY LOẠI SAU:", "một số bệnh thường gặp, được chia ra làm mấy loại sau:"),
        ("drop_empty_tbl_p26", r"RE:(?m)^\|\s*\|\s*\|\s*\|\n\|---\|---\|---\|\n(?:\|\s*\|\s*\|\s*\|\n?)+", ""),
    ],
    "HVQY_B03": [
        ("unhead_p33", "## MẦM RĂNG LÚC NÀY GỒM 3 THÀNH PHẦN:", "Mầm răng lúc này gồm 3 thành phần:"),
        ("unhead_p44", "## + GỒM NHỮNG SỰ DỊCH CHUYỂN", "+ Gồm những sự dịch chuyển"),
        ("unhead_p45", "## TOÀN BỘ MẦM RĂNG ĐANG TĂNG TRƯỞNG", "toàn bộ mầm răng đang tăng trưởng"),
    ],
    "HVQY_B04": [
        (
            "fix_p56_empty_header",
            r"RE:(?m)^\|(?:\s*\|){5}\s*\n\|(?:\s*:?---:?\s*\|){5}",
            "| Tình trạng | Tiêu xương | Độ sâu thăm dò | Biểu mô kết nối | Chảy máu |\n| --- | --- | --- | --- | --- |",
        ),
    ],
    "HVQY_B05": [
        ("unhead_keyes_p71", "## KEYES CŨNG CÓ MỘT MÔ HÌNH", "Keyes cũng có một mô hình"),
        ("unhead_p82", "### CÓ THỂ DO KHÔNG LÓT ĐÁY", "Có thể do không lót đáy"),
        ("drop_rheinwald_fig_p71", r"RE:(?m)^-\s*Sự phân bố bình thường của các ion CaPO.*\n-\s*Xuất hiện một diện tích.*\n-\s*Các ion Ca tập trung.*$", ""),
        ("drop_rheinwald_fig_p72", r"RE:(?m)^-\s*Sự phân bố nồng độ các ion ở cực âm\.\n-\s*Phân bố lại các ion trong hydroxylapatit.*\n-\s*Men răng bị phá hủy qua sự xâm nhập của ion\.$", ""),
    ],
    "HVQY_B07": [
        ("unhead_p98", "## RA NGOÀI, NÊN TẠO THÀNH CÁC ABCÈS", "ra ngoài, nên tạo thành các abcès"),
        ("unhead_p102", "#### - TRÊN PHIM X QUANG THẤY HÌNH ẢNH TIÊU XƯƠNG", "- Trên phim X quang thấy hình ảnh tiêu xương"),
    ],
    "HVQY_B09": [
        ("fix_h4_6_2_2", "### 6.2.2. Cần chú ý:", "#### 6.2.2. Cần chú ý:"),
    ],
    "HVQY_B10": [
        ("unhead_p119", "### - HÁ MIỆNG: ĐƯA HÀM DƯỚI RA TRƯỚC", "- Há miệng: đưa hàm dưới ra trước"),
    ],
    "HVQY_B14": [
        ("fix_h4_3_1_2", "### 3.1.2.", "#### 3.1.2."),
        ("fix_h4_3_1_3", "### 3.1.3.", "#### 3.1.3."),
        ("fix_h3_3_2", "## 3.2. GÂY TÊ CÁC NHÁNH", "### 3.2. GÂY TÊ CÁC NHÁNH"),
    ],
    "HVQY_B17": [
        (
            "fix_p173_174_split_table",
            r"RE:\|\s*LẦN\s*1[\s\S]*?(?=\n\n##|\n\n###|\Z)",
            (
                "| Lần hẹn | Công việc lâm sàng | Công việc labo |\n"
                "| --- | --- | --- |\n"
                "| Lần 1 | Khám bệnh nhân; Làm bệnh án: khám và cho làm các xét nghiệm cần thiết (XQ, huyết học...); Lấy mẫu 2 hàm để nghiên cứu; Điều trị tiền phục hình | Đổ mẫu |\n"
                "| Lần 2 | Nghiên cứu mẫu trên song song kế, phác hoạ sơ khởi khung hàm giả; Mài ổ tựa mặt nhai; Lấy mẫu 2 hàm để đúc khung; Phác hoạ khung hàm giả lần cuối | Đổ mẫu làm việc, đắp vùng lẹm, lấy lại mẫu bằng agar, đổ mẫu làm việc bằng bột bao đúc, thiết kế khung, móc và đúc trên mẫu |\n"
                "| Lần 3 | Thử khung sườn; Xác định khớp cắn trung tâm trên miệng | Làm gối sáp trên yên khung; Lên răng trên càng nhai |\n"
                "| Lần 4 | Thử răng | Vào múp, ép nhựa, làm nguội, thử lại răng trên càng nhai |\n"
                "| Lần 5 | Lắp hàm, chỉnh khớp, sửa chữa các chỗ gây đau, dặn dò bệnh nhân | - |"
            ),
        ),
    ],
    "HVQY_B18": [
        ("fix_h4_1_1_3", "### 1.1.3.", "#### 1.1.3."),
        ("fix_h4_1_1_4", "### 1.1.4.", "#### 1.1.4."),
    ],
    "YHUE_CH01": [
        ("drop_p4_fig_legend", r"RE:(?m)^1:\s*Răng cửa giữa và răng cửa bên trên\n2:[^\n]+\n3:[^\n]+\n4:[^\n]+\n5:[^\n]+\n6:[^\n]+$", ""),
        ("drop_p5_fig_legend", r"RE:(?m)^1:\s*Răng cửa giữa và răng cửa bên trên\n2:[^\n]+\n3:[^\n]+\n4:[^\n]+\n5:[^\n]+\n6:[^\n]+\n7:[^\n]+\n8:[^\n]+$", ""),
    ],
    "YHUE_CH03": [
        ("drop_sodo_labels", r"RE:(?m)^\*\*Sơ đồ 3\.1: Keyes\*\*\s*\n+\*\*Sơ đồ 3\.2: White\*\*\s*$", ""),
    ],
    "YHUE_CH05": [
        ("fix_h4_3_4_1", "### 3.4.1.", "#### 3.4.1."),
        ("fix_h4_3_4_2", "### 3.4.2.", "#### 3.4.2."),
        ("fix_h4_6_1_3", "### 6.1.3.", "#### 6.1.3."),
        ("fix_dot_6_2_4", "#### 6.2.4 Cơ chế", "#### 6.2.4. Cơ chế"),
    ],
    "YHUE_CH07": [
        ("drop_lefort_lines", r"RE:(?m)^Lefort I\s*:.*\n+Lefort II\s*:.*\n+Lefort III\s*:.*$", ""),
        ("drop_p66_broken_caption", r"RE:(?m)^A:\s*cố định răng hai hàm.*\nB:\s*kết hợp xương.*\]\s*$", ""),
    ],
    "YHUE_CH11": [
        ("fix_roman_3", "## III. NỘI DUNG CỦA CHĂM SÓC RĂNG MIỆNG BAN ĐẦU", "## 3. NỘI DUNG CỦA CHĂM SÓC RĂNG MIỆNG BAN ĐẦU"),
    ],
}

# Normalize any `### N.N.N.` (3-number heading) wrongly marked H3 -> H4 across YHUE & HVQY
_THREE_NUM_H3_RE = re.compile(r"(?m)^###\s+(\d+\.\d+\.\d+\.?\s+)")
_FIG_LINE_RE = re.compile(r"(?m)^\s*\[Hình[^\]]*\]\s*$")


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    audit_rows = [json.loads(l) for l in AUDIT_JSONL.read_text(encoding="utf-8").splitlines() if l.strip()]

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

    totals = {"manual_applied": 0, "h3_to_h4_fixed": 0, "ocr_applied": 0, "ocr_skipped": 0, "figs_removed": 0}
    misses = []
    for bk in ("YHUE", "HVQY"):
        for ch in manifest.get(bk, []):
            cid = ch["chapter_id"]
            fpath = Path(ch["file"])
            txt = fpath.read_text(encoding="utf-8")

            for label, pat, repl in MANUAL_FIXES.get(cid, []):
                if pat.startswith("RE:"):
                    txt, n = re.subn(pat[3:], repl, txt)
                else:
                    n = txt.count(pat)
                    if n:
                        txt = txt.replace(pat, repl)
                if n:
                    totals["manual_applied"] += n
                else:
                    misses.append((cid, label))

            txt, n_h4 = _THREE_NUM_H3_RE.subn(r"#### \1", txt)
            totals["h3_to_h4_fixed"] += n_h4

            seen = set()
            for before, after, sev in ocr_by_ch.get(cid, []):
                if (before, after) in seen:
                    continue
                seen.add((before, after))
                if before in txt:
                    txt = txt.replace(before, after, 1)
                    totals["ocr_applied"] += 1
                else:
                    totals["ocr_skipped"] += 1

            txt, n_fig = _FIG_LINE_RE.subn("", txt)
            totals["figs_removed"] += n_fig
            txt = re.sub(r"\n{3,}", "\n\n", txt).strip() + "\n"
            fpath.write_text(txt, encoding="utf-8")
            ch["chars"] = len(txt)

    MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== YHUE + HVQY FIX SUMMARY ===")
    print(json.dumps(totals, ensure_ascii=False, indent=2))
    if misses:
        print("Manual misses:", misses)

    # Full 6-book integrity check!
    print("\n=== FULL 6-BOOK CLEAN CORPUS OVERVIEW ===")
    grand_ch = 0
    grand_chr = 0
    for bk, chs in manifest.items():
        bchr = sum(c["chars"] for c in chs)
        grand_ch += len(chs)
        grand_chr += bchr
        print(f"  {bk:5s}: {len(chs):2d} chapters | {bchr:8,d} chars")
    print(f"  TOTAL: {grand_ch:2d} chapters | {grand_chr:8,d} chars")


if __name__ == "__main__":
    main()
