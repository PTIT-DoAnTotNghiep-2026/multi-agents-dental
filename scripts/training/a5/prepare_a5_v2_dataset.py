"""Build A5 v2 Vision + OCR SFT dataset from all 3 external datasets.

Sources:
1. OralSDv1 (1,186 clinical oral photos across 6 classes) - no guessed FDI codes.
2. Gingivitis_Image_Captioning (20 intraoral photos with dentist GI annotations) - clean Vietnamese.
3. synthetic_prescription_dataset (2,000 prescription PNGs, Run 2 labels) - OCR extracted_text.

Outputs:
- data/training/vision_v2/train.jsonl
- data/training/vision_v2/validation.jsonl
- data/training/vision_v2/test.jsonl
- data/training/vision_v2/manifest.json
"""
from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from src.agents.local_vision import PROMPT as A5_SYSTEM_PROMPT, Pathology, VisionFindings

ROOT = Path(__file__).resolve().parents[3]
EXT_DIR = ROOT / "data" / "external_datasets"
OUT_DIR = ROOT / "data" / "training" / "vision_v2"
SEED = 42

CLINICAL_QUESTIONS = [
    "Hãy quan sát ảnh lâm sàng này và mô tả các dấu hiệu bất thường giúp tôi.",
    "Đánh giá tình trạng răng miệng trong ảnh và trả về nhận định sơ bộ.",
    "Tôi chụp ảnh răng miệng, nhờ bác sĩ xem có dấu hiệu bệnh lý gì không.",
    "Phân tích hình ảnh nha khoa đính kèm và cho biết mức độ ưu tiên lâm sàng.",
    "Kiểm tra vùng nướu và bề mặt răng trong ảnh này giúp tôi.",
]

OCR_QUESTIONS = [
    "Đọc chữ và trích xuất toàn bộ nội dung đơn thuốc trong ảnh này.",
    "Trích xuất tên thuốc, liều lượng và tần suất uống trên phiếu thuốc đính kèm.",
    "Nhờ đọc nguyên văn nội dung chữ trên đơn thuốc này.",
    "Đọc giúp tôi thông tin thuốc trên tài liệu này.",
    "Trích xuất văn bản (OCR) từ ảnh đơn thuốc đính kèm.",
]

ORALSD_CLASS_SPECS = {
    "Calculus": {
        "regions": ["Vùng cổ răng và kẽ răng", "Viền nướu"],
        "name": "Cao răng / Vôi răng (Dental Calculus)",
        "location": "Cổ răng và kẽ răng",
        "default_severity": "moderate",
        "visual_evidence": "Lắng đọng mảng bám vôi hóa màu vàng nâu hoặc trắng đục bám dọc cổ răng và kẽ răng.",
        "impression": "Ghi nhận cao răng tích tụ ở vùng cổ răng và kẽ răng, cần thăm khám nha khoa để làm sạch mảng bám.",
        "urgency": "low",
    },
    "Caries": {
        "regions": ["Thân răng và bề mặt men ngà"],
        "name": "Sâu răng (Dental Caries)",
        "location": "Bề mặt men ngà răng quan sát được",
        "default_severity": "moderate",
        "visual_evidence": "Tổn thương đổi màu nâu đen hoặc khuyết hổng mô cứng trên bề mặt men ngà răng.",
        "impression": "Phát hiện dấu hiệu sâu răng trên bề mặt thân răng, cần bác sĩ nha khoa thăm khám và đánh giá mức độ tổn thương mô cứng.",
        "urgency": "medium",
    },
    "Gingivitis": {
        "regions": ["Viền nướu và nhú lợi kẽ răng"],
        "name": "Viêm nướu (Gingivitis)",
        "location": "Viền nướu và mô lợi quanh răng",
        "default_severity": "moderate",
        "visual_evidence": "Viền nướu sưng nề, ửng đỏ và mất độ săn chắc bình thường quanh cổ răng.",
        "impression": "Ghi nhận dấu hiệu viêm nướu vùng lợi quanh răng, cần thăm khám nha khoa và vệ sinh răng miệng đúng cách.",
        "urgency": "low",
    },
    "Hypodontia": {
        "regions": ["Cung hàm răng", "Khoảng trống mất răng trên sống hàm"],
        "name": "Khuyết thiếu răng / Mất răng (Hypodontia)",
        "location": "Khoảng trống trên cung hàm",
        "default_severity": "moderate",
        "visual_evidence": "Xuất hiện khoảng trống thiếu răng trên cung hàm, không quan sát thấy thân răng tại vị trí tương ứng.",
        "impression": "Ghi nhận tình trạng thiếu hoặc mất răng trên cung hàm, cần thăm khám chuyên khoa để đánh giá hướng phục hình phù hợp.",
        "urgency": "low",
    },
    "Mouth_Ulcers": {
        "regions": ["Niêm mạc miệng"],
        "name": "Loét niêm mạc miệng (Mouth Ulcer)",
        "location": "Niêm mạc miệng (môi, má hoặc vùng lợi quan sát được)",
        "default_severity": "moderate",
        "visual_evidence": "Ổ loét nông trên niêm mạc miệng có đáy phủ giả mạc trắng vàng và viền xung huyết đỏ xung quanh.",
        "impression": "Quan sát thấy tổn thương loét niêm mạc miệng, nên theo dõi tiến triển và thăm khám nếu vết loét kéo dài hoặc đau nhiều.",
        "urgency": "medium",
    },
    "Tooth_Discoloration": {
        "regions": ["Bề mặt men răng"],
        "name": "Nhiễm màu răng (Tooth Discoloration)",
        "location": "Mặt ngoài thân răng",
        "default_severity": "mild",
        "visual_evidence": "Bề mặt men răng đổi màu vàng sậm, nâu hoặc xám không đồng đều.",
        "impression": "Ghi nhận tình trạng nhiễm màu men răng, cần thăm khám nha khoa để xác định nguyên nhân nội sinh hay ngoại sinh.",
        "urgency": "low",
    },
}


def _infer_severity(symptom_text: str, default_severity: str) -> str:
    low = (symptom_text or "").lower()
    if any(k in low for k in ("severe", "deep", "intense", "black", "bleed", "extreme", "huge", "large cavity")):
        return "severe"
    if any(k in low for k in ("mild", "slight", "early", "minor", "faint", "little")):
        return "mild"
    return default_severity


def _make_record(sample_id: str, source: str, label_class: str, rel_image: str, question: str, findings: VisionFindings) -> dict:
    user_text = f"{A5_SYSTEM_PROMPT}\nYêu cầu kèm ảnh: {question}"
    assistant_text = findings.model_dump_json(indent=2)
    # Round-trip validation to guarantee 100% schema compliance
    VisionFindings.model_validate_json(assistant_text)
    return {
        "id": sample_id,
        "source": source,
        "label_class": label_class,
        "image": rel_image,
        "conversations": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rel_image},
                    {"type": "text", "text": user_text},
                ],
            },
            {
                "role": "assistant",
                "content": [{"type": "text", "text": assistant_text}],
            },
        ],
    }


def load_oralsd_samples(rng: random.Random) -> list[dict]:
    base = EXT_DIR / "OralSDv1"
    csv_path = base / "classes_.csv"
    symptoms_by_key: dict[str, str] = {}
    with csv_path.open("r", encoding="cp1252", newline="") as f:
        for row in csv.DictReader(f):
            raw_id = (row.get("image_id ") or row.get("image_id") or "").strip()
            norm_id = re.sub(r"\s*/\s*", "/", raw_id)
            symptoms_by_key[norm_id] = (row.get("Symptoms") or "").strip()

    samples = []
    for cls_name, spec in ORALSD_CLASS_SPECS.items():
        cls_dir = base / cls_name
        img_files = sorted(
            p for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        for idx, img_path in enumerate(img_files):
            key = f"{cls_name}/{img_path.stem}"
            symptom = symptoms_by_key.get(key, "")
            severity = _infer_severity(symptom, spec["default_severity"])
            urgency = "medium" if (severity == "severe" or spec["urgency"] == "medium") else "low"
            findings = VisionFindings(
                image_type="clinical_photo",
                anatomical_regions=list(spec["regions"]),
                teeth_involved=[],
                detected_pathologies=[
                    Pathology(
                        name=spec["name"],
                        location=spec["location"],
                        severity=severity,
                        visual_evidence=spec["visual_evidence"],
                    )
                ],
                preliminary_impression=spec["impression"],
                clinical_urgency=urgency,
                extracted_text="",
            )
            rel_img = img_path.relative_to(ROOT).as_posix()
            q = CLINICAL_QUESTIONS[idx % len(CLINICAL_QUESTIONS)]
            samples.append(_make_record(f"ORALSD_{cls_name.upper()}_{idx:04d}", "OralSDv1", cls_name, rel_img, q, findings))
    rng.shuffle(samples)
    return samples


def _parse_gingivitis_dentist_note(note: str) -> tuple[list[str], str, int]:
    """Parse dentist_1 English note into (inflamed_fdi_list, clean_vi_summary, max_level)."""
    inflamed_teeth: list[str] = []
    max_level = 0
    jaw_parts: list[str] = []

    for jaw_en, jaw_vi in (("upper jaw", "hàm trên"), ("lower jaw", "hàm dưới")):
        m = re.search(rf"The {jaw_en} has ([^;]+)", note, flags=re.IGNORECASE)
        if not m:
            continue
        clause = m.group(1)
        sub_parts: list[str] = []
        non_m = re.search(r"(\d+)\s+non-inflamed tooth at position\s+([0-9,\s]+)", clause, flags=re.IGNORECASE)
        if non_m:
            teeth = [f"R{t.strip()}" for t in non_m.group(2).split(",") if t.strip().isdigit()]
            if teeth:
                sub_parts.append(f"nướu bình thường tại {', '.join(teeth)}")
        for lvl_m in re.finditer(r"(\d+)\s+level of gingivitis\s+(\d+)\s+at position\s+([0-9,\s]+)", clause, flags=re.IGNORECASE):
            lvl = int(lvl_m.group(2))
            teeth = [f"R{t.strip()}" for t in lvl_m.group(3).split(",") if t.strip().isdigit()]
            if teeth:
                max_level = max(max_level, lvl)
                inflamed_teeth.extend(teeth)
                sub_parts.append(f"viêm nướu độ {lvl} tại {', '.join(teeth)}")
        if sub_parts:
            jaw_parts.append(f"{jaw_vi}: " + "; ".join(sub_parts))

    # Deduplicate preserving order
    seen = set()
    unique_inflamed = [t for t in inflamed_teeth if not (t in seen or seen.add(t))]
    summary = "Đánh giá chỉ số nướu (GI): " + (". ".join(jaw_parts) + "." if jaw_parts else "Viêm nướu quanh viền lợi vùng răng trước.")
    return unique_inflamed, summary, max_level


def load_gingivitis_samples() -> list[dict]:
    meta_path = EXT_DIR / "Gingivitis_Image_Captioning" / "metadata.json"
    entries = json.loads(meta_path.read_text(encoding="utf-8"))
    samples = []
    for idx, entry in enumerate(entries):
        rel_img = entry["image_rel"]
        if not (ROOT / rel_img).exists():
            raise FileNotFoundError(f"Missing Gingivitis image: {rel_img}")
        teeth_involved, vi_evidence, max_lvl = _parse_gingivitis_dentist_note(entry.get("dentist_1", ""))
        severity = "mild" if max_lvl <= 1 else ("moderate" if max_lvl == 2 else "severe")
        urgency = "low" if max_lvl <= 1 else "medium"
        location = f"Viền nướu vùng răng {', '.join(teeth_involved[:6])}" if teeth_involved else "Viền nướu cung răng trước"
        findings = VisionFindings(
            image_type="clinical_photo",
            anatomical_regions=["Cung răng trước và viền nướu", "Nhú lợi kẽ răng"],
            teeth_involved=teeth_involved,
            detected_pathologies=[
                Pathology(
                    name="Viêm nướu (Gingivitis)",
                    location=location,
                    severity=severity,
                    visual_evidence=vi_evidence,
                )
            ],
            preliminary_impression="Viêm nướu lâm sàng theo chỉ số nướu (GI), cần thăm khám và vệ sinh mảng bám vùng cổ răng.",
            clinical_urgency=urgency,
            extracted_text="",
        )
        q = CLINICAL_QUESTIONS[idx % len(CLINICAL_QUESTIONS)]
        samples.append(_make_record(f"GING_{idx:04d}", "Gingivitis_Image_Captioning", "Gingivitis", rel_img, q, findings))
    return samples


def load_prescription_samples() -> list[dict]:
    base = EXT_DIR / "synthetic_prescription_dataset"
    labels_path = base / "labels.csv"
    meta_path = base / "metadata.csv"

    # labels.csv contains two concatenated runs; the PNGs on disk correspond to the LAST contiguous block per image.
    meds_by_image: dict[str, list[tuple[str, str, str]]] = {}
    prev_img = None
    with labels_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            img = row["image"].strip()
            if img != prev_img:
                meds_by_image[img] = []
                prev_img = img
            meds_by_image[img].append((row["medicine"].strip(), row["dosage"].strip(), row["frequency"].strip()))

    blur_by_image: dict[str, bool] = {}
    with meta_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            blur_by_image[row["image"].strip()] = row["blur"].strip().lower() == "true"

    def _img_sort_key(name: str) -> int:
        m = re.search(r"(\d+)", name)
        return int(m.group(1)) if m else 0

    samples = []
    for idx, img_name in enumerate(sorted(meds_by_image.keys(), key=_img_sort_key)):
        img_path = base / "images" / img_name
        if not img_path.exists():
            raise FileNotFoundError(f"Missing prescription image: {img_path}")
        meds = meds_by_image[img_name]
        lines = ["Rx"] + [f"Tab {med} {dose} {freq}" for med, dose, freq in meds]
        extracted = "\n".join(lines)
        is_blur = blur_by_image.get(img_name, False)
        cls_label = "prescription_blur" if is_blur else "prescription_clear"
        findings = VisionFindings(
            image_type="other",
            anatomical_regions=[],
            teeth_involved=[],
            detected_pathologies=[],
            preliminary_impression="Đơn thuốc / tài liệu y khoa cần trích xuất nội dung chữ; không suy đoán bệnh lý hay kê đơn.",
            clinical_urgency=None,
            extracted_text=extracted,
        )
        rel_img = img_path.relative_to(ROOT).as_posix()
        q = OCR_QUESTIONS[idx % len(OCR_QUESTIONS)]
        samples.append(_make_record(f"RX_{idx:04d}", "synthetic_prescription_dataset", cls_label, rel_img, q, findings))
    return samples


def stratified_split(samples: list[dict], seed: int = SEED) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for s in samples:
        buckets[(s["source"], s["label_class"])].append(s)

    splits: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    for key in sorted(buckets.keys()):
        items = list(buckets[key])
        rng.shuffle(items)
        n = len(items)
        n_val = max(1, round(n * 0.10))
        n_test = max(1, round(n * 0.10))
        if n_val + n_test >= n:
            n_val = 1
            n_test = 1
        splits["validation"].extend(items[:n_val])
        splits["test"].extend(items[n_val : n_val + n_test])
        splits["train"].extend(items[n_val + n_test :])

    for split_name, items in splits.items():
        rng.shuffle(items)
        for item in items:
            item["split"] = split_name
    return splits


def main() -> None:
    rng = random.Random(SEED)
    oralsd = load_oralsd_samples(rng)
    gingivitis = load_gingivitis_samples()
    prescriptions = load_prescription_samples()
    all_samples = oralsd + gingivitis + prescriptions

    splits = stratified_split(all_samples, seed=SEED)

    # Verify zero image overlap across splits
    imgs_train = {x["image"] for x in splits["train"]}
    imgs_val = {x["image"] for x in splits["validation"]}
    imgs_test = {x["image"] for x in splits["test"]}
    assert not (imgs_train & imgs_val), "Overlap between train and validation!"
    assert not (imgs_train & imgs_test), "Overlap between train and test!"
    assert not (imgs_val & imgs_test), "Overlap between validation and test!"

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_splits = {}
    for split_name, items in splits.items():
        out_file = OUT_DIR / f"{split_name}.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        manifest_splits[split_name] = {
            "file": out_file.relative_to(ROOT).as_posix(),
            "samples": len(items),
            "unique_images": len({x["image"] for x in items}),
            "by_source": dict(sorted(Counter(x["source"] for x in items).items())),
            "by_class": dict(sorted(Counter(x["label_class"] for x in items).items())),
        }

    manifest = {
        "schema": "dental-vision-ocr-sft-splits-v2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "image_overlap_verified_zero": True,
        "total_samples": len(all_samples),
        "splits": manifest_splits,
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
