"""Offline Vietnamese PDF OCR with per-page checkpoints and RAG staging exports."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unicodedata

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
VERSION = "internal-ocr-v1"


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def normalize(text):
    return unicodedata.normalize("NFC", text).replace("\x0c", "").strip()


def find_engine(args):
    bundled = ROOT.parent / ".tools/internal-ocr"
    executable = args.tesseract or shutil.which("tesseract")
    if not executable and (bundled / "Library/bin/tesseract.exe").exists():
        executable = str(bundled / "Library/bin/tesseract.exe")
    if not executable:
        raise ValueError("Tesseract not found. Use --tesseract PATH.")
    tessdata = args.tessdata
    if not tessdata and (bundled / "tessdata").exists():
        tessdata = bundled / "tessdata"
    options = ["--tessdata-dir", str(tessdata)] if tessdata else []
    available = subprocess.run([executable, "--list-langs", *options], check=True,
                               capture_output=True, encoding="utf-8").stdout.splitlines()
    for language in args.lang.split("+"):
        if language not in [line.strip() for line in available]:
            raise ValueError(f"Missing OCR language: {language}")
    version = subprocess.run([executable, "--version"], check=True, capture_output=True,
                             encoding="utf-8").stdout.splitlines()[0]
    models = {lang: sha256(tessdata / f"{lang}.traineddata")
              for lang in args.lang.split("+")} if tessdata else {}
    return executable, options, version, models


def extract_page(pdf, number, source_hash, settings, engine, options):
    with pymupdf.open(pdf) as document:
        page = document[number - 1]
        native = normalize(page.get_text(sort=True))
        use_native = (not settings["force_ocr"] and
                      sum(c.isalnum() for c in native) >= settings["min_native_chars"] and
                      "\ufffd" not in native)
        confidence = None
        if use_native:
            text, method = native, "pdf_text_layer"
        else:
            with tempfile.TemporaryDirectory(prefix="dental-ocr-") as directory:
                image = Path(directory) / "page.png"
                base = Path(directory) / "ocr"
                page.get_pixmap(dpi=settings["dpi"], colorspace=pymupdf.csGRAY,
                                alpha=False).save(image)
                environment = {**os.environ, "OMP_THREAD_LIMIT": "1"}
                subprocess.run([engine, str(image), str(base), *options,
                                "-l", settings["lang"], "--psm", str(settings["psm"]),
                                "--dpi", str(settings["dpi"]),
                                "-c", "tessedit_create_txt=1", "-c", "tessedit_create_tsv=1"],
                               check=True, capture_output=True, encoding="utf-8",
                               errors="replace", env=environment, timeout=300)
                text = normalize(base.with_suffix(".txt").read_text(encoding="utf-8"))
                words = list(csv.DictReader(io.StringIO(base.with_suffix(".tsv").read_text(
                    encoding="utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE))
                scores = [(float(w["conf"]), len(w["text"])) for w in words
                          if w.get("text", "").strip() and float(w["conf"]) >= 0]
                if scores:
                    confidence = round(sum(c * n for c, n in scores) / sum(n for _, n in scores), 2)
                method = "tesseract"
    flags = []
    if not text:
        flags.append("empty_text")
    elif sum(c.isalnum() for c in text) < 80:
        flags.append("little_text_or_figure_page")
    if method == "tesseract":
        flags.append("ocr_not_manually_verified")
        if confidence is None or confidence < 75:
            flags.append("low_ocr_confidence")
    else:
        flags.append("existing_text_layer_not_manually_verified")
    return {"source_file": pdf.name, "source_sha256": source_hash, "pdf_page": number,
            "text": text, "extraction_method": method, "ocr_confidence": confidence,
            "quality_flags": flags, "review_status": "unreviewed"}


def export(directory, records, metadata):
    # Staging format: intentionally separate from the reviewed production corpus.
    with (directory / "source_pages.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (directory / "text.txt").write_text("\n\n".join(
        f"--- PDF page {r['pdf_page']} ---\n{r['text']}" for r in records), encoding="utf-8")
    chunks = []
    for record in records:
        text, offset, index = record["text"], 0, 0
        while offset < len(text):
            end = min(offset + 1400, len(text))
            if end < len(text):
                boundary = text.rfind(" ", offset + 700, end)
                if boundary > offset:
                    end = boundary
            content = text[offset:end].strip()
            if content:
                chunks.append({"id": f"{record['source_sha256'][:16]}-p{record['pdf_page']}-{index}",
                               "title": Path(record["source_file"]).stem, "content": content,
                               "metadata": {k: v for k, v in record.items() if k != "text"} |
                               {"warehouse": "internal", "source_type": "internal",
                                "language": "vi", "char_start": offset, "char_end": end,
                                "embedding_ready": False, "chunking": "page-char1400-overlap160-v1"}})
            if end == len(text):
                break
            offset, index = end - 160, index + 1
    with (directory / "rag_chunks.draft.jsonl").open("w", encoding="utf-8") as stream:
        for chunk in chunks:
            stream.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    report = {"source_file": metadata["source_file"], "total_pages": metadata["total_pages"],
              "completed_pages": len(records), "complete": len(records) == metadata["total_pages"],
              "ocr_pages": sum(r["extraction_method"] == "tesseract" for r in records),
              "native_text_pages": sum(r["extraction_method"] == "pdf_text_layer" for r in records),
              "characters": sum(len(r["text"]) for r in records), "draft_chunks": len(chunks),
              "empty_pages": [r["pdf_page"] for r in records if not r["text"]],
              "low_confidence_pages": [r["pdf_page"] for r in records
                                       if "low_ocr_confidence" in r["quality_flags"]],
              "notes": "Confidence is an OCR score, not verified accuracy. Review tables, doses and terminology before indexing."}
    write_json(directory / "report.json", report)
    return report


def process(pdf, args, engine, options, engine_version, models):
    source_hash = sha256(pdf)
    with pymupdf.open(pdf) as document:
        total = len(document)
    settings = {"version": VERSION, "dpi": args.dpi, "lang": args.lang, "psm": args.psm,
                "force_ocr": args.force_ocr, "min_native_chars": args.min_native_chars,
                "engine": engine_version, "models": models, "pymupdf": pymupdf.__version__}
    directory = args.output / f"{pdf.stem}-{source_hash[:8]}"
    directory.mkdir(parents=True, exist_ok=True)
    cache = directory / "pages"
    cache.mkdir(exist_ok=True)
    manifest_path = directory / "source.json"
    manifest = {"source_file": pdf.name, "source_path": str(pdf.resolve()), "sha256": source_hash,
                "total_pages": total, "settings": settings}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if old["settings"] != settings or old["sha256"] != source_hash:
            raise ValueError(f"Cache settings changed: use a different --output directory: {directory}")
    write_json(manifest_path, manifest)
    end = min(total, args.end_page or total)
    if args.start_page > end:
        raise ValueError("--start-page exceeds selected document range")
    todo = []
    for number in range(args.start_page, end + 1):
        target = cache / f"{number:05d}.json"
        if target.exists():
            record = json.loads(target.read_text(encoding="utf-8"))
            if record["source_sha256"] != source_hash or record["pdf_page"] != number:
                raise ValueError(f"Invalid checkpoint: {target}")
        else:
            todo.append(number)
    print(f"{pdf.name}: {total} pages; {len(todo)} new pages; output={directory}", flush=True)
    errors = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(extract_page, pdf, n, source_hash, settings, engine, options): n for n in todo}
        for future in as_completed(futures):
            number = futures[future]
            try:
                record = future.result()
                write_json(cache / f"{number:05d}.json", record)
                print(f"  page {number}/{total}: {record['extraction_method']}, "
                      f"{len(record['text'])} chars, confidence={record['ocr_confidence']}", flush=True)
            except Exception as exc:
                errors.append({"pdf_page": number, "error": str(exc)})
                print(f"  ERROR page {number}: {exc}", flush=True)
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(cache.glob("*.json"))]
    report = export(directory, records, manifest)
    write_json(directory / "errors.json", errors)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return not errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--pdf", type=Path, help="One PDF (default input directory is searched)")
    selection.add_argument("--all", action="store_true", help="Process all PDFs sequentially")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data/raw/internal")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/internal_ocr")
    parser.add_argument("--tesseract")
    parser.add_argument("--tessdata", type=Path)
    parser.add_argument("--lang", default="vie+eng")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--psm", type=int, choices=range(14), default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--min-native-chars", type=int, default=80,
                        help="Minimum alphanumeric characters to reuse a text layer (heuristic)")
    parser.add_argument("--force-ocr", action="store_true", help="Ignore existing PDF text layers")
    parser.add_argument("--start-page", type=int, default=1)
    parser.add_argument("--end-page", type=int)
    args = parser.parse_args()
    if args.workers < 1 or args.dpi < 72 or args.start_page < 1 or (args.end_page is not None and args.end_page < 1):
        parser.error("Invalid workers, dpi or page range")
    files = sorted(args.input_dir.glob("*.pdf")) if args.all else [args.pdf if args.pdf.exists() else args.input_dir / args.pdf]
    if not files or any(not p.is_file() for p in files):
        parser.error("No matching PDF files")
    try:
        engine, options, version, models = find_engine(args)
        results = [process(pdf, args, engine, options, version, models) for pdf in files]
    except (ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")
    raise SystemExit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
