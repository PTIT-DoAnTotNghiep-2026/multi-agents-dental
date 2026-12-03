"""CPU batch OCR with bounded process workers, provenance, and page checkpoints."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import csv
import ctypes
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
# Isolated dependency already installed in this workspace; never changes project envs.
try:
    import pymupdf
except ImportError:
    sys.path.insert(0, str(ROOT.parent / '.tools/colab-ocr-inspect'))
    import pymupdf
import ocr_internal_pdfs as base


def export_text(directory, records, metadata):
    (directory/'text.txt').write_text('\n\n'.join(
        f"--- PDF page {r['pdf_page']} ---\n{r['text']}" for r in records), encoding='utf-8')
    report = {'source_file': metadata['source_file'], 'total_pages': metadata['total_pages'],
              'completed_pages': len(records), 'complete': len(records) == metadata['total_pages'],
              'ocr_pages': sum(r['extraction_method'] == 'tesseract' for r in records),
              'native_text_pages': sum(r['extraction_method'] == 'pdf_text_layer' for r in records),
              'characters': sum(len(r['text']) for r in records),
              'empty_pages': [r['pdf_page'] for r in records if not r['text']],
              'low_confidence_pages': [r['pdf_page'] for r in records if 'low_ocr_confidence' in r['quality_flags']],
              'notes': 'Text-only OCR export. No JSONL or RAG chunks generated. OCR text needs manual review.'}
    base.write_json(directory/'report.json', report)
    return report


def available_ram():
    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_ulong), ('load', ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in
            ['total', 'available', 'page_total', 'page_available', 'virtual', 'virtual_available', 'extended']]
    mem = Memory()
    mem.length = ctypes.sizeof(mem)
    if os.name == 'nt' and ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        return mem.available / 1024**3
    return 8.0


def extract(task):
    pdf, number, source_hash, settings, engine, tessdata = task
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    pymupdf.TOOLS.mupdf_warnings(reset=True)
    start = time.monotonic()
    with pymupdf.open(pdf) as document:
        page = document[number - 1]
        native = base.normalize(page.get_text(sort=True))
        score = None
        if sum(c.isalnum() for c in native) >= 80 and '\ufffd' not in native:
            text, method = native, 'pdf_text_layer'
        else:
            with tempfile.TemporaryDirectory(prefix='dental-local-ocr-') as folder:
                image = Path(folder) / 'page.pgm'
                output = Path(folder) / 'ocr'
                # PGM avoids PNG compression work; use one grayscale raster at a time.
                pix = page.get_pixmap(dpi=settings['dpi'], colorspace=pymupdf.csGRAY, alpha=False)
                pix.save(image)
                del pix
                env = {**os.environ, 'OMP_THREAD_LIMIT': '1', 'OMP_NUM_THREADS': '1'}
                subprocess.run([engine, str(image), str(output), '--tessdata-dir', tessdata,
                    '-l', settings['lang'], '--oem', '1', '--psm', str(settings['psm']),
                    '--dpi', str(settings['dpi']), '-c', 'tessedit_create_txt=1',
                    '-c', 'tessedit_create_tsv=1'], check=True, capture_output=True,
                    encoding='utf-8', errors='replace', timeout=300, env=env,
                    creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                text = base.normalize(output.with_suffix('.txt').read_text(encoding='utf-8'))
                rows = csv.DictReader(io.StringIO(output.with_suffix('.tsv').read_text(encoding='utf-8')),
                                      delimiter='\t', quoting=csv.QUOTE_NONE)
                scores = [(float(r['conf']), len(r['text'])) for r in rows
                          if r.get('text', '').strip() and float(r['conf']) >= 0]
                if scores:
                    score = round(sum(c*n for c,n in scores) / sum(n for _,n in scores), 2)
                method = 'tesseract'
    flags = ['ocr_not_manually_verified' if method == 'tesseract' else 'existing_text_layer_not_manually_verified']
    if not text:
        flags.append('empty_text')
    elif sum(c.isalnum() for c in text) < 80:
        flags.append('little_text_or_figure_page')
    if method == 'tesseract' and (score is None or score < 75):
        flags.append('low_ocr_confidence')
    warnings = pymupdf.TOOLS.mupdf_warnings(reset=True)
    if warnings:
        flags.append('pdf_parser_warning')
    return {'source_file': Path(pdf).name, 'source_sha256': source_hash, 'pdf_page': number,
            'text': text, 'extraction_method': method, 'ocr_confidence': score,
            'quality_flags': flags, 'review_status': 'unreviewed',
            'extraction_settings': settings, 'pdf_parser_warnings': warnings[:12000],
            'processing_seconds': round(time.monotonic() - start, 3)}


def import_cached(directory, pdf, sha, total):
    imported = 0
    origins = []
    for oldroot in [ROOT/'data/processed/internal_ocr', ROOT/'data/processed/internal_ocr_colab']:
        old = oldroot / f'{pdf.stem}-{sha[:8]}'
        if not (old/'source.json').is_file():
            continue
        manifest = json.loads((old/'source.json').read_text(encoding='utf-8'))
        if manifest.get('sha256') != sha:
            continue
        count = 0
        for pagepath in sorted((old/'pages').glob('*.json')):
            record = json.loads(pagepath.read_text(encoding='utf-8'))
            number = record.get('pdf_page')
            if (record.get('source_sha256') != sha or record.get('source_file') != pdf.name
                    or not isinstance(number, int) or not 1 <= number <= total
                    or not isinstance(record.get('text'), str)):
                continue
            destination = directory/'pages'/f'{number:05d}.json'
            if destination.exists():
                continue
            record['reused_from'] = str(pagepath.resolve())
            record['extraction_settings'] = manifest['settings']
            base.write_json(destination, record)
            count += 1
        if count:
            origins.append({'directory': str(old), 'pages': count, 'settings': manifest['settings']})
        imported += count
    return imported, origins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=os.cpu_count() or 6)
    parser.add_argument('--output', type=Path, default=ROOT/'data/processed/internal_ocr_local')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    engine_args = argparse.Namespace(tesseract=None, tessdata=None, lang='vie+eng')
    engine, options, version, models = base.find_engine(engine_args)
    tessdata = options[1]
    settings = {'version': 'internal-local-process-v1', 'dpi': 300, 'lang': 'vie+eng',
                'psm': 3, 'oem': 1, 'min_native_chars': 80, 'force_ocr': False,
                'engine': version, 'models': models, 'pymupdf': pymupdf.__version__,
                'raster': 'grayscale-pgm'}
    pymupdf.TOOLS.mupdf_display_errors(False)
    pymupdf.TOOLS.mupdf_display_warnings(False)
    files = sorted((ROOT/'data/raw/internal').glob('*.pdf'))
    if not files:
        raise ValueError('No input PDFs')
    docs, jobs = [], []
    started = time.monotonic()
    for pdf in files:
        sha = base.sha256(pdf)
        with pymupdf.open(pdf) as document:
            total = len(document)
        folder = args.output/f'{pdf.stem}-{sha[:8]}'
        (folder/'pages').mkdir(parents=True, exist_ok=True)
        source = folder/'source.json'
        old = json.loads(source.read_text(encoding='utf-8')) if source.exists() else None
        if old and (old['sha256'] != sha or old['settings'] != settings):
            raise ValueError(f'Cache settings differ: use another --output: {folder}')
        reused, origins = import_cached(folder, pdf, sha, total)
        manifest = {'source_file': pdf.name, 'source_path': str(pdf.resolve()), 'sha256': sha,
                    'total_pages': total, 'settings': settings,
                    'reused_sources': (old or {}).get('reused_sources', []) + origins,
                    'note': 'Reused pages retain their own extraction_settings; mixed engines are recorded per page.'}
        base.write_json(source, manifest)
        todo = []
        for number in range(1, total+1):
            checkpoint = folder/'pages'/f'{number:05d}.json'
            if checkpoint.exists():
                r = json.loads(checkpoint.read_text(encoding='utf-8'))
                if r['source_sha256'] != sha or r['pdf_page'] != number:
                    raise ValueError(f'Invalid checkpoint: {checkpoint}')
            else:
                todo.append(number)
        doc = {'folder': folder, 'manifest': manifest, 'pending': len(todo), 'errors': []}
        docs.append(doc)
        for number in todo:
            jobs.append((len(docs)-1, (str(pdf), number, sha, settings, engine, str(tessdata))))
        print(f'INPUT {pdf.name}: {total} pages, {total-len(todo)} cached, {len(todo)} pending', flush=True)
        if not todo:
            records = [json.loads(p.read_text(encoding='utf-8')) for p in sorted((folder/'pages').glob('*.json'))]
            export_text(folder, records, manifest)
            base.write_json(folder/'errors.json', [])
    total_jobs, completed = len(jobs), 0
    total_pages = sum(d['manifest']['total_pages'] for d in docs)
    def progress(status, active=0):
        value = {'status': status, 'total_documents': len(docs), 'total_pages': total_pages,
                 'cached_at_start': total_pages-total_jobs, 'new_pages_done': completed,
                 'new_pages_total': total_jobs, 'active_workers': active,
                 'max_workers': args.workers, 'free_ram_gb': round(available_ram(), 2),
                 'elapsed_seconds': round(time.monotonic()-started, 1),
                 'errors': sum(len(d['errors']) for d in docs),
                 'documents': [{'source_file': d['manifest']['source_file'], 'pending': d['pending'],
                                'errors': len(d['errors'])} for d in docs]}
        base.write_json(args.output/'progress.json', value)
        return value
    progress('running')
    print(f'START workers={args.workers}, cached={total_pages-total_jobs}, new={total_jobs}, RAM={available_ram():.2f}GB', flush=True)
    # Bounded submissions: do not queue thousands of rasters or exhaust memory.
    iterator = iter(jobs)
    running = {}
    exhausted = False
    last_update = 0.0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        while running or not exhausted:
            free = available_ram()
            limit = args.workers if free > 1.0 else max(2, min(args.workers, 4))
            while not exhausted and len(running) < limit:
                item = next(iterator, None)
                if item is None:
                    exhausted = True
                    break
                index, task = item
                running[pool.submit(extract, task)] = (index, task[1])
            if not running:
                continue
            done, _ = wait(running, timeout=5, return_when=FIRST_COMPLETED)
            for future in done:
                index, number = running.pop(future)
                doc = docs[index]
                try:
                    record = future.result()
                    base.write_json(doc['folder']/'pages'/f'{number:05d}.json', record)
                except Exception as exc:
                    doc['errors'].append({'pdf_page': number, 'error': str(exc)})
                    print(f'ERROR {doc["manifest"]["source_file"]} p{number}: {exc}', flush=True)
                doc['pending'] -= 1
                completed += 1
                if not doc['pending']:
                    records = [json.loads(p.read_text(encoding='utf-8'))
                               for p in sorted((doc['folder']/'pages').glob('*.json'))]
                    report = export_text(doc['folder'], records, doc['manifest'])
                    base.write_json(doc['folder']/'errors.json', doc['errors'])
                    print(f'DOCUMENT_DONE {doc["manifest"]["source_file"]}: {report["completed_pages"]}/{report["total_pages"]}', flush=True)
            if time.monotonic()-last_update >= 10 or completed == total_jobs:
                value = progress('running', len(running))
                print(f'PROGRESS new={completed}/{total_jobs}, active={len(running)}, RAM={value["free_ram_gb"]}GB, elapsed={value["elapsed_seconds"]}s', flush=True)
                last_update = time.monotonic()
    value = progress('complete' if not any(d['errors'] for d in docs) else 'completed_with_errors')
    reports = [json.loads((d['folder']/'report.json').read_text(encoding='utf-8')) for d in docs]
    base.write_json(args.output/'batch_report.json', {**value, 'reports': reports})
    print('BATCH_DONE '+json.dumps(value, ensure_ascii=False), flush=True)
    return 0 if value['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
