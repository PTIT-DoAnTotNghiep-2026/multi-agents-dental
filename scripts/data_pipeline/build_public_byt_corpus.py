"""Tạo kho công khai sạch chỉ gồm 3 tài liệu Bộ Y tế (BYT-3108-2015, BYT-3634-2025, BYT-3635-2025) và dựng vectorstore."""
import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.byt_compactor import compact_byt_document
from src.data.public_chunks import make_chunks, validate_chunk_sources
from src.data.public_schema import PublicDocument
from src.rag.embedding_store import DenseIndex, build_index, load_public_corpus, write_json
from src.rag.local_embeddings import MODEL, LocalE5Embeddings, file_sha256

EXPECTED_BYT_DOCUMENT_IDS = ("BYT-3108-2015", "BYT-3634-2025", "BYT-3635-2025")
DEFAULT_SOURCE_DOCS = ROOT / "data/processed/public_v1/corpus/byt_documents.jsonl"
DEFAULT_CORPUS_DIR = ROOT / "data/processed/public_byt_v1/corpus"
DEFAULT_INDEX_DIR = ROOT / "data/vectorstore/e5_small_public_byt_v1/public"
DEFAULT_REUSE_INDEX = ROOT / "data/vectorstore/e5_small_v1/public"


def _resolve_raw_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else ROOT / path


def load_clean_byt_documents(source_path: Path) -> list[PublicDocument]:
    """Đọc và kiểm tra đủ đúng 3 tài liệu Bộ Y tế từ byt_documents.jsonl."""
    if not source_path.is_file():
        raise FileNotFoundError(f"Không thấy file tài liệu BYT: {source_path}")
    documents = [
        PublicDocument.model_validate_json(line)
        for line in source_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_id = {doc.document_id: doc for doc in documents}
    if len(by_id) != len(documents):
        raise ValueError("Phát hiện document_id trùng lặp trong byt_documents.jsonl")
    if set(by_id) != set(EXPECTED_BYT_DOCUMENT_IDS):
        raise ValueError(
            f"Danh sách tài liệu BYT không khớp chuẩn {EXPECTED_BYT_DOCUMENT_IDS}: {sorted(by_id)}"
        )
    for doc in documents:
        if doc.source != "byt":
            raise ValueError(f"Tài liệu không phải nguồn byt: {doc.document_id} ({doc.source})")
        raw_file = _resolve_raw_path(doc.raw.path)
        if not raw_file.is_file():
            raise FileNotFoundError(f"Thiếu PDF gốc của {doc.document_id}: {raw_file}")
        actual_sha = hashlib.sha256(raw_file.read_bytes()).hexdigest()
        if actual_sha != doc.raw.sha256:
            raise ValueError(f"Sai SHA-256 PDF gốc của {doc.document_id}")
    return [by_id[doc_id] for doc_id in EXPECTED_BYT_DOCUMENT_IDS]


def build_clean_byt_corpus(
    source_docs_path: Path = DEFAULT_SOURCE_DOCS,
    output_dir: Path = DEFAULT_CORPUS_DIR,
    *,
    max_tokens: int = 380,
    target_tokens: int = 330,
    overlap_words: int = 40,
    compact: bool = True,
    overwrite: bool = False,
) -> dict:
    """Tạo thư mục corpus công khai sạch chỉ chứa đúng 3 tài liệu Bộ Y tế và các chunk đã kiểm chứng."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Thư mục đầu ra đã có dữ liệu: {output_dir}; truyền --overwrite để tạo lại")
    raw_documents = load_clean_byt_documents(Path(source_docs_path))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)

    documents = []
    all_chunks = []
    per_doc_stats = {}
    for raw_doc in raw_documents:
        compact_stats = None
        if compact:
            doc, compact_stats = compact_byt_document(
                raw_doc,
                tokenizer,
                target_tokens=target_tokens,
                max_tokens=max_tokens,
            )
        else:
            doc = raw_doc
        chunks = make_chunks(
            doc,
            tokenizer,
            max_tokens=max_tokens,
            overlap_words=overlap_words,
            prefer_sentence_boundary=True,
        )
        validate_chunk_sources(doc, chunks)
        if not chunks:
            raise ValueError(f"Tài liệu {doc.document_id} không sinh ra chunk nào")
        if any(chunk.source != "byt" for chunk in chunks):
            raise ValueError(f"Phát hiện chunk khác nguồn byt trong {doc.document_id}")
        max_chunk_tokens = max(chunk.token_count for chunk in chunks)
        if max_chunk_tokens > max_tokens:
            raise ValueError(f"Chunk vượt quá {max_tokens} tokens trong {doc.document_id}: {max_chunk_tokens}")
        sorted_tokens = sorted(chunk.token_count for chunk in chunks)
        doc_stat = {
            "title": doc.title,
            "revision_id": doc.revision_id,
            "sections": len(doc.sections),
            "chunks": len(chunks),
            "min_tokens": sorted_tokens[0],
            "median_tokens": sorted_tokens[len(sorted_tokens) // 2],
            "max_tokens": max_chunk_tokens,
            "raw_sha256": doc.raw.sha256,
        }
        if compact_stats is not None:
            doc_stat.update(compact_stats)
        per_doc_stats[doc.document_id] = doc_stat
        documents.append(doc)
        all_chunks.extend(chunks)

    chunk_ids = [chunk.chunk_id for chunk in all_chunks]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Phát hiện chunk_id trùng lặp giữa các tài liệu BYT")

    output_dir.mkdir(parents=True, exist_ok=True)
    docs_out = output_dir / "byt_documents.jsonl"
    chunks_out = output_dir / "chunks.jsonl"
    docs_tmp = output_dir / "byt_documents.jsonl.tmp"
    chunks_tmp = output_dir / "chunks.jsonl.tmp"

    docs_tmp.write_text(
        "".join(doc.model_dump_json() + "\n" for doc in documents),
        encoding="utf-8",
    )
    chunks_tmp.write_text(
        "".join(chunk.model_dump_json() + "\n" for chunk in all_chunks),
        encoding="utf-8",
    )
    docs_tmp.replace(docs_out)
    chunks_tmp.replace(chunks_out)

    manifest = {
        "schema": "public-byt-corpus-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": ["byt"],
        "document_ids": list(EXPECTED_BYT_DOCUMENT_IDS),
        "documents": len(documents),
        "total_chunks": len(all_chunks),
        "source_counts": dict(Counter(chunk.source for chunk in all_chunks)),
        "tokenizer": MODEL,
        "max_tokens": max_tokens,
        "target_tokens": target_tokens,
        "overlap_words": overlap_words,
        "compacted": compact,
        "per_document": per_doc_stats,
        "files": {
            "byt_documents.jsonl": file_sha256(docs_out),
            "chunks.jsonl": file_sha256(chunks_out),
        },
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def verify_byt_index(index_dir: Path = DEFAULT_INDEX_DIR) -> dict:
    """Kiểm tra index BYT sạch: đủ 3 tài liệu BYT, không lẫn bvrhm/msd, vector roundtrip và truy xuất đạt chuẩn."""
    import numpy as np

    index = DenseIndex(Path(index_dir), encoder=LocalE5Embeddings())
    doc_ids = Counter(doc.metadata.get("document_id") for doc in index.documents)
    sources = Counter(doc.metadata.get("source") for doc in index.documents)
    errors = []
    if set(sources) != {"byt"}:
        errors.append(f"Nguồn không sạch: {dict(sources)}")
    if set(doc_ids) != set(EXPECTED_BYT_DOCUMENT_IDS):
        errors.append(f"Thiếu/thừa tài liệu BYT: {dict(doc_ids)}")
    if index.vectors.shape != (len(index.documents), 384):
        errors.append(f"Sai kích thước ma trận vector: {index.vectors.shape}")

    sample_rows = [0, len(index.documents) // 2, len(index.documents) - 1]
    reencoded = index.encoder.embed_documents([index.documents[i].content for i in sample_rows])
    cosines = [float(np.dot(reencoded[k], index.vectors[idx])) for k, idx in enumerate(sample_rows)]
    if min(cosines) < 0.999:
        errors.append(f"Cosine roundtrip thấp: {cosines}")

    queries = [
        ("BYT-3108-2015", "Triệu chứng và điều trị viêm tủy răng không hồi phục"),
        ("BYT-3634-2025", "Quy trình kỹ thuật điều trị nội nha răng nhiều chân"),
        ("BYT-3635-2025", "Phẫu thuật khâu phục hồi vết thương nhu mô tuyến nước bọt"),
    ]
    probe_hits = {}
    for expected_doc, query in queries:
        hits = index.search(query, top_k=5)
        matched = [h.metadata.get("document_id") for h in hits]
        probe_hits[expected_doc] = matched
        if expected_doc not in matched:
            errors.append(f"Không tìm thấy {expected_doc} trong top-5 cho câu: {query}")

    return {
        "passed": not errors,
        "index_dir": str(index_dir),
        "count": len(index.documents),
        "shape": list(index.vectors.shape),
        "sources": dict(sources),
        "documents": dict(doc_ids),
        "roundtrip_cosines": cosines,
        "probe_hits": probe_hits,
        "errors": errors,
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-docs", type=Path, default=DEFAULT_SOURCE_DOCS)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--reuse-from", type=Path, default=DEFAULT_REUSE_INDEX)
    parser.add_argument("--max-tokens", type=int, default=380)
    parser.add_argument("--target-tokens", type=int, default=330)
    parser.add_argument("--overlap-words", type=int, default=40)
    parser.add_argument("--no-compact", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-corpus", action="store_true")
    parser.add_argument("--embed", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    if not args.skip_corpus:
        manifest = build_clean_byt_corpus(
            args.source_docs,
            args.corpus_dir,
            max_tokens=args.max_tokens,
            target_tokens=args.target_tokens,
            overlap_words=args.overlap_words,
            compact=not args.no_compact,
            overwrite=args.overwrite,
        )
        print(
            f"Đã tạo kho BYT sạch tại {args.corpus_dir}: "
            f"{manifest['documents']} tài liệu, {manifest['total_chunks']} chunks.",
            flush=True,
        )
        for doc_id, info in manifest["per_document"].items():
            print(
                f"  - {doc_id}: {info['chunks']} chunks (sections={info['sections']}, median_tok={info['median_tokens']}, max_tok={info['max_tokens']})",
                flush=True,
            )

    if args.embed:
        if args.overwrite and args.index_dir.exists():
            shutil.rmtree(args.index_dir)
        documents, sources = load_public_corpus(args.corpus_dir, root=ROOT)
        print(f"Đang nhúng {len(documents)} chunks BYT vào {args.index_dir}...", flush=True)
        encoder = LocalE5Embeddings()
        reuse = args.reuse_from if args.reuse_from and args.reuse_from.exists() else None
        state = build_index(
            documents,
            sources,
            args.index_dir,
            encoder,
            reuse_from=reuse,
            max_passage_tokens=args.max_tokens,
        )
        print("Kết quả nhúng:", state, flush=True)

    if args.verify:
        report = verify_byt_index(args.index_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if not report["passed"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
