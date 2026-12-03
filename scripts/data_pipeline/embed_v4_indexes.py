"""Build E5-small vectorstore indexes for internal_v4 (Child Chunks + ParentStore) and public_byt_v2."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main")
sys.path.insert(0, str(REPO))

from src.data.public_chunks import PublicChunk  # noqa: E402
from src.rag.base import DentalDocument  # noqa: E402
from src.rag.embedding_store import DenseIndex, _internal_category, build_index  # noqa: E402
from src.rag.local_embeddings import LocalE5Embeddings, file_sha256  # noqa: E402


def load_v4_corpus(corpus_dir: Path, warehouse: str, docs_filename: str) -> tuple[list[DentalDocument], dict[str, str]]:
    chunks_path = corpus_dir / "chunks.jsonl"
    parents_path = corpus_dir / "parents.jsonl"
    docs_path = corpus_dir / docs_filename

    catalog: dict[str, tuple[str, str]] = {}
    for line in docs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            catalog[item["document_id"]] = (item["title"], item["revision_id"])

    documents: list[DentalDocument] = []
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        chunk = PublicChunk.model_validate_json(line)
        title, revision = catalog[chunk.document_id]
        if revision != chunk.document_revision:
            raise ValueError(f"Revision mismatch: {chunk.chunk_id}")
        meta = chunk.model_dump(exclude={"content"})
        meta.update(
            warehouse=warehouse,
            source_type=warehouse,
            content_includes_title=True,
            parent_id=chunk.section_id,
        )
        cat = "byt" if warehouse == "public" else _internal_category(chunk)
        documents.append(
            DentalDocument(
                id=chunk.chunk_id,
                title=title,
                content=chunk.content,
                category=cat,
                metadata=meta,
            )
        )

    source_files = {}
    for src in (chunks_path, docs_path, parents_path):
        rel = str(src.resolve().relative_to(REPO.resolve())).replace("\\", "/")
        source_files[rel] = file_sha256(src)
    return documents, source_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Build E5-small vectorstore indexes for v4/v2 corpora.")
    parser.add_argument("--warehouse", choices=["all", "internal", "public"], default="all")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    encoder = LocalE5Embeddings(batch_size=32, threads=8, device="cpu")
    print(f"Encoder ready: {encoder.identity['model']} ({encoder.dimension}d, device={encoder.runtime['device']})", flush=True)

    specs = [
        ("internal", REPO / "data/processed/internal_v4/corpus", "documents.jsonl", REPO / "data/vectorstore/e5_small_internal_v4/internal"),
        ("public", REPO / "data/processed/public_byt_v2/corpus", "byt_documents.jsonl", REPO / "data/vectorstore/e5_small_public_byt_v2/public"),
    ]
    if args.warehouse != "all":
        specs = [s for s in specs if s[0] == args.warehouse]
    for wh, corpus_dir, docs_file, out_dir in specs:
        docs, source_files = load_v4_corpus(corpus_dir, wh, docs_file)
        print(f"\n[{wh}] Building DenseIndex: {len(docs)} child chunks -> {out_dir}", flush=True)
        state = build_index(docs, source_files, out_dir, encoder, checkpoint_size=256, max_passage_tokens=380)
        shutil.copy2(corpus_dir / "parents.jsonl", out_dir / "parents.jsonl")
        idx = DenseIndex(out_dir, encoder=encoder)
        hits = idx.search("điều trị sâu răng không sang chấn GIC", top_k=2)
        print(f"[{wh}] COMPLETE: count={state['count']} elapsed={state['elapsed_seconds']:.1f}s top_hit={hits[0].id} ({hits[0].metadata.get('parent_id')})", flush=True)


if __name__ == "__main__":
    main()
