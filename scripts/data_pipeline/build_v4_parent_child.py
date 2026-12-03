"""Build Parent-Child v4 / public_byt_v2 corpora from audited staging parents.

Reads:
  - Internal: data/processed/internal_v4_staging/{YHUE,HVQY,RHM1,YDS1,TAP1,TAP2,BVRHM}/parents.jsonl (839 Parents)
  - Public BYT: data/processed/public_byt_v2_staging/BYT/parents.jsonl (442 Parents)

Outputs per warehouse (internal_v4/corpus and public_byt_v2/corpus):
  - parents.jsonl        Unified normalized Parent records
  - chunks.jsonl         Child Chunks <= 380 E5 tokens (PublicChunk schema)
  - documents.jsonl      (or byt_documents.jsonl) minimal PublicDocument catalog for loader validation
  - manifest.json        Counts, token stats, checksums
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

REPO = Path(r"D:\Project\DATN\Multi-Agent-System-Using-Dental-Data-main")
sys.path.insert(0, str(REPO))
from src.data.public_chunks import PublicChunk, TextSpan, count_tokens, split_offsets  # noqa: E402
from src.data.public_schema import Locator  # noqa: E402
from src.rag.local_embeddings import MODEL, REVISION, file_sha256  # noqa: E402

INTERNAL_BOOKS = ["YHUE", "HVQY", "RHM1", "YDS1", "TAP1", "TAP2", "BVRHM"]
INT_STAGING = REPO / "data/processed/internal_v4_staging"
BYT_STAGING = REPO / "data/processed/public_byt_v2_staging/BYT/parents.jsonl"

INT_OUT = REPO / "data/processed/internal_v4/corpus"
BYT_OUT = REPO / "data/processed/public_byt_v2/corpus"

MAX_CHILD_TOKENS = 380
OVERLAP_WORDS = 16

_SUBHEADING_RE = re.compile(
    r"^(?:"
    r"(?:[IVX]{1,5}\.\s+\S.{2,120})"
    r"|(?:\d+(?:\.\d+)*\.?\s+\S.{2,120})"
    r"|(?:[a-z]\.\s+\S.{2,120})"
    r"|(?:CHƯƠNG\s+\d+.*)"
    r")$"
)
_INTERNAL_TITLE_PREFIX_RE = re.compile(r"^(?:(?:Chương|Bài|Phần)\s+[^:]+:\s*)+", re.IGNORECASE)


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def parse_pages(pages_val: Any, source_url: str | None) -> tuple[str, list[dict[str, Any]]]:
    """Normalize pages field (list[int] | str | None) into (pages_str, list[Locator dict])."""
    nums: list[int] = []
    pages_str = ""
    if isinstance(pages_val, list):
        nums = sorted({int(x) for x in pages_val if isinstance(x, int) or str(x).isdigit()})
        pages_str = "-".join(map(str, [nums[0], nums[-1]])) if len(nums) > 1 else (str(nums[0]) if nums else "")
    elif isinstance(pages_val, str):
        pages_str = pages_val.strip()
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", pages_str)
        if m:
            lo, hi = int(m.group(1)), int(m.group(2))
            nums = list(range(lo, min(hi, lo + 24) + 1))
        elif pages_str.isdigit():
            nums = [int(pages_str)]
    url = source_url if (source_url and source_url.startswith(("http://", "https://"))) else None
    if nums:
        locs = [
            Locator(url=url, source_id=None, path=None, pdf_page=p, printed_page=str(p), bbox=None).model_dump()
            for p in nums[:25]
        ]
    elif url:
        locs = [Locator(url=url, source_id=None, path=None, pdf_page=None, printed_page=None, bbox=None).model_dump()]
    else:
        locs = []
    return pages_str, locs


def normalize_parent(raw: dict[str, Any], tok: Any, warehouse: str) -> dict[str, Any]:
    book = raw["book"]
    book_title = raw.get("book_title", book)
    chapter_id = str(raw["chapter_id"])
    raw_title = raw["title"].strip()
    raw_content = raw["content"].strip()
    if warehouse == "internal":
        title = _INTERNAL_TITLE_PREFIX_RE.sub("", raw_title).strip()
        if not title:
            raise ValueError(f"Empty title after prefix strip: {raw.get('parent_id')} -> {raw_title!r}")
        if raw_content == raw_title:
            content = title
        elif raw_content.startswith(raw_title + "\n"):
            content = title + raw_content[len(raw_title):]
        else:
            lines = raw_content.splitlines()
            if lines:
                lines[0] = _INTERNAL_TITLE_PREFIX_RE.sub("", lines[0]).strip()
                content = "\n".join(lines).strip()
            else:
                content = raw_content
    else:
        title = raw_title
        content = raw_content

    if warehouse == "public":
        source = "byt"
        doc_id = str(raw.get("document_id") or chapter_id)
        display_title = f"{book_title}: {title}" if book_title else title
        heading_path = [book_title, title] if book_title else [title]
        source_url = raw.get("source_url") or f"https://kcb.vn/{doc_id}"
    elif book == "BVRHM":
        source = "bvrhm"
        doc_id = str(raw.get("document_id") or raw["parent_id"])
        display_title = title
        heading_path = [title]
        source_url = raw.get("source_url") or f"internal://{doc_id}"
    else:
        source = "rhm1" if book == "RHM1" else "internal"
        doc_id = f"{book}-{chapter_id}"
        display_title = f"{book_title}: {title}" if book_title else title
        heading_path = [title]
        source_url = f"internal://{doc_id}"

    pages_str, locs = parse_pages(raw.get("pages"), source_url)
    e5_tokens = count_tokens(tok, "passage: " + content)

    return {
        "parent_id": raw["parent_id"],
        "warehouse": warehouse,
        "source": source,
        "document_id": doc_id,
        "book": book,
        "book_title": book_title,
        "chapter_id": chapter_id,
        "title": title,
        "display_title": display_title,
        "heading_path": heading_path,
        "pages": pages_str,
        "locators": locs,
        "source_url": source_url,
        "e5_tokens": e5_tokens,
        "content": content,
    }


def _is_heading_or_leadin(para: str) -> bool:
    p = para.strip()
    if not p or "\n" in p or len(p) > 130:
        return False
    if p.startswith(("-", "+", "•", "*")):
        return False
    if _SUBHEADING_RE.match(p):
        return True
    if p.endswith(":") and len(p) <= 100 and not p.endswith((".", "!", "?", "…")):
        return True
    return False


def _is_top_section(para: str) -> bool:
    p = para.strip()
    if "\n" in p or len(p) > 130:
        return False
    return bool(re.match(r"^(?:[IVX]{1,5}\.\s+|\d+\.\s+(?!\d))[A-ZĐÀ-Ỹ]", p))


def split_body_into_children(parent: dict[str, Any], tok: Any) -> list[tuple[str, int, int]]:
    """Split a parent's content into Child text slices <= MAX_CHILD_TOKENS (passage: + child).

    Returns list of (child_text, char_start, char_end) relative to parent['content'].
    """
    content = parent["content"]
    title = parent["title"]
    total_tokens = count_tokens(tok, "passage: " + content)
    if total_tokens <= MAX_CHILD_TOKENS:
        return [(content, 0, len(content))]

    # Split into title + body
    if content.startswith(title + "\n\n"):
        body_offset = len(title) + 2
        body = content[body_offset:]
    elif content.startswith(title + "\n"):
        body_offset = len(title) + 1
        body = content[body_offset:]
    else:
        body_offset = 0
        body = content

    title_prefix = title + "\n\n"
    if count_tokens(tok, "passage: " + title_prefix + "x") > MAX_CHILD_TOKENS - 60:
        raise ValueError(f"Parent title too long for budget: {parent['parent_id']}")

    # Parse paragraphs with their exact char offsets in `content`
    paras: list[dict[str, Any]] = []
    pos = 0
    for m in re.finditer(r"[^\n]+(?:\n(?!\n)[^\n]+)*", body):
        raw_p = m.group(0).strip()
        if not raw_p:
            continue
        paras.append({
            "text": raw_p,
            "start": body_offset + m.start(),
            "end": body_offset + m.end(),
            "is_head": _is_heading_or_leadin(raw_p),
            "is_top": _is_top_section(raw_p),
        })

    if not paras:
        # Fallback: split whole content cleanly
        pieces = []
        fits = lambda a, b: count_tokens(tok, "passage: " + title_prefix + body[a:b]) <= MAX_CHILD_TOKENS
        for a, b in split_offsets(body, fits, OVERLAP_WORDS, prefer_sentence_boundary=True):
            pieces.append((title_prefix + body[a:b], body_offset + a, body_offset + b))
        return pieces

    def fits_text(txt: str) -> bool:
        return count_tokens(tok, "passage: " + txt) <= MAX_CHILD_TOKENS

    children: list[tuple[str, int, int]] = []
    idx = 0
    active_section = ""

    while idx < len(paras):
        # Determine context header for this child
        cur_p = paras[idx]
        if cur_p["is_top"]:
            active_section = cur_p["text"]
            header = title_prefix
        elif active_section and not cur_p["is_head"] and cur_p["text"] != active_section:
            cand_hdr = f"{title_prefix}{active_section}\n\n"
            # Only add active_section if at least ~120 tokens remain for body
            if count_tokens(tok, "passage: " + cand_hdr) <= MAX_CHILD_TOKENS - 140:
                header = cand_hdr
            else:
                header = title_prefix
        else:
            header = title_prefix

        # Track most recent top section while scanning
        if cur_p["is_head"] and not cur_p["is_top"] and active_section:
            # subheading without active_section text yet -> include active_section if budget allows
            cand_hdr = f"{title_prefix}{active_section}\n\n"
            if count_tokens(tok, "passage: " + cand_hdr + cur_p["text"]) <= MAX_CHILD_TOKENS - 80:
                header = cand_hdr

        # Single oversized paragraph -> split along sentence boundary
        if not fits_text(header + cur_p["text"]):
            p_text = cur_p["text"]
            fits = lambda a, b, hdr=header, pt=p_text: fits_text(hdr + pt[a:b])
            if not fits_text(header + p_text.split()[0]):
                header = title_prefix
                fits = lambda a, b, hdr=header, pt=p_text: fits_text(hdr + pt[a:b])
            for a, b in split_offsets(p_text, fits, OVERLAP_WORDS, prefer_sentence_boundary=True):
                children.append((header + p_text[a:b], cur_p["start"] + a, cur_p["start"] + b))
            if cur_p["is_top"]:
                active_section = cur_p["text"]
            idx += 1
            continue

        # Greedily accumulate whole paragraphs
        group_indices = [idx]
        j = idx + 1
        while j < len(paras):
            cand_paras = [paras[k]["text"] for k in group_indices] + [paras[j]["text"]]
            if fits_text(header + "\n\n".join(cand_paras)):
                group_indices.append(j)
                j += 1
            else:
                break

        # Never emit a heading-only chunk when followed by an oversized body paragraph: prepend the headings into header
        if j < len(paras) and all(paras[k]["is_head"] for k in group_indices):
            head_block = "\n\n".join(paras[k]["text"] for k in group_indices)
            split_hdr = header + head_block + "\n\n"
            cur_body = paras[j]
            p_text = cur_body["text"]
            if not fits_text(split_hdr + p_text.split()[0]):
                split_hdr = title_prefix + head_block + "\n\n"
            fits = lambda a, b, hdr=split_hdr, pt=p_text: fits_text(hdr + pt[a:b])
            for k in group_indices:
                if paras[k]["is_top"]:
                    active_section = paras[k]["text"]
            for piece_i, (a, b) in enumerate(split_offsets(p_text, fits, OVERLAP_WORDS, prefer_sentence_boundary=True)):
                use_hdr = split_hdr
                if piece_i > 0 and active_section:
                    alt = f"{title_prefix}{active_section}\n\n"
                    if len(alt) <= len(split_hdr) and fits_text(alt + p_text[a:b]):
                        use_hdr = alt
                    elif fits_text(title_prefix + p_text[a:b]):
                        use_hdr = title_prefix
                children.append((use_hdr + p_text[a:b], cur_body["start"] + a, cur_body["start"] + b))
            idx = j + 1
            continue

        # Do not orphan trailing headings / lead-in colons at the end of a chunk (unless there is more after)
        while len(group_indices) > 1 and j < len(paras) and paras[group_indices[-1]]["is_head"]:
            # If dropping trailing heading would leave only headings, break to avoid infinite loop
            if all(paras[k]["is_head"] for k in group_indices[:-1]):
                break
            group_indices.pop()
            j = group_indices[-1] + 1

        # Update active_section for the NEXT chunk based on paragraphs we consumed
        for k in group_indices:
            if paras[k]["is_top"]:
                active_section = paras[k]["text"]

        body_chunk = "\n\n".join(paras[k]["text"] for k in group_indices)
        children.append((header + body_chunk, paras[group_indices[0]]["start"], paras[group_indices[-1]]["end"]))
        idx = group_indices[-1] + 1

    return children


def build_warehouse(
    raw_parents: list[dict[str, Any]],
    *,
    warehouse: str,
    out_dir: Path,
    docs_filename: str,
    tok: Any,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    parents = [normalize_parent(r, tok, warehouse) for r in raw_parents]

    # Compute per-document revision_id (deterministic hash of its parents)
    by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in parents:
        by_doc[p["document_id"]].append(p)

    doc_meta: dict[str, dict[str, Any]] = {}
    for did, plist in by_doc.items():
        rev = sha256_str("\n".join(p["parent_id"] + ":" + sha256_str(p["content"]) for p in plist))
        p0 = plist[0]
        doc_meta[did] = {
            "schema_version": "public-document-v1",
            "document_id": did,
            "revision_id": rev,
            "title": p0["display_title"] if p0["source"] != "byt" else p0["book_title"],
            "source": p0["source"],
            "source_type": warehouse,
            "language": "vi",
            "source_url": p0["source_url"],
            "content_type": "full_text",
            "content_scope": "full_document",
            "book": p0["book"],
            "parent_count": len(plist),
        }

    chunks: list[dict[str, Any]] = []
    for p in parents:
        pid = p["parent_id"]
        did = p["document_id"]
        rev = doc_meta[did]["revision_id"]
        slices = split_body_into_children(p, tok)
        n_children = len(slices)
        for ci, (txt, s0, s1) in enumerate(slices, 1):
            tok_cnt = count_tokens(tok, "passage: " + txt)
            if not 0 < tok_cnt <= MAX_CHILD_TOKENS:
                raise ValueError(f"Child token overflow: {pid} #{ci} -> {tok_cnt} > {MAX_CHILD_TOKENS}")
            chunk = PublicChunk(
                chunk_id=f"child-{pid}-{ci:02d}",
                document_id=did,
                document_revision=rev,
                section_id=pid,
                heading_path=p["heading_path"],
                source=p["source"],
                source_url=p["source_url"],
                language="vi",
                content=txt,
                token_count=tok_cnt,
                spans=[TextSpan(block_id=pid, start=max(0, s0), end=max(max(0, s0) + 1, s1))],
                locators=[Locator.model_validate(loc) for loc in p["locators"]],
                chunking={
                    "algorithm": "parent-child-v1",
                    "parent_id": pid,
                    "child_index": ci,
                    "child_count": n_children,
                    "parent_e5_tokens": p["e5_tokens"],
                    "max_tokens": MAX_CHILD_TOKENS,
                    "overlap_words": OVERLAP_WORDS,
                    "tokenizer": MODEL,
                    "passage_prefix": "passage: ",
                },
                quality_flags=["parent_child_v1"],
            )
            chunks.append(chunk.model_dump())

    # Write outputs
    parents_path = out_dir / "parents.jsonl"
    chunks_path = out_dir / "chunks.jsonl"
    docs_path = out_dir / docs_filename
    manifest_path = out_dir / "manifest.json"

    with parents_path.open("w", encoding="utf-8") as f:
        for p in parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with chunks_path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with docs_path.open("w", encoding="utf-8") as f:
        for d in doc_meta.values():
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # Verify invariants
    parent_ids = {p["parent_id"] for p in parents}
    covered = {c["section_id"] for c in chunks}
    chunk_ids = [c["chunk_id"] for c in chunks]
    assert len(parent_ids) == len(parents), "Duplicate parent_id"
    assert covered == parent_ids, f"Uncovered parents: {parent_ids - covered}"
    assert len(chunk_ids) == len(set(chunk_ids)), "Duplicate chunk_id"

    ctoks = sorted(c["token_count"] for c in chunks)
    ptoks = sorted(p["e5_tokens"] for p in parents)
    manifest = {
        "warehouse": warehouse,
        "parent_count": len(parents),
        "child_count": len(chunks),
        "document_count": len(doc_meta),
        "parent_tokens": {"min": ptoks[0], "med": ptoks[len(ptoks) // 2], "p90": ptoks[int(len(ptoks) * 0.9)], "max": ptoks[-1]},
        "child_tokens": {"min": ctoks[0], "med": ctoks[len(ctoks) // 2], "p90": ctoks[int(len(ctoks) * 0.9)], "max": ctoks[-1]},
        "children_per_parent": round(len(chunks) / len(parents), 2),
        "sha256": {
            "parents.jsonl": file_sha256(parents_path),
            "chunks.jsonl": file_sha256(chunks_path),
            docs_filename: file_sha256(docs_path),
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Parent-Child v4 / public_byt_v2 corpora.")
    parser.add_argument("--warehouse", choices=["all", "internal", "public"], default="all")
    args = parser.parse_args()

    snap = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True))
    tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)

    if args.warehouse in ("all", "internal"):
        raw_int = []
        for book in INTERNAL_BOOKS:
            p = INT_STAGING / book / "parents.jsonl"
            raw_int.extend(json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip())
        m_int = build_warehouse(raw_int, warehouse="internal", out_dir=INT_OUT, docs_filename="documents.jsonl", tok=tok)
        print("INTERNAL_V4:", json.dumps(m_int, ensure_ascii=False))

    if args.warehouse in ("all", "public"):
        raw_byt = [json.loads(l) for l in BYT_STAGING.read_text(encoding="utf-8").splitlines() if l.strip()]
        m_byt = build_warehouse(raw_byt, warehouse="public", out_dir=BYT_OUT, docs_filename="byt_documents.jsonl", tok=tok)
        print("PUBLIC_BYT_V2:", json.dumps(m_byt, ensure_ascii=False))


if __name__ == "__main__":
    main()
