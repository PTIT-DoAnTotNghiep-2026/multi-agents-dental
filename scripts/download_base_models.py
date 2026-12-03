"""Download pinned Hugging Face base models into data/models/ with SHA-256 manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "assistant_local.json"
INDEX_MANIFEST_PATH = ROOT / "data" / "vectorstore" / "e5_small_internal_v4" / "internal" / "manifest.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_specs() -> list[dict[str, Any]]:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    tm = cfg["text_models"]
    b4 = cfg["a2_a3_4b"]
    vis = cfg["vision"]

    e5_rev = None
    if INDEX_MANIFEST_PATH.is_file():
        idx_m = json.loads(INDEX_MANIFEST_PATH.read_text(encoding="utf-8"))
        e5_rev = idx_m.get("encoder", {}).get("revision")

    specs: list[dict[str, Any]] = [
        {
            "key": "qwen3_1_7b",
            "repo": tm["base_model"],
            "revision": tm["revision"],
            "model_dir": tm["model_dir"],
            "optional": False,
            "role": "A1",
        },
        {
            "key": "qwen3_4b",
            "repo": b4["base_model"],
            "revision": b4["revision"],
            "model_dir": b4["model_dir"],
            "optional": False,
            "role": "A2/A3/A4",
        },
        {
            "key": "qwen2_vl_2b",
            "repo": vis["base_model"],
            "revision": vis["revision"],
            "model_dir": vis["model_dir"],
            "optional": False,
            "role": "A5",
        },
        {
            "key": "e5_small",
            "repo": "intfloat/multilingual-e5-small",
            "revision": e5_rev or "614241f622f53c4eeff9890bdc4f31cfecc418b3",
            "model_dir": f"data/models/intfloat--multilingual-e5-small/{e5_rev or '614241f622f53c4eeff9890bdc4f31cfecc418b3'}",
            "optional": False,
            "role": "Dense Retriever",
        },
        {
            "key": "bge_reranker",
            "repo": "BAAI/bge-reranker-v2-m3",
            "revision": None,
            "model_dir": "data/models/BAAI--bge-reranker-v2-m3/main",
            "optional": False,
            "role": "Cross-Encoder Reranker",
        },
    ]

    nllb_dir = cfg.get("knowledge", {}).get("query_translation_dir")
    if nllb_dir:
        nllb_rev = Path(nllb_dir).name
        specs.append(
            {
                "key": "nllb_600m",
                "repo": "facebook/nllb-200-distilled-600M",
                "revision": nllb_rev,
                "model_dir": nllb_dir,
                "optional": True,
                "role": "PubMed Query Translator",
            }
        )
    return specs


def _write_manifest(target_dir: Path, repo: str, revision: str | None) -> Path:
    hashes = {}
    for p in sorted(target_dir.rglob("*")):
        if not p.is_file() or p.name == "download_manifest.json" or ".huggingface" in p.parts:
            continue
        hashes[p.relative_to(target_dir).as_posix()] = _sha256_file(p)
    manifest = {
        "repo": repo,
        "revision": revision or "main",
        "sha256": hashes,
    }
    out = target_dir / "download_manifest.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def _check_spec(spec: dict[str, Any]) -> tuple[bool, str]:
    target = ROOT / spec["model_dir"]
    if not target.is_dir():
        return False, "missing directory"
    manifest_path = target / "download_manifest.json"
    if not manifest_path.is_file():
        return False, "missing download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("repo") != spec["repo"]:
        return False, f"repo mismatch ({manifest.get('repo')})"
    if spec.get("revision") and manifest.get("revision") != spec["revision"]:
        return False, f"revision mismatch ({manifest.get('revision')})"
    sha_map = manifest.get("sha256", {})
    if not sha_map:
        return False, "empty sha256 manifest"
    missing = [name for name in sha_map if not (target / name).is_file()]
    if missing:
        return False, f"missing {len(missing)} file(s)"
    return True, f"ok ({len(sha_map)} files)"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download or verify pinned base models.")
    parser.add_argument("--only", nargs="+", help="Download/check only selected model keys.")
    parser.add_argument("--skip-optional", action="store_true", help="Skip optional models (e.g. NLLB).")
    parser.add_argument("--check", action="store_true", help="Verify local model folders without downloading.")
    parser.add_argument("--token", default=os.environ.get("HF_TOKEN") or None, help="Optional Hugging Face token.")
    args = parser.parse_args()

    specs = _load_specs()
    if args.only:
        wanted = set(args.only)
        unknown = wanted - {s["key"] for s in specs}
        if unknown:
            raise SystemExit(f"Unknown model key(s): {', '.join(sorted(unknown))}")
        specs = [s for s in specs if s["key"] in wanted]
    if args.skip_optional:
        specs = [s for s in specs if not s["optional"]]

    if args.check:
        all_ok = True
        for s in specs:
            ok, msg = _check_spec(s)
            tag = "OK" if ok else ("SKIP-OPT" if s["optional"] else "MISSING")
            if not ok and not s["optional"]:
                all_ok = False
            print(f"[{tag}] {s['key']} ({s['role']}): {s['repo']} -> {s['model_dir']} [{msg}]")
        return 0 if all_ok else 1

    from huggingface_hub import snapshot_download

    for s in specs:
        target = ROOT / s["model_dir"]
        target.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {s['key']} ({s['repo']} @ {s['revision'] or 'main'}) -> {target}")
        snapshot_download(
            repo_id=s["repo"],
            revision=s["revision"],
            local_dir=str(target),
            local_dir_use_symlinks=False,
            token=args.token,
        )
        mpath = _write_manifest(target, s["repo"], s["revision"])
        print(f"  Wrote {mpath.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
