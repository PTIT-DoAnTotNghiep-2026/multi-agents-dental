"""Online English->Vietnamese medical translator for live PubMed abstracts with persistent disk cache."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

PUBMED_EN2VI_SYSTEM_PROMPT = (
    "Bạn là dịch giả y khoa chuyên ngành Răng Hàm Mặt. Hãy dịch trung thực, đầy đủ, sát nghĩa 100% "
    "tóm tắt bài báo khoa học dưới đây từ tiếng Anh sang tiếng Việt y khoa chuẩn xác.\n"
    "Quy tắc bắt buộc:\n"
    "1. Việt hóa đồng nhất tiêu đề mục (GIỚI THIỆU:, PHƯƠNG PHÁP:, KẾT QUẢ:, KẾT LUẬN:, BỐI CẢNH:, MỤC TIÊU:...).\n"
    "2. Giữ nguyên 100% số liệu bằng chữ số (không viết chữ thay số), p-value, KTC 95%, đơn vị, tên thuốc/vật liệu "
    "(SDF, NaF, PRP, MRI, TMD, MID, MMO...) và mã thử nghiệm (NCT..., PROSPERO...).\n"
    "3. Giữ tuyệt đối chính xác chiều so sánh giữa các nhóm can thiệp và từng mốc thời gian.\n"
    "4. Không thêm kiến thức ngoài bài báo, không lược bỏ bất kỳ câu hay số liệu nào, tuyệt đối không thêm "
    "`[ghi chú: ...]` hay lời bình ngoài văn bản gốc.\n"
    "Trả về JSON có duy nhất 1 trường {\"vi\": \"nội dung đã dịch\"}."
)

_EN_DOC_RE = re.compile(
    r"\b(INTRODUCTION|METHODS|RESULTS|CONCLUSIONS?|BACKGROUND|OBJECTIVES?|PURPOSE|DESIGN|MATERIALS)\b"
)
_EDITORIAL_NOTE_RE = re.compile(r"\s*\[ghi chú:[^\]]*\]", re.IGNORECASE)


def is_english_pubmed_doc(doc: Any) -> bool:
    meta = (doc.get("metadata") if isinstance(doc, dict) else getattr(doc, "metadata", None)) or {}
    source = str(meta.get("source") or "").strip().lower()
    pmid = str(meta.get("pmid") or "").strip()
    body = str(meta.get("full_abstract") or (doc.get("content") if isinstance(doc, dict) else getattr(doc, "content", "")) or "")
    if source == "pubmed" or pmid:
        # Already Vietnamese if it has substantial Vietnamese diacritics and no EN abstract headers.
        has_vi = len(re.findall(r"[ăâđêôơưĂÂĐÊÔƠƯà-ỹ]", body)) >= 20
        return not has_vi or bool(_EN_DOC_RE.search(body))
    return bool(_EN_DOC_RE.search(body)) and len(re.findall(r"[ăâđêôơưĂÂĐÊÔƠƯà-ỹ]", body)) < 10


def extract_pubmed_body(doc: Any) -> str:
    meta = (doc.get("metadata") if isinstance(doc, dict) else getattr(doc, "metadata", None)) or {}
    full_abstract = str(meta.get("full_abstract") or "").strip()
    if full_abstract:
        return full_abstract
    title = str((doc.get("title") if isinstance(doc, dict) else getattr(doc, "title", "")) or meta.get("title") or "").strip()
    heading_path = meta.get("heading_path") or []
    body = str((doc.get("content") if isinstance(doc, dict) else getattr(doc, "content", "")) or "").strip()
    if isinstance(heading_path, list) and heading_path and title:
        prefix = f"{title}\n{' > '.join(str(x).strip() for x in heading_path if str(x).strip())}\n"
        if body.startswith(prefix):
            body = body[len(prefix) :].strip()
    return body


class PubMedViTranslator:
    """Translates English PubMed abstracts to Vietnamese via Coarena API with persistent disk cache."""

    def __init__(
        self,
        cache_path: Path | str | None = None,
        *,
        model: str = "gemini-3-8-flash",
        fallback_model: str = "deepseek-v4-1-flash-1017",
        timeout: float = 45.0,
        rpm_per_key: int = 8,
        max_retries: int = 2,
        client_factory: Any = None,
    ) -> None:
        self.cache_path = Path(cache_path) if cache_path else None
        self.model = model
        self.fallback_model = fallback_model
        self.timeout = timeout
        self.rpm_per_key = rpm_per_key
        self.max_retries = max(1, int(max_retries))
        self._client_factory = client_factory
        self._client: Any = None
        self._lock = threading.RLock()
        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        if not self.cache_path or not self.cache_path.is_file():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self._cache = data
        except (OSError, ValueError):
            self._cache = {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(self.cache_path.suffix + ".tmp")
            tmp.write_text(json.dumps(self._cache, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.cache_path)
        except OSError:
            pass

    def _get_client(self) -> Any:
        with self._lock:
            if self._client is None:
                if self._client_factory is not None:
                    self._client = self._client_factory()
                else:
                    from src.training.coarena_client import CoarenaClient
                    self._client = CoarenaClient(
                        primary_model=self.model,
                        fallback_model=self.fallback_model,
                        timeout=self.timeout,
                        rpm_per_key=self.rpm_per_key,
                    )
            return self._client

    def translate_text(self, text: str, *, pmid: str = "") -> tuple[str, dict[str, Any]]:
        clean_en = (text or "").strip()
        if not clean_en:
            return "", {"cached": True, "model": None}
        legacy_key = hashlib.md5(clean_en.encode("utf-8")).hexdigest()
        prompt_ver = hashlib.md5(PUBMED_EN2VI_SYSTEM_PROMPT.encode("utf-8")).hexdigest()[:8]
        key = f"v2:{self.model}:{prompt_ver}:{legacy_key}"
        with self._lock:
            hit = self._cache.get(key)
            if not hit:
                legacy_hit = self._cache.get(legacy_key)
                if legacy_hit and legacy_hit.get("model") in (self.model, self.fallback_model, None):
                    hit = legacy_hit
            if hit and str(hit.get("vi", "")).strip():
                return str(hit["vi"]).strip(), {"cached": True, "model": hit.get("model"), "pmid": pmid or hit.get("pmid", "")}

        started = time.perf_counter()
        client = self._get_client()
        res, used_model = client.chat_json(
            [
                {"role": "system", "content": PUBMED_EN2VI_SYSTEM_PROMPT},
                {"role": "user", "content": clean_en},
            ],
            model=self.model,
            fallback_model=self.fallback_model,
            temperature=0.0,
            max_tokens=2400,
            max_retries=self.max_retries,
        )
        vi = _EDITORIAL_NOTE_RE.sub("", str(res.get("vi", ""))).strip()
        if not vi:
            raise ValueError("PubMed translator returned empty Vietnamese text")
        meta = {
            "cached": False,
            "model": used_model,
            "pmid": pmid,
            "seconds": round(time.perf_counter() - started, 2),
        }
        with self._lock:
            self._cache[key] = {"vi": vi, "model": used_model, "pmid": pmid}
            self._save_cache()
        return vi, meta

    def translate_docs(self, docs: list[Any]) -> tuple[dict[str, str], dict[str, Any]]:
        """Translate English PubMed docs in parallel without mutating original doc objects.

        Returns (context_id -> translated_vi_body, trace_dict).
        """
        targets: list[tuple[str, str, str]] = []
        for idx, doc in enumerate(docs, 1):
            if not is_english_pubmed_doc(doc):
                continue
            meta = (doc.get("metadata") if isinstance(doc, dict) else getattr(doc, "metadata", None)) or {}
            pmid = str(meta.get("pmid") or "").strip()
            body = extract_pubmed_body(doc)
            if body:
                targets.append((f"P{idx}", pmid, body))

        trace: dict[str, Any] = {
            "enabled": True,
            "attempted": len(targets),
            "translated": 0,
            "cache_hits": 0,
            "errors": [],
            "models": [],
        }
        if not targets:
            return {}, trace

        translated: dict[str, str] = {}

        def _work(item: tuple[str, str, str]) -> tuple[str, str | None, dict[str, Any] | None, str | None]:
            cid, pmid, body = item
            try:
                vi, meta = self.translate_text(body, pmid=pmid)
                return cid, vi, meta, None
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                return cid, None, None, f"{cid}: {exc}"

        if len(targets) == 1:
            outcomes = [_work(targets[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(3, len(targets))) as pool:
                outcomes = list(pool.map(_work, targets))

        for cid, vi, meta, err in outcomes:
            if err:
                trace["errors"].append(err)
                continue
            if vi is not None and meta is not None:
                translated[cid] = vi
                trace["translated"] += 1
                if meta.get("cached"):
                    trace["cache_hits"] += 1
                if meta.get("model") and meta["model"] not in trace["models"]:
                    trace["models"].append(meta["model"])

        return translated, trace

    def close(self) -> None:
        if self._client is not None and hasattr(self._client, "close"):
            self._client.close()
            self._client = None
