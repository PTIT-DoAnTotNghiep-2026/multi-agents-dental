"""Thread-safe Coarena API client with per-key rate pacing, key rotation, and model fallback."""
from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from typing import Any

import httpx
from dotenv import load_dotenv

from src.training.a2_v5_protocol import ROOT_DIR


class CoarenaClient:
    """Pooled OpenAI-compatible HTTP client rotating across active Coarena keys."""

    def __init__(
        self,
        keys: list[str] | None = None,
        base_url: str | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
        rpm_per_key: int = 28,
        timeout: float = 90.0,
    ) -> None:
        load_dotenv(ROOT_DIR / ".env")
        self.base_url = (base_url or os.getenv("COARENA_BASE_URL") or "https://coarena.ai/api/v1").rstrip("/")
        if keys is not None:
            self.keys = [k.strip() for k in keys if k.strip()]
        else:
            raw = os.getenv("COARENA_API_KEYS") or os.getenv("COARENA_API_KEY") or ""
            self.keys = [k.strip() for k in raw.split(",") if k.strip()]
        if not self.keys:
            raise ValueError("No Coarena API keys configured in .env")
        self.primary_model = primary_model or os.getenv("COARENA_MODEL") or "gpt-6-1-terra"
        self.fallback_model = fallback_model or os.getenv("COARENA_FALLBACK_MODEL") or "gemini-4-carbon"
        self.rpm_per_key = rpm_per_key
        self._lock = threading.Lock()
        self._idx = 0
        self._active = [True] * len(self.keys)
        self._key_sems = [threading.Semaphore(2) for _ in self.keys]
        self._timestamps: list[deque[float]] = [deque() for _ in self.keys]
        self._client = httpx.Client(
            timeout=timeout,
            headers={"User-Agent": "Mozilla/5.0", "Content-Type": "application/json"},
            limits=httpx.Limits(max_connections=36, max_keepalive_connections=18),
        )

    def _acquire_key_slot(self) -> tuple[int, str]:
        while True:
            wait_for = 0.0
            with self._lock:
                active_indices = [i for i, ok in enumerate(self._active) if ok]
                if not active_indices:
                    raise RuntimeError("All Coarena API keys exhausted daily quota or failed")
                now = time.monotonic()
                chosen = None
                for step in range(len(self.keys)):
                    slot = (self._idx + step) % len(self.keys)
                    if not self._active[slot]:
                        continue
                    q = self._timestamps[slot]
                    while q and now - q[0] >= 60.5:
                        q.popleft()
                    if len(q) < self.rpm_per_key:
                        q.append(now)
                        self._idx = (slot + 1) % len(self.keys)
                        chosen = slot
                        break
                if chosen is not None:
                    return chosen, self.keys[chosen]
                # Compute earliest timestamp expiry across active keys
                earliest = min(self._timestamps[i][0] for i in active_indices if self._timestamps[i])
                wait_for = max(0.25, 60.6 - (now - earliest))
            time.sleep(min(wait_for, 5.0))

    def _deactivate_slot(self, slot: int) -> None:
        with self._lock:
            self._active[slot] = False

    def chat_json(
        self,
        messages: list[dict[str, str]],
        *,
        model: str | None = None,
        fallback_model: str | None = None,
        temperature: float = 0.3,
        max_tokens: int = 3200,
        max_retries: int = 6,
    ) -> tuple[dict[str, Any], str]:
        """Call Coarena chat/completions expecting JSON object output; returns (parsed_json, model_used)."""
        primary = model or self.primary_model
        backup = fallback_model if fallback_model is not None else self.fallback_model
        models = [primary] + ([backup] if backup and backup != primary else [])
        last_err: Exception | None = None

        for attempt in range(max_retries):
            use_model = models[min(attempt // 3, len(models) - 1)]
            slot, api_key = self._acquire_key_slot()
            payload: dict[str, Any] = {
                "model": use_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
            }
            if use_model in ("gemini-4-carbon", "gemini-3-8-flash", "gpt-6-1-terra", "gpt-6-1-sol"):
                payload["reasoning_effort"] = "low"

            try:
                with self._key_sems[slot]:
                    resp = self._client.post(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {api_key}"},
                        json=payload,
                    )
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"].get("content") or ""
                    parsed = _extract_json_object(content)
                    return parsed, use_model
                if resp.status_code in (402, 403) or (resp.status_code == 429 and "usd" in resp.text.lower()):
                    self._deactivate_slot(slot)
                    last_err = RuntimeError(f"Key slot {slot+1} quota/auth HTTP {resp.status_code}: {resp.text[:200]}")
                    continue
                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = RuntimeError(f"HTTP {resp.status_code} ({use_model}): {resp.text[:220]}")
                    time.sleep(min(10.0, 1.5 * (1.6 ** attempt)))
                    continue
                raise RuntimeError(f"HTTP {resp.status_code} ({use_model}): {resp.text[:300]}")
            except Exception as exc:
                last_err = exc
                time.sleep(min(8.0, 1.2 * (1.5 ** attempt)))

        raise RuntimeError(f"Coarena failed after {max_retries} attempts: {last_err}")

    def close(self) -> None:
        self._client.close()


def _extract_json_object(text: str) -> dict[str, Any]:
    s = text.strip()
    if s.startswith("```"):
        s = s.strip("`")
        if s.lower().startswith("json"):
            s = s[4:].strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        obj = json.loads(s[start : end + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError(f"Model did not return valid JSON object: {text[:200]!r}")
