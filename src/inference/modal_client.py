"""Modal cloud GPU client implementing SharedQwenClient interface for 5 concurrent agents."""
import base64
import json
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request

from src.paths import ROOT, load_config
from src.protocols.supervisor import A1Input, SYSTEM_PROMPT

DEFAULT_IDENTITY = {
    "repo": "modal-concurrent-gpu",
    "revision": "modal-qwen-dental",
    "gpu": "Modal Cloud GPU (Concurrent 3-Model)",
    "quantization": "NF4",
    "compute_dtype": "float16",
    "execution": "all_models_concurrent_on_modal_gpu",
    "image_agent": True,
    "agents": {
        "A1": {"variant": "finetuned", "adapter": "adapters/supervisor", "sha256": "b61a65da90600f67689b9a250d7696b03792e0ba1f431f7d6f3047bada99e2a7"},
        "A2": {"variant": "finetuned", "adapter": "adapters/internal", "sha256": "8b613689ac41da01e00c2b9071c71e4e2e4ef9cc0c71bf5b5eb1c4e6756fd5db"},
        "A3": {"variant": "finetuned", "adapter": "adapters/public", "sha256": "94abbba06e0a87e1c0119e1ef3bf86c44cdbba65505bf0717a6074373ddd9cac"},
        "A4": {"variant": "finetuned", "adapter": "adapters/synthesis", "sha256": "9a4161ae1cc7b88df253b6a8e6ac55f4ab77a63e05a730db0d8d436285cfdab3"},
        "A5": {"variant": "finetuned", "adapter": "adapters/vision", "sha256": "23d49a7488df07924c282f39fe6820b56e331035fedaa0c6b53a3e7240b22d03"},
    },
}


class ModalQwenClient:
    """Seamless drop-in replacement for SharedQwenClient connecting to Modal GPU."""

    # This worker serves the original adapters and answer format.
    a2_protocol = "internal_answer_v1"

    def __init__(self, config_path=None, endpoint_url=None):
        self.config_path = Path(config_path or (ROOT / "config/runtime.json")).resolve()
        self.full_config = load_config(self.config_path) if self.config_path.is_file() else {}
        self.config = self.full_config.get("text_models", {})
        self.modal_config = self.full_config.get("modal", {})
        self.endpoint_url = endpoint_url or os.environ.get("MODAL_ENDPOINT_URL") or os.environ.get("MODAL_API_URL") or self.modal_config.get("endpoint_url")
        self.app_name = self.modal_config.get("app_name", "dental-multi-agent")
        self.cls_name = self.modal_config.get("cls_name", "DentalModalWorker")
        self.lock = threading.RLock()
        self.remote_worker = None
        self.identity = None
        self.sequence = 0
        self.last_call = None

    def _post_http(self, payload):
        timeout = self.config.get("timeout_seconds", 300)
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint_url,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Modal HTTP {exc.code}: {err}") from exc
        except Exception as exc:
            raise RuntimeError(f"Không thể kết nối Modal HTTP endpoint: {exc}") from exc

    def _call_rpc(self, payload):
        if self.remote_worker is None:
            try:
                import modal
            except ImportError as exc:
                raise RuntimeError("Cần cài modal package hoặc cung cấp MODAL_ENDPOINT_URL") from exc
            cls = modal.Cls.from_name(self.app_name, self.cls_name)
            self.remote_worker = cls()
        return self.remote_worker.generate.remote(payload)

    def ensure_started(self):
        with self.lock:
            if self.identity is not None:
                return self.identity
            if self.endpoint_url:
                ident_url = self.endpoint_url.rstrip("/") + "/identity"
                try:
                    req = urllib.request.Request(ident_url, method="GET")
                    with urllib.request.urlopen(req, timeout=15) as resp:
                        data = json.loads(resp.read().decode("utf-8"))
                        if data.get("status") == "ok" and "identity" in data:
                            self.identity = data["identity"]
                            return self.identity
                except Exception:
                    pass
            self.identity = DEFAULT_IDENTITY
            return self.identity

    def generate(self, role, messages=None, **extra):
        if role not in ("A1", "A2", "A3", "A4", "A5"):
            raise ValueError(f"Vai trò không hợp lệ: {role}")
        with self.lock:
            self.ensure_started()
            self.sequence += 1
            request = {**extra, "id": self.sequence, "role": role, "messages": messages}

            # Automatically encode local image file into base64 for remote Modal GPU
            if role == "A5" and "image_path" in extra and "image_b64" not in request:
                img_path = Path(extra["image_path"]).resolve()
                if img_path.is_file():
                    request["image_b64"] = base64.b64encode(img_path.read_bytes()).decode("ascii")

            started = time.perf_counter()
            response = self._post_http(request) if self.endpoint_url else self._call_rpc(request)

            if response.get("status") != "ok":
                raise RuntimeError(response.get("error", "Modal inference trả lỗi"))
            if response.get("id") != self.sequence or response.get("role") != role:
                raise RuntimeError("Modal worker trả kết quả không khớp ID hoặc role yêu cầu")

            expected = self.identity["agents"][role]
            if role == "A5" and extra.get("variant") == "base":
                expected = {"variant": "base", "sha256": None}
            resp_id = response.get("identity", {})
            if resp_id.get("variant") != expected["variant"] or resp_id.get("sha256") != expected.get("sha256"):
                raise RuntimeError("Modal worker dùng sai model hoặc adapter cho tác tử")

            self.last_call = {**response, "milliseconds": (time.perf_counter() - started) * 1000}
            return self.last_call

    def plan(self, context):
        context = A1Input.model_validate(context).model_dump()
        return self.generate("A1", [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False, separators=(",", ":"))}])

    def close(self):
        with self.lock:
            self.remote_worker = None
