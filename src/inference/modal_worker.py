"""Modal cloud GPU worker co-hosting Qwen3, Qwen2.5-1.5B, and Qwen2-VL-2B simultaneously."""
import base64
from contextlib import nullcontext
import io
import json
from pathlib import Path
import re
import time

try:
    import modal
except ImportError:
    modal = None

def _find_adapters_dir() -> Path:
    root_adapters = Path("/root/adapters")
    if root_adapters.is_dir():
        return root_adapters
    curr = Path(__file__).resolve()
    for parent in [curr.parent, *curr.parents]:
        cand = parent / "adapters"
        if cand.is_dir():
            return cand
    cwd_adapters = Path.cwd() / "adapters"
    if cwd_adapters.is_dir():
        return cwd_adapters
    return root_adapters


if modal is not None:
    app = modal.App("dental-multi-agent")

    image = (
        modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.4.0",
            "torchvision>=0.19.0",
            "transformers>=4.48.0",
            "peft>=0.14.0",
            "bitsandbytes>=0.45.0",
            "accelerate>=1.2.0",
            "safetensors>=0.4.5",
            "pillow>=10.4.0",
            "fastapi>=0.115.0",
            "sentencepiece>=0.2.0",
        )
    )
    local_adapters = _find_adapters_dir()
    if local_adapters.is_dir() and str(local_adapters) != "/root/adapters":
        image = image.add_local_dir(str(local_adapters), remote_path="/root/adapters")


    @app.cls(gpu="T4", image=image, timeout=600, scaledown_window=300)
    class DentalModalWorker:
        """Co-hosts all 3 base models & 5 adapters in GPU VRAM concurrently."""

        @modal.enter()
        def setup(self):
            import torch
            from transformers import (
                AutoModelForCausalLM,
                AutoTokenizer,
                BitsAndBytesConfig,
                Qwen2VLForConditionalGeneration,
                Qwen2VLImageProcessor,
                Qwen2VLProcessor,
                Qwen2VLVideoProcessor,
            )
            from peft import PeftModel

            self.adapters_dir = Path("/root/adapters") if Path("/root/adapters").is_dir() else _find_adapters_dir()
            self.dtype = torch.float16
            quant = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=self.dtype,
            )

            # 1. Qwen3-1.7B for A1 (Supervisor), A2 (Internal RAG), A3 (Public RAG)
            self.qwen3_tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B", trust_remote_code=False)
            base_qwen3 = AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen3-1.7B",
                quantization_config=quant,
                device_map={"": 0},
                dtype=self.dtype,
                attn_implementation="sdpa",
                trust_remote_code=False,
            )
            base_qwen3.requires_grad_(False)
            base_qwen3.gradient_checkpointing_disable()
            self.qwen3_model = PeftModel.from_pretrained(
                base_qwen3, str(self.adapters_dir / "supervisor"), adapter_name="a1", is_trainable=False
            )
            self.qwen3_model.load_adapter(str(self.adapters_dir / "internal"), adapter_name="a2", is_trainable=False)
            self.qwen3_model.load_adapter(str(self.adapters_dir / "public"), adapter_name="a3", is_trainable=False)
            self.qwen3_model.eval()
            self.qwen3_model.config.use_cache = True

            # 2. Qwen2.5-1.5B-Instruct for A4 (Synthesis)
            self.synthesis_tokenizer = AutoTokenizer.from_pretrained(
                str(self.adapters_dir / "synthesis"), extra_special_tokens={}
            )
            base_synthesis = AutoModelForCausalLM.from_pretrained(
                "Qwen/Qwen2.5-1.5B-Instruct",
                quantization_config=quant,
                device_map={"": 0},
                dtype=self.dtype,
                attn_implementation="sdpa",
                trust_remote_code=False,
            )
            base_synthesis.requires_grad_(False)
            self.synthesis_model = PeftModel.from_pretrained(
                base_synthesis, str(self.adapters_dir / "synthesis"), is_trainable=False
            )
            self.synthesis_model.eval()

            # 3. Qwen2-VL-2B-Instruct for A5 (Vision)
            adapter_v = self.adapters_dir / "vision"
            self.vision_tokenizer = AutoTokenizer.from_pretrained(str(adapter_v), extra_special_tokens={})
            proc_config = json.loads((adapter_v / "processor_config.json").read_text(encoding="utf-8"))
            img_proc = Qwen2VLImageProcessor.from_dict(proc_config["image_processor"])
            vid_proc = Qwen2VLVideoProcessor.from_dict(proc_config["video_processor"])
            chat_tmpl = (adapter_v / "chat_template.jinja").read_text(encoding="utf-8")
            self.vision_processor = Qwen2VLProcessor(
                image_processor=img_proc,
                tokenizer=self.vision_tokenizer,
                video_processor=vid_proc,
                chat_template=chat_tmpl,
            )
            base_vision = Qwen2VLForConditionalGeneration.from_pretrained(
                "Qwen/Qwen2-VL-2B-Instruct",
                quantization_config=quant,
                device_map={"": 0},
                dtype=self.dtype,
                attn_implementation="sdpa",
                trust_remote_code=False,
            )
            base_vision.requires_grad_(False)
            self.vision_model = PeftModel.from_pretrained(base_vision, str(adapter_v), is_trainable=False)
            self.vision_model.eval()

            vram_mb = torch.cuda.memory_allocated() / 1024**2
            print(f"[Modal] 3 base models & 5 adapters loaded concurrently. VRAM: {vram_mb:.1f} MB", flush=True)

            self.identity = {
                "repo": "modal-concurrent-gpu",
                "revision": "modal-qwen-dental",
                "gpu": torch.cuda.get_device_name(0),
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

        @modal.method()
        def generate(self, request: dict) -> dict:
            import torch
            role = request["role"]
            started = time.perf_counter()

            if role in ("A1", "A2", "A3"):
                messages = request["messages"]
                encoded = self.qwen3_tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True,
                    enable_thinking=False, return_tensors="pt"
                )
                input_ids = encoded["input_ids"] if (isinstance(encoded, dict) or hasattr(encoded, "input_ids")) else encoded
                length = input_ids.shape[1]
                if length > 4096:
                    raise ValueError(f"{role}_INPUT_TOO_LONG: {length} > 4096")
                self.qwen3_model.set_adapter(role.lower())
                input_ids = input_ids.to("cuda")
                max_new = {"A1": 256, "A2": 512, "A3": 384}.get(role, 512)
                with torch.inference_mode(), torch.autocast("cuda", dtype=self.dtype):
                    output = self.qwen3_model.generate(
                        input_ids=input_ids,
                        attention_mask=torch.ones_like(input_ids),
                        max_new_tokens=max_new,
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        use_cache=True,
                        eos_token_id=self.qwen3_tokenizer.eos_token_id,
                        pad_token_id=self.qwen3_tokenizer.pad_token_id or self.qwen3_tokenizer.eos_token_id,
                    )
                generated = output[0, length:]
                raw = self.qwen3_tokenizer.decode(generated, skip_special_tokens=True).strip()
                if not raw:
                    raise RuntimeError(f"Model {role} trả nội dung rỗng")
                limit_reached = len(generated) >= max_new and int(generated[-1]) != self.qwen3_tokenizer.eos_token_id
                return {
                    "id": request["id"],
                    "role": role,
                    "status": "ok",
                    "raw_output": raw,
                    "identity": {"repo": self.identity["repo"], "revision": self.identity["revision"], **self.identity["agents"][role]},
                    "input_tokens": length,
                    "output_tokens": len(generated),
                    "generation_seconds": time.perf_counter() - started,
                    "limit_reached": limit_reached,
                    "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 1),
                }

            if role == "A4":
                text = self.synthesis_tokenizer.apply_chat_template(
                    request["messages"], tokenize=False, add_generation_prompt=True
                )
                inputs = self.synthesis_tokenizer(text, return_tensors="pt", add_special_tokens=False).to("cuda")
                length = inputs["input_ids"].shape[1]
                if length > 4096:
                    raise ValueError("A4_INPUT_TOO_LONG: cần rút gọn ngữ cảnh")
                generation_options = {}
                claims_only = request.get("claims_only", True)
                if claims_only:
                    from transformers import StoppingCriteria, StoppingCriteriaList
                    tokenizer = self.synthesis_tokenizer

                    class ClaimsComplete(StoppingCriteria):
                        def __call__(self, input_ids, scores, **kwargs):
                            tail = tokenizer.decode(input_ids[0, max(length, input_ids.shape[1] - 24):], skip_special_tokens=True)
                            return '"draft_response"' in tail

                    generation_options["stopping_criteria"] = StoppingCriteriaList([ClaimsComplete()])
                with torch.inference_mode():
                    output = self.synthesis_model.generate(
                        **inputs,
                        max_new_tokens=request.get("max_new_tokens", 768),
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        eos_token_id=self.synthesis_tokenizer.eos_token_id,
                        pad_token_id=self.synthesis_tokenizer.pad_token_id,
                        **generation_options,
                    )
                raw = self.synthesis_tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()
                stopped_after_claims = False
                if claims_only and re.search(r',\s*"draft_response"', raw):
                    prefix = re.split(r',\s*"draft_response"', raw, maxsplit=1)[0] + "}"
                    json.loads(prefix)
                    raw, stopped_after_claims = prefix, True
                if not raw:
                    raise RuntimeError("Model A4 trả nội dung rỗng")
                limit_reached = not stopped_after_claims and output.shape[1] - length >= request.get("max_new_tokens", 768) and int(output[0, -1]) != self.synthesis_tokenizer.eos_token_id
                return {
                    "id": request["id"],
                    "role": role,
                    "status": "ok",
                    "raw_output": raw,
                    "identity": {"repo": self.identity["repo"], "revision": self.identity["revision"], **self.identity["agents"][role]},
                    "input_tokens": length,
                    "output_tokens": output.shape[1] - length,
                    "generation_seconds": time.perf_counter() - started,
                    "limit_reached": limit_reached,
                    "stopped_after_claims": stopped_after_claims,
                    "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 1),
                }

            if role == "A5":
                from PIL import Image, ImageOps
                if "image_b64" in request:
                    source = Image.open(io.BytesIO(base64.b64decode(request["image_b64"])))
                elif "image_path" in request and Path(request["image_path"]).is_file():
                    source = Image.open(request["image_path"])
                else:
                    raise ValueError("A5 yêu cầu ảnh (image_b64 hoặc image_path)")
                image = ImageOps.exif_transpose(source).convert("RGB")
                image.thumbnail((1280, 1280))
                chat = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": request["prompt"]}]}]
                text = self.vision_processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                inputs = self.vision_processor(text=[text], images=[image], return_tensors="pt").to("cuda")
                length = inputs["input_ids"].shape[1]
                if length > 4096:
                    raise ValueError("A5_INPUT_TOO_LONG: cần rút gọn ngữ cảnh")
                base_vision = request.get("variant") == "base"
                adapter_context = self.vision_model.disable_adapter() if base_vision else nullcontext()
                with adapter_context, torch.inference_mode():
                    output = self.vision_model.generate(
                        **inputs,
                        max_new_tokens=request.get("max_new_tokens", 768),
                        do_sample=False,
                        temperature=None,
                        top_p=None,
                        top_k=None,
                        repetition_penalty=1.15,
                        eos_token_id=self.vision_tokenizer.eos_token_id,
                        pad_token_id=self.vision_tokenizer.pad_token_id,
                    )
                raw = self.vision_tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()
                if not raw:
                    raise RuntimeError("Model A5 trả nội dung rỗng")
                limit_reached = output.shape[1] - length >= request.get("max_new_tokens", 768) and int(output[0, -1]) != self.vision_tokenizer.eos_token_id
                ident = {**self.identity["agents"][role], "variant": "base", "sha256": None, "adapter": None} if base_vision else self.identity["agents"][role]
                return {
                    "id": request["id"],
                    "role": role,
                    "status": "ok",
                    "raw_output": raw,
                    "identity": {"repo": self.identity["repo"], "revision": self.identity["revision"], **ident},
                    "input_tokens": length,
                    "output_tokens": output.shape[1] - length,
                    "generation_seconds": time.perf_counter() - started,
                    "limit_reached": limit_reached,
                    "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 1),
                }

            raise ValueError(f"Vai trò không xác định: {role}")

        @modal.fastapi_endpoint(method="POST")
        def api(self, request: dict) -> dict:
            try:
                if hasattr(self.generate, "local"):
                    return self.generate.local(request)
                return self.generate(request)
            except Exception as exc:
                import traceback
                return {
                    "id": request.get("id"),
                    "role": request.get("role"),
                    "status": "error",
                    "error": f"{type(exc).__name__}: {str(exc)}",
                    "traceback": traceback.format_exc(),
                }

        @modal.fastapi_endpoint(method="GET")
        def identity(self) -> dict:
            return {"status": "ok", "identity": self.identity}


    @app.local_entrypoint()
    def test_remote():
        """Quick smoke test from terminal via `modal run src/inference/modal_worker.py`."""
        worker = DentalModalWorker()
        print("Sending test request for A1 supervisor...")
        res = worker.generate.remote({
            "id": 1,
            "role": "A1",
            "messages": [
                {"role": "system", "content": "You are a clinical dental supervisor."},
                {"role": "user", "content": json.dumps({"message": "Răng số 46 bị đau buốt khi ăn nhai."})},
            ],
        })
        print("Response received from Modal GPU:", json.dumps(res, indent=2, ensure_ascii=False))
