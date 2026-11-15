"""Persistent offline inference with one Qwen3 base and role-specific LoRA adapters."""
from contextlib import nullcontext
import json
from pathlib import Path
import sys
import time

from src.paths import ROOT, file_hash


def verified_artifacts(spec):
    from src.inference.registry import verify_adapter, verify_base
    directory, identity = verify_base(spec)
    return directory, verify_adapter('A1', spec['a1_adapter_dir']), verify_adapter('A2', spec['a2_adapter_dir']), identity


def load(spec):
    import torch
    from peft import PeftModel
    directory, adapter1, adapter2, identity = verified_artifacts(spec)
    if spec.get("inference_dtype") == "float16":
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if not torch.cuda.is_available():
            raise RuntimeError("Inference yêu cầu CUDA")
        dtype = torch.float16
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(directory, local_files_only=True,
            trust_remote_code=False, device_map={"": 0}, dtype=dtype, attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
        model.requires_grad_(False)
    else:
        raise ValueError("Clean runtime requires inference_dtype=float16")
    model.gradient_checkpointing_disable()
    model = PeftModel.from_pretrained(model, adapter1, adapter_name="a1", is_trainable=False,
                                      local_files_only=True)
    if adapter2 is not None:
        model.load_adapter(adapter2, adapter_name="a2", is_trainable=False, local_files_only=True)
    adapter3 = None
    if spec.get('a3_adapter_dir'):
        from src.inference.registry import verify_adapter
        adapter3 = verify_adapter('A3', spec['a3_adapter_dir'])
        model.load_adapter(adapter3, adapter_name='a3', is_trainable=False, local_files_only=True)
    model.eval()
    model.config.use_cache = True
    identity = {"repo": identity["repo"], "revision": identity["revision"],
                "gpu": torch.cuda.get_device_name(0), "quantization": "NF4", "compute_dtype": str(dtype),
                "agents": {"A1": {"variant": "finetuned", "adapter": str(adapter1),
                           "sha256": file_hash(adapter1 / "adapter_model.safetensors")},
                           "A2": ({"variant": "finetuned", "adapter": str(adapter2),
                           "sha256": file_hash(adapter2 / "adapter_model.safetensors")} if adapter2 is not None else {"variant": "base"}),
                           "A3": {"variant": "base"}, "A4": {"variant": "base"}}, "image_agent": False}
    if adapter3 is not None:
        identity["agents"]["A3"] = {"variant": "finetuned", "adapter": str(adapter3),
            "sha256": file_hash(adapter3 / "adapter_model.safetensors")}
    return model, tokenizer, dtype, identity


def generate(model, tokenizer, dtype, spec, request, identity):
    import torch
    role = request["role"]
    if role not in ("A1", "A2", "A3", "A4"):
        raise ValueError("Vai trò không hợp lệ")
    messages = request["messages"]
    if not isinstance(messages, list) or not messages or any(
            m.get("role") not in ("system", "user", "assistant") or not isinstance(m.get("content"), str)
            for m in messages):
        raise ValueError("Messages không hợp lệ")
    prompt = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt")
    limit = spec.get("max_input_tokens", 4096)
    if prompt.shape[1] > limit:
        raise ValueError(f'{role}_INPUT_TOO_LONG: {prompt.shape[1]} > {limit}; cần rút gọn hội thoại hoặc ngữ cảnh')
    adapted = identity["agents"][role]["variant"] == "finetuned"
    if adapted:
        model.set_adapter(role.lower())
    adapter_context = nullcontext() if adapted else model.disable_adapter()
    model.eval()
    prompt = prompt.to("cuda")
    started = time.perf_counter()
    with adapter_context, torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        output = model.generate(input_ids=prompt, attention_mask=torch.ones_like(prompt),
            max_new_tokens=spec.get("generation_tokens", {}).get(role, 512), do_sample=False,
            temperature=None, top_p=None, top_k=None, use_cache=True,
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    generated = output[0, prompt.shape[1]:]
    eos = tokenizer.eos_token_id
    limit_reached = len(generated) >= spec.get("generation_tokens", {}).get(role, 512) and (not len(generated) or int(generated[-1]) != eos)
    raw = tokenizer.decode(generated, skip_special_tokens=True).strip()
    if not raw:
        raise RuntimeError("Qwen3 trả nội dung rỗng")
    return {"id": request["id"], "role": role, "status": "ok", "raw_output": raw,
            "identity": {"repo": identity["repo"], "revision": identity["revision"], **identity["agents"][role]},
            "input_tokens": prompt.shape[1], "output_tokens": len(generated),
            "generation_seconds": time.perf_counter() - started,
            "limit_reached": limit_reached,
            "allocated_mib": round(torch.cuda.memory_allocated() / 1024**2, 1)}

