"""Offline inference, one GPU model family at a time. Never trains or falls back to base."""
import argparse
from contextlib import redirect_stdout, nullcontext
import gc
import json
import re
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore", message=r"Unexpected keyword arguments.*LoraConfig", category=UserWarning)

from scripts import qwen_worker
from src.training.a1_runtime import ROOT, file_hash


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def verify_external(spec):
    base, adapter = ROOT / spec['model_dir'], ROOT / spec['adapter_dir']
    manifest = read(base / 'download_manifest.json')
    if manifest['repo'] != spec['base_model'] or manifest['revision'] != spec['revision']:
        raise ValueError('Sai model nền: ' + spec['base_model'])
    for name, sha in manifest['sha256'].items():
        if file_hash(base / name) != sha:
            raise ValueError('Sai checksum model: ' + name)
    config = read(adapter / 'adapter_config.json')
    if config['base_model_name_or_path'] != spec['base_model']:
        raise ValueError('Adapter khác model nền')
    manifest_path = adapter / 'download_manifest.json'
    imp_path = ROOT / 'outputs/teammate_adapter_import_20261111/verification.json'
    if manifest_path.is_file():
        ad_manifest = read(manifest_path)
        for name, sha in ad_manifest.get('sha256', {}).items():
            if file_hash(adapter / name) != sha:
                raise ValueError('Sai checksum adapter: ' + name)
    elif imp_path.exists():
        imported = read(imp_path)
        expected = next((row for row in imported if Path(row['directory']).resolve() == adapter.resolve()), None)
        if expected:
            for name, sha in expected['hashes'].items():
                if file_hash(adapter / name) != sha:
                    raise ValueError('Sai checksum adapter: ' + name)
    elif not (adapter / 'adapter_model.safetensors').is_file():
        raise ValueError('Thiếu adapter_model.safetensors: ' + str(adapter))
    return {'repo': spec['base_model'], 'revision': spec['revision'], 'variant': 'finetuned',
            'adapter': str(adapter), 'sha256': file_hash(adapter / 'adapter_model.safetensors')}


def verify_a2_a3_4b(spec):
    directory = ROOT / spec['model_dir']
    manifest = read(directory / 'download_manifest.json')
    if manifest['repo'] != spec['base_model'] or manifest['revision'] != spec['revision']:
        raise ValueError('Sai model nền 4B: ' + spec['base_model'])
    for name, sha in manifest['sha256'].items():
        if file_hash(directory / name) != sha:
            raise ValueError('Sai checksum model 4B: ' + name)
    a2_adapter = qwen_worker.verify_run(ROOT / spec['a2_run_dir'], spec, spec.get('a2_protocol'))
    a3_adapter = qwen_worker.verify_run(ROOT / spec['a3_run_dir'], spec, spec.get('a3_protocol'))
    a4_adapter = (
        qwen_worker.verify_run(ROOT / spec['a4_run_dir'], spec, spec.get('a4_protocol'))
        if spec.get('a4_run_dir')
        else None
    )
    identities = {
        'A2': {'repo': spec['base_model'], 'revision': spec['revision'], 'variant': 'finetuned',
               'adapter': str(a2_adapter), 'sha256': file_hash(a2_adapter / 'adapter_model.safetensors'),
               'protocol': spec.get('a2_protocol', 'a2_thinking_v2')},
        'A3': {'repo': spec['base_model'], 'revision': spec['revision'], 'variant': 'finetuned',
               'adapter': str(a3_adapter), 'sha256': file_hash(a3_adapter / 'adapter_model.safetensors'),
               'protocol': spec.get('a3_protocol', 'a3_thinking_v4')},
    }
    if a4_adapter is not None:
        identities['A4'] = {'repo': spec['base_model'], 'revision': spec['revision'], 'variant': 'finetuned',
                            'adapter': str(a4_adapter), 'sha256': file_hash(a4_adapter / 'adapter_model.safetensors'),
                            'protocol': spec.get('a4_protocol', 'a4_synthesis_v2')}
    return directory, a2_adapter, a3_adapter, a4_adapter, identities


class Worker:
    def __init__(self, config):
        self.config = config
        self.model = self.tokenizer = self.processor = self.dtype = None
        self.family = None
        self.identities = {}
        self.a2_a3_4b_artifacts = None
        self.active_4b_adapter = None
        self.a1_cpu_model = self.a1_cpu_tokenizer = self.a1_cpu_identity = None
        if config.get('a2_a3_4b', {}).get('enabled'):
            base4b, ad2, ad3, ad4, ids4b = verify_a2_a3_4b(config['a2_a3_4b'])
            self.a2_a3_4b_artifacts = (base4b, ad2, ad3, ad4)
            self.identities.update(ids4b)
        for key, role in [('synthesis', 'A4'), ('vision', 'A5')]:
            if role in self.identities:
                continue
            if config.get(key, {}).get('enabled', True) and key in config:
                self.identities[role] = verify_external(config[key])
        if config.get('text_models', {}).get('a1_device', 'cuda') == 'cpu':
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            from peft import PeftModel
            directory, adapter1, _, base_id = qwen_worker.verified_artifacts(config['text_models'])
            self.a1_cpu_tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
            base_cpu = AutoModelForCausalLM.from_pretrained(
                directory, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16
            )
            base_cpu.requires_grad_(False)
            self.a1_cpu_model = PeftModel.from_pretrained(
                base_cpu, adapter1, adapter_name='a1', is_trainable=False, local_files_only=True
            ).eval()
            self.a1_cpu_model.config.use_cache = True
            self.a1_cpu_identity = {
                'repo': base_id['repo'], 'revision': base_id['revision'],
                'variant': 'finetuned', 'device': 'cpu', 'adapter': str(adapter1),
                'sha256': file_hash(adapter1 / 'adapter_model.safetensors'),
            }
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
            self.identity = {
                'repo': base_id['repo'], 'revision': base_id['revision'],
                'gpu': gpu_name, 'quantization': 'NF4', 'compute_dtype': 'torch.float16',
                'agents': {'A1': self.a1_cpu_identity, 'A2': {'variant': 'base'}, 'A3': {'variant': 'base'}, 'A4': {'variant': 'base'}},
                'image_agent': False,
            }
            if self.a2_a3_4b_artifacts is not None:
                self.activate('a2_a3_4b')
        else:
            self.activate('qwen3')
        self.identity['agents'].update(self.identities)
        self.identity['image_agent'] = 'A5' in self.identities
        self.identity['execution'] = 'cpu_a1_gpu_4b' if self.a1_cpu_model is not None else 'one_model_family_at_a_time'

    def release(self):
        import torch
        self.model = self.tokenizer = self.processor = None
        self.family = None
        self.active_4b_adapter = None
        gc.collect()
        torch.cuda.empty_cache()

    def _ensure_4b_adapter(self, target):
        import torch
        if self.active_4b_adapter == target:
            return
        _, ad2, ad3, ad4 = self.a2_a3_4b_artifacts
        path_map = {'a2': ad2, 'a3': ad3, 'a4': ad4}
        ad_path = path_map.get(target)
        if ad_path is None:
            raise ValueError(f'Adapter 4B chưa được cấu hình: {target}')
        old = self.active_4b_adapter
        self.model.load_adapter(ad_path, adapter_name=target, is_trainable=False, local_files_only=True)
        for name, param in self.model.named_parameters():
            if 'lora_' in name and f'.{target}.' in name and param.dtype == torch.float32:
                param.data = param.data.to(self.dtype)
        self.model.set_adapter(target)
        if old and old != target:
            self.model.delete_adapter(old)
        self.active_4b_adapter = target
        torch.cuda.empty_cache()

    def activate(self, family):
        if self.family == family:
            return
        import torch
        self.release()
        if family == 'qwen3':
            text_spec = dict(self.config['text_models'])
            if self.a2_a3_4b_artifacts is not None:
                text_spec['a2_variant'] = 'base'
                text_spec.pop('a3_run_dir', None)
            self.model, self.tokenizer, self.dtype, identity = qwen_worker.load(text_spec)
            if not hasattr(self, 'identity'):
                self.identity = identity
        elif family == 'a2_a3_4b':
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            from peft import PeftModel
            spec = self.config['a2_a3_4b']
            base, ad2, ad3, ad4 = self.a2_a3_4b_artifacts
            self.dtype = torch.float16 if spec.get('inference_dtype', 'float16') == 'float16' else torch.bfloat16
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.dtype)
            self.tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                quantization_config=quant, device_map={'': 0}, dtype=self.dtype, attn_implementation='sdpa')
            model.requires_grad_(False)
            model.gradient_checkpointing_disable()
            # Keep only 1 active FP16 LoRA on GPU at a time (~264 MiB saved vs 3 resident LoRAs on 4 GB VRAM);
            # swapping a2 -> a3 -> a4 takes ~0.3s while the 4B NF4 base stays resident on GPU (0s base reload).
            self.model = PeftModel.from_pretrained(model, ad2, adapter_name='a2', is_trainable=False, local_files_only=True)
            del model
            for name, param in self.model.named_parameters():
                if 'lora_' in name and param.dtype == torch.float32:
                    param.data = param.data.to(self.dtype)
            self.active_4b_adapter = 'a2'
            self.model.eval()
            self.model.config.use_cache = True
            gc.collect()
            torch.cuda.empty_cache()
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            from peft import PeftModel, get_peft_model_state_dict
            spec = self.config[family]
            base, adapter = ROOT / spec['model_dir'], ROOT / spec['adapter_dir']
            self.dtype = torch.float16 if self.config['text_models'].get('inference_dtype') == 'float16' else torch.bfloat16
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=self.dtype)
            # New tokenizer exports store extra_special_tokens as a list; 4.57 expects a mapping.
            # All token IDs remain in the unmodified tokenizer.json.
            self.tokenizer = AutoTokenizer.from_pretrained(adapter, local_files_only=True, extra_special_tokens={})
            cls = AutoModelForCausalLM
            if family == 'vision':
                from transformers import Qwen2VLForConditionalGeneration, Qwen2VLProcessor, Qwen2VLImageProcessor, Qwen2VLVideoProcessor
                cls = Qwen2VLForConditionalGeneration
                # The image settings were saved in the newer combined processor format.
                processor_config = read(adapter / 'processor_config.json')
                image_config = processor_config['image_processor']
                image_processor = Qwen2VLImageProcessor.from_dict(image_config)
                video_processor = Qwen2VLVideoProcessor.from_dict(processor_config['video_processor'])
                self.processor = Qwen2VLProcessor(image_processor=image_processor, tokenizer=self.tokenizer,
                    video_processor=video_processor, chat_template=(adapter / 'chat_template.jinja').read_text(encoding='utf-8'))
            model = cls.from_pretrained(base, local_files_only=True, trust_remote_code=False,
                quantization_config=quant, device_map={'': 0}, dtype=self.dtype, attn_implementation='sdpa')
            # Transformers 4.57 uses model.language_model, matching the supplied vision adapter.
            self.model = PeftModel.from_pretrained(model, adapter, local_files_only=True, is_trainable=False)
            del model
            from safetensors.torch import load_file
            saved = load_file(str(adapter / 'adapter_model.safetensors'))
            loaded = get_peft_model_state_dict(self.model)
            if set(saved) != set(loaded) or any(not torch.equal(loaded[k].detach().cpu(),
                    saved[k].to(dtype=loaded[k].dtype)) for k in saved):
                raise ValueError('Adapter nạp thiếu hoặc sai trọng số: ' + str(adapter))
            del saved, loaded
            self.model.eval()
        self.family = family

    def generate(self, request):
        role = request['role']
        if role == 'A1' and self.a1_cpu_model is not None:
            import torch
            spec = self.config['text_models']
            messages = request['messages']
            if not isinstance(messages, list) or not messages or any(
                    m.get('role') not in ('system', 'user', 'assistant') or not isinstance(m.get('content'), str)
                    for m in messages):
                raise ValueError('Messages không hợp lệ')
            prompt = self.a1_cpu_tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors='pt'
            )
            limit = spec.get('max_input_tokens', 4096)
            in_len = int(prompt.shape[1])
            if in_len > limit:
                raise ValueError(f'A1_INPUT_TOO_LONG: {in_len} > {limit}; cần rút gọn hội thoại hoặc ngữ cảnh')
            max_new = spec.get('generation_tokens', {}).get('A1', 256)
            started = time.perf_counter()
            with torch.inference_mode():
                output = self.a1_cpu_model.generate(
                    input_ids=prompt, attention_mask=torch.ones_like(prompt),
                    max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                    use_cache=True, eos_token_id=self.a1_cpu_tokenizer.eos_token_id,
                    pad_token_id=self.a1_cpu_tokenizer.pad_token_id if self.a1_cpu_tokenizer.pad_token_id is not None else self.a1_cpu_tokenizer.eos_token_id,
                )
            generated = output[0, in_len:]
            eos = self.a1_cpu_tokenizer.eos_token_id
            limit_reached = len(generated) >= max_new and (not len(generated) or int(generated[-1]) != eos)
            raw = self.a1_cpu_tokenizer.decode(generated, skip_special_tokens=True).strip()
            if not raw:
                raise RuntimeError('Qwen3 trả nội dung rỗng')
            return {'id': request['id'], 'role': 'A1', 'status': 'ok', 'raw_output': raw,
                    'identity': self.a1_cpu_identity, 'input_tokens': in_len,
                    'output_tokens': len(generated), 'generation_seconds': time.perf_counter() - started,
                    'limit_reached': limit_reached,
                    'allocated_mib': round(torch.cuda.memory_allocated() / 1024**2, 1) if torch.cuda.is_available() else 0.0}
        roles_4b = ('A2', 'A3', 'A4') if (self.a2_a3_4b_artifacts is not None and self.a2_a3_4b_artifacts[3] is not None) else ('A2', 'A3')
        if role in roles_4b and self.a2_a3_4b_artifacts is not None:
            import torch
            self.activate('a2_a3_4b')
            spec = self.config['a2_a3_4b']
            messages = request['messages']
            if not isinstance(messages, list) or not messages or any(
                    m.get('role') not in ('system', 'user', 'assistant') or not isinstance(m.get('content'), str)
                    for m in messages):
                raise ValueError('Messages không hợp lệ')
            prompt = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=True, return_tensors='pt'
            )
            limit = spec.get('max_input_tokens', 4096)
            in_len = int(prompt.shape[1])
            if in_len > limit:
                raise ValueError(f'{role}_INPUT_TOO_LONG: {in_len} > {limit}; cần rút gọn ngữ cảnh')
            self._ensure_4b_adapter(role.lower())
            self.model.eval()
            prompt = prompt.to('cuda')
            max_new = spec.get('generation_tokens', {}).get(role, 2048)
            started = time.perf_counter()
            with torch.inference_mode(), torch.autocast('cuda', dtype=self.dtype):
                output = self.model.generate(
                    input_ids=prompt, attention_mask=torch.ones_like(prompt),
                    max_new_tokens=max_new, do_sample=False, temperature=None, top_p=None, top_k=None,
                    use_cache=True, eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
                )
            generated = output[0, in_len:]
            eos = self.tokenizer.eos_token_id
            limit_reached = len(generated) >= max_new and (not len(generated) or int(generated[-1]) != eos)
            visible = generated[:-1] if len(generated) and int(generated[-1]) == eos else generated
            raw = self.tokenizer.decode(visible, skip_special_tokens=False).strip()
            if not raw:
                raise RuntimeError('Qwen3-4B trả nội dung rỗng')
            del prompt, output
            torch.cuda.empty_cache()
            return {'id': request['id'], 'role': role, 'status': 'ok', 'raw_output': raw,
                    'identity': self.identities[role], 'input_tokens': in_len,
                    'output_tokens': len(generated), 'generation_seconds': time.perf_counter() - started,
                    'limit_reached': limit_reached,
                    'allocated_mib': round(torch.cuda.memory_allocated() / 1024**2, 1)}
        if role in ('A1', 'A2', 'A3'):
            self.activate('qwen3')
            return qwen_worker.generate(self.model, self.tokenizer, self.dtype,
                self.config['text_models'], request, self.identity)
        if role not in self.identities:
            raise ValueError('Agent chưa được cấu hình')
        import torch
        family = 'synthesis' if role == 'A4' else 'vision'
        self.activate(family)
        spec = self.config[family]
        if role == 'A5':
            from PIL import Image, ImageOps
            image_path = Path(request['image_path']).resolve()
            if not image_path.is_relative_to((ROOT / 'outputs/web_uploads').resolve()):
                raise ValueError('Ảnh phải được tải lên web trước')
            with Image.open(image_path) as source:
                image = ImageOps.exif_transpose(source).convert('RGB')
                image.thumbnail((512, 512))
            chat = [{'role': 'user', 'content': [{'type': 'image'},
                {'type': 'text', 'text': request['prompt']}]}]
            text = self.processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(text=[text], images=[image], return_tensors='pt').to('cuda')
        else:
            text = self.tokenizer.apply_chat_template(request['messages'], tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text, return_tensors='pt', add_special_tokens=False).to('cuda')
        length = inputs['input_ids'].shape[1]
        if length > spec.get('max_input_tokens', 4096):
            raise ValueError(role + '_INPUT_TOO_LONG: cần rút gọn ngữ cảnh')
        start = time.perf_counter()
        generation_options = {}
        claims_only = role == 'A4' and spec.get('claims_only', False)
        if claims_only:
            from transformers import StoppingCriteria, StoppingCriteriaList
            tokenizer = self.tokenizer
            class ClaimsComplete(StoppingCriteria):
                def __call__(self, input_ids, scores, **kwargs):
                    tail = tokenizer.decode(input_ids[0, max(length,input_ids.shape[1]-24):],skip_special_tokens=True)
                    return '"draft_response"' in tail
            generation_options['stopping_criteria'] = StoppingCriteriaList([ClaimsComplete()])
        base_vision = role == 'A5' and request.get('variant') == 'base'
        adapter_context = self.model.disable_adapter() if base_vision else nullcontext()
        with adapter_context, torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=spec.get('max_new_tokens', 768),
                do_sample=False, temperature=None, top_p=None, top_k=None,
                eos_token_id=self.tokenizer.eos_token_id, pad_token_id=self.tokenizer.pad_token_id, **generation_options)
        raw = self.tokenizer.decode(output[0, length:], skip_special_tokens=True).strip()
        stopped_after_claims = False
        if claims_only and re.search(r',\s*"draft_response"',raw):
            prefix = re.split(r',\s*"draft_response"',raw,maxsplit=1)[0]+'}'
            json.loads(prefix)  # Only accept a complete, valid key_claims array.
            raw, stopped_after_claims = prefix, True
        if not raw:
            raise RuntimeError('Model trả nội dung rỗng')
        return {'id': request['id'], 'role': role, 'status': 'ok', 'raw_output': raw,
                'identity': ({**self.identities[role],'variant':'base','sha256':None,'adapter':None} if base_vision else self.identities[role]), 'input_tokens': length,
                'output_tokens': output.shape[1] - length, 'generation_seconds': time.perf_counter() - start,
                'limit_reached': not stopped_after_claims and output.shape[1]-length >= spec.get('max_new_tokens',768) and int(output[0,-1]) != self.tokenizer.eos_token_id,
                'stopped_after_claims': stopped_after_claims,
                'allocated_mib': round(torch.cuda.memory_allocated() / 1024**2, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, type=Path)
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            worker = Worker(read(args.config))
        print(json.dumps({'event': 'ready', 'status': 'ok', 'identity': worker.identity}), flush=True)
    except Exception as exc:
        print(json.dumps({'status': 'error', 'error': type(exc).__name__ + ': ' + str(exc)}), flush=True)
        return 1
    for line in sys.stdin:
        request = {}
        try:
            if len(line) > 100000:
                raise ValueError('Request vượt giới hạn')
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                result = worker.generate(request)
        except Exception as exc:
            result = {'id': request.get('id'), 'role': request.get('role'), 'status': 'error',
                      'error': type(exc).__name__ + ': ' + str(exc)}
            if 'worker' in locals():
                worker.release()
        print(json.dumps(result, ensure_ascii=False), flush=True)
    worker.release()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
