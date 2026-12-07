"""Evaluate the saved A5 v2 adapter on the complete 320-row test split."""

import modal

app = modal.App("dental-a5-v2-heldout-eval")
volume = modal.Volume.from_name("dental-vl-volume")
image = modal.Image.debian_slim(python_version="3.11").pip_install(
    "torch==2.9.1", "torchvision==0.24.1", "transformers==4.57.6",
    "accelerate==1.12.0", "peft==0.18.1", "bitsandbytes==0.49.2",
    "pillow", "jsonschema", "rapidfuzz",
)


@app.function(image=image, gpu="A100-40GB", cpu=4, memory=16384,
              timeout=5400, volumes={"/vol": volume}, retries=0)
def evaluate(run_name: str):
    import hashlib
    import io
    import json
    import re
    import tarfile
    import unicodedata
    from collections import Counter, defaultdict
    from pathlib import Path

    import torch
    from jsonschema import Draft202012Validator
    from peft import PeftModel
    from PIL import Image
    from rapidfuzz.distance import Levenshtein
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration

    volume.reload()
    out = Path('/vol/evaluations') / run_name
    out.mkdir(parents=True, exist_ok=False)
    adapter = Path('/vol/adapter_v2/best')
    adapter_hash = hashlib.sha256((adapter / 'adapter_model.safetensors').read_bytes()).hexdigest()
    base = json.loads((adapter / 'adapter_config.json').read_text())['base_model_name_or_path']
    splits, assets = {}, {}
    with tarfile.open('/vol/data_v2/vision_v2_bundle.tar.gz', 'r|gz') as bundle:
        for item in bundle:
            if not item.isfile():
                continue
            if item.name in ('train.jsonl', 'validation.jsonl', 'test.jsonl'):
                splits[item.name] = [json.loads(line) for line in bundle.extractfile(item)]
            elif item.name.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                assets[item.name] = bundle.extractfile(item).read()
    if tuple(len(splits[s]) for s in ('train.jsonl', 'validation.jsonl', 'test.jsonl')) != (2566, 320, 320):
        raise ValueError('Unexpected dataset split sizes')

    def digest(row):
        return hashlib.sha256(assets[row['image']]).hexdigest()

    seen = {digest(row) for split in ('train.jsonl', 'validation.jsonl') for row in splits[split]}
    prepared = []
    for row in splits['test.jsonl']:
        prompt = next(p['text'] for p in row['conversations'][0]['content'] if p['type'] == 'text')
        schema = json.JSONDecoder().raw_decode(prompt.split('Schema:', 1)[1].lstrip())[0]
        expected = json.loads(row['conversations'][-1]['content'][0]['text'])
        prepared.append((row, prompt, schema, expected, digest(row)))

    processor = AutoProcessor.from_pretrained(base, min_pixels=256 * 28**2, max_pixels=512 * 28**2)
    processor.tokenizer.padding_side = 'left'
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        base, dtype=torch.float16, device_map={'': 0},
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                               bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True))
    model = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()

    def normalized(value):
        return ' '.join(unicodedata.normalize('NFC', value).casefold().split())

    def pathology_names(value):
        return {normalized(p['name']) for p in value['detected_pathologies']}

    records = []
    for start in range(0, len(prepared), 8):
        batch = prepared[start:start + 8]
        prompts, images = [], []
        for row, prompt, _, _, _ in batch:
            pil = Image.open(io.BytesIO(assets[row['image']])).convert('RGB')
            images.append(pil)
            messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': prompt}]}]
            prompts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
        inputs = processor(text=prompts, images=images, padding=True, return_tensors='pt').to('cuda')
        with torch.inference_mode():
            generated = model.generate(**inputs, do_sample=False, max_new_tokens=512,
                                       temperature=None, top_p=None, top_k=None)
        tokens = generated[:, inputs.input_ids.shape[1]:]
        outputs = processor.batch_decode(tokens, skip_special_tokens=True)
        for (row, _, schema, expected, sha), raw in zip(batch, outputs):
            try:
                parsed = json.loads(raw.strip())
                valid = Draft202012Validator(schema).is_valid(parsed)
            except (ValueError, TypeError):
                parsed, valid = None, False
            pred = parsed if valid else {}
            reference_text = normalized(expected.get('extracted_text', ''))
            predicted_text = normalized(pred.get('extracted_text', ''))
            clinical = expected['image_type'] == 'clinical_photo'
            records.append(dict(id=row['id'], source=row['source'], label_class=row['label_class'], image_sha256=sha,
                overlap_with_train_or_validation=sha in seen, raw=raw, prediction=parsed, reference=expected, valid=valid,
                clinical=clinical, image_type_correct=pred.get('image_type') == expected['image_type'],
                pathology_exact=(pathology_names(pred) == pathology_names(expected)) if clinical and valid else False,
                ocr_errors=Levenshtein.distance(reference_text, predicted_text) if reference_text else None,
                ocr_characters=len(reference_text)))
        with (out / 'predictions.jsonl').open('a', encoding='utf-8') as stream:
            for record in records[-len(batch):]:
                stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        if len(records) % 32 == 0 or len(records) == len(prepared):
            print(f'{len(records)}/{len(prepared)} generated', flush=True)
            volume.commit()

    def summarize(items):
        photo = [r for r in items if r['clinical']]
        ocr = [r for r in items if r['ocr_characters']]
        per_class = defaultdict(Counter)
        for r in photo:
            per_class[r['label_class']]['total'] += 1
            per_class[r['label_class']]['exact'] += r['pathology_exact']
        return dict(total=len(items), schema_valid=sum(r['valid'] for r in items),
            image_type_correct=sum(r['image_type_correct'] for r in items),
            clinical_photos=len(photo), pathology_name_exact=sum(r['pathology_exact'] for r in photo),
            pathology_by_class=dict(per_class), ocr_rows=len(ocr),
            ocr_exact=sum(r['ocr_errors'] == 0 for r in ocr),
            ocr_cer=sum(r['ocr_errors'] for r in ocr) / max(1, sum(r['ocr_characters'] for r in ocr)))

    hashes = set()
    clean = []
    for row in records:
        sha = row['image_sha256']
        if not row['overlap_with_train_or_validation'] and sha not in hashes:
            clean.append(row)
            hashes.add(sha)
    summary = dict(base_model=base, adapter_sha256=adapter_hash, split='test', max_new_tokens=512,
                   all_test=summarize(records), no_exact_image_overlap_and_deduplicated=summarize(clean))
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    volume.commit()
    return summary


@app.local_entrypoint()
def main(run_name: str):
    import json
    import re

    if not re.fullmatch(r'[A-Za-z0-9_-]+', run_name):
        raise ValueError('Invalid run name')
    print(json.dumps(evaluate.remote(run_name), ensure_ascii=False, indent=2))
