"""Validate external model assets without copying weights into this project."""
import json
from pathlib import Path
from src.paths import ROOT, file_hash


def registry():
    return json.loads((ROOT/'config/models.json').read_text(encoding='utf8'))['assets']


def verify_adapter(role,directory):
    directory=ROOT/Path(directory)
    entry=registry()[role]
    if directory.resolve()!=(ROOT/entry['directory']).resolve():
        raise ValueError('Sai đường dẫn adapter '+role)
    for name,sha in entry['sha256'].items():
        if file_hash(directory/name)!=sha: raise ValueError('Sai checksum adapter '+role+': '+name)
    config=json.loads((directory/'adapter_config.json').read_text(encoding='utf8'))
    if config.get('peft_type')!='LORA' or config.get('modules_to_save'):
        raise ValueError('Chỉ hỗ trợ LoRA không thay embedding/head')
    return directory


def verify_base(spec):
    raw = spec['model_dir']
    path = Path(raw)
    directory = path if path.is_absolute() else (ROOT / path)
    manifest_file = directory / 'download_manifest.json'
    if not manifest_file.is_file():
        raise FileNotFoundError(f'Chưa có file manifest tại {manifest_file}; model nền chưa được chuẩn bị')
    manifest = json.loads(manifest_file.read_text(encoding='utf8'))
    if manifest['repo']!=spec['base_model'] or manifest['revision']!=spec['revision']:
        raise ValueError('Sai model nền: '+spec['base_model'])
    for name,sha in manifest['sha256'].items():
        if file_hash(directory/name)!=sha: raise ValueError('Sai checksum model: '+name)
    return directory,manifest


def checked_model(name):
    if name!='reranker': raise ValueError('Không dùng model phụ này: '+name)
    raw=registry()['reranker']['directory']
    path=Path(raw)
    directory=path if path.is_absolute() else (ROOT/path)
    manifest_file=directory/'download_manifest.json'
    if not manifest_file.is_file():
        raise FileNotFoundError(f'Chưa có file manifest tại {manifest_file}; model reranker chưa được chuẩn bị')
    manifest=json.loads(manifest_file.read_text(encoding='utf8'))
    if manifest['repo']!='BAAI/bge-reranker-v2-m3' or manifest['revision']!='953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e':
        raise ValueError('Sai reranker đã chốt')
    for name,sha in manifest['sha256'].items():
        if file_hash(directory/name)!=sha: raise ValueError('Sai checksum reranker: '+name)
    return directory,dict(repo=manifest['repo'],revision=manifest['revision'],sha256=manifest['sha256'])
