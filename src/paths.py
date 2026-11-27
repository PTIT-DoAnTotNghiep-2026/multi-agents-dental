"""Project paths and process utilities; no training dependencies."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def file_hash(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def load_config(path=None):
    path=Path(path or ROOT/'config/runtime.json')
    config=json.loads(path.read_text(encoding='utf8'))
    models=ROOT/config.get('models_file','config/models.json')
    loaded = {**config, **json.loads(models.read_text(encoding='utf8'))}
    if overrides := config.get('text_models_overrides'):
        loaded['text_models'] = {**loaded['text_models'], **overrides}
    return loaded


def terminate_worker(process):
    if os.name=='nt':
        subprocess.run(['taskkill','/PID',str(process.pid),'/T','/F'],capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW,check=False)
    if process.poll() is None: process.kill()
