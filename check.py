"""Quick deployment check: no model inference, no network, no GPU allocation."""
import ast
import importlib
import json
import pkgutil
from pathlib import Path
import src
from src.paths import ROOT,load_config,file_hash
from src.retrieval.index import DenseIndex
from src.inference.registry import verify_adapter


def main():
    config=load_config()
    for module in pkgutil.walk_packages(src.__path__,prefix='src.'):
        importlib.import_module(module.name)
    for p in (ROOT/'src').rglob('*.py'):
        tree=ast.parse(p.read_text(encoding='utf8'))
        for node in ast.walk(tree):
            if isinstance(node,ast.ImportFrom) and node.module:
                assert not node.module.startswith(('dental.','scripts.')),str(p)
    for warehouse in ['internal','public']:
        directory=ROOT/config['knowledge'][warehouse+'_index']
        index=DenseIndex(directory)
        for path,sha in index.manifest['source_files'].items():
            assert file_hash(ROOT/path)==sha,path
        print(warehouse+': '+str(len(index.documents))+' chunks; index/corpus checksums OK')
    models=config['text_models']
    assert Path(models['python']).is_file()
    for spec in [models,config['synthesis'],config['vision']]:
        directory=Path(spec['model_dir'])
        manifest=json.loads((directory/'download_manifest.json').read_text(encoding='utf8'))
        assert manifest['repo']==spec['base_model'] and manifest['revision']==spec['revision']
        assert all((directory/name).is_file() for name in manifest['sha256'])
    assert Path(config['knowledge']['query_translation_dir']).is_dir()
    for role in ['A1','A2','A3','A4','A5']:
        entry=config['assets'][role]
        verify_adapter(role,entry['directory'])
    forbidden={'.safetensors','.bin','.pt','.pth','.gguf','.ckpt'}
    assert not [p for p in ROOT.rglob('*') if p.is_file() and '.git' not in p.parts and p.suffix in forbidden and not p.is_relative_to(ROOT/'adapters')]
    print('Imports, 5 local adapter checksums, external base model paths: OK')


if __name__=='__main__':main()
