#!/usr/bin/env python3
"""Audit the inference release's file boundary, checksums and checkpoint tensor names."""
import ast
import gzip
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    from safetensors import safe_open
    from star_policy.config import STARConfig
    from star_policy.protocol import load_jobs
    models = json.loads((ROOT / 'models.json').read_text())['models']
    assert set(models) == {'star_0p59m', 'star_4p96m'}
    folders = {p.name for p in (ROOT / 'weights').iterdir() if p.is_dir()}
    assert folders == set(models), f'Unexpected weight directories: {folders}'
    for key, specification in models.items():
        directory = ROOT / 'weights' / key
        assert {p.name for p in directory.iterdir()} == {'model.safetensors', 'config.json', 'normalization.json', 'manifest.json'}
        STARConfig.load(directory / 'config.json')
        manifest = json.loads((directory / 'manifest.json').read_text())
        assert manifest['files'] == specification['files']
        for name, expected in specification['files'].items():
            assert hashlib.sha256((directory / name).read_bytes()).hexdigest() == expected, f'{key}/{name}'
        with safe_open(directory / 'model.safetensors', framework='pt') as model:
            assert all(not any(part in name.lower() for part in ('projector','teacher','optimizer','progress_head')) for name in model.keys())
    forbidden_names = {'train.py','training.py','trainer.py','train_config.json','optimizer.pt','training_state.pt','.env','id_rsa','id_ed25519'}
    forbidden_imports = {'lerobot','transformers','wandb','accelerate','deepspeed'}
    forbidden_functions = {'compute_loss','distill_loss','train_step','training_step','get_optimizer_preset','get_scheduler_preset'}
    private_prefixes = ('/home/' + 'xinyuanyuan/', '/data0/' + 'xinyuanyuan/', '/data1/' + 'xinyuanyuan/')
    checked = 0
    for path in ROOT.rglob('*'):
        relative = path.relative_to(ROOT)
        if any(part in ('.git','__pycache__','.pytest_cache') or part.endswith('.egg-info') for part in relative.parts):
            continue
        assert not path.is_symlink(), f'Symlink in public release: {relative}'
        if not path.is_file():
            continue
        assert path.name not in forbidden_names, relative
        if path.suffix in ('.py','.json','.md','.txt','.toml','.yml'):
            text = path.read_text()
            assert not any(prefix in text for prefix in private_prefixes), f'Private path: {relative}'
        if path.suffix == '.py' and path.name != 'check_release.py':
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):
                    assert node.name not in forbidden_functions, (relative,node.name)
                if isinstance(node,ast.Import):
                    assert not any(n.name.split('.')[0] in forbidden_imports for n in node.names), relative
                if isinstance(node,ast.ImportFrom) and node.module:
                    assert node.module.split('.')[0] not in forbidden_imports, relative
        checked += 1
    assert len(load_jobs('standard')) == 40
    assert len(load_jobs('plus')) == 10030
    print(f'PASS: two paper checkpoints; hashes, architecture-only configs, tensor names, {checked} public files, no private paths or training entry points.')


if __name__ == '__main__':
    main()
