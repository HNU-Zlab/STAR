"""Check benchmark code and simulator versions against the reference protocol."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
from .protocol import ROOT


def verify_benchmark(kind):
    import libero.libero
    specification = json.loads((ROOT / 'protocols/benchmarks.json').read_text())[kind]
    root = Path(libero.libero.__file__).resolve().parent
    wrong = []
    for name, expected in specification['runtime_python_sha256'].items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            wrong.append(name)
    if wrong:
        raise RuntimeError(f'Unexpected {kind} benchmark source: {wrong}. See docs/DATASETS.md; do not mix LIBERO installations.')
    for name, expected in specification['packages'].items():
        actual = importlib.metadata.version(name)
        if actual != expected:
            raise RuntimeError(f'{kind} requires {name}=={expected}, found {actual}')
    from libero.libero import get_libero_path
    for name, expected in specification.get('task_asset_sha256', {}).items():
        folder, relative = name.split('/', 1)
        asset = Path(get_libero_path('init_states' if folder == 'init_files' else folder)) / relative
        if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Fixed task asset mismatch: {name}')
    return {'repository': specification['repository'], 'commit': specification['commit'],
            'verified_python_files': len(specification['runtime_python_sha256'])}
