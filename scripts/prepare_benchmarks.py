#!/usr/bin/env python3
"""Configure an existing official benchmark checkout, without downloading demonstrations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', required=True, choices=['standard', 'plus'])
    p.add_argument('--source', required=True, type=Path, help='Root of the pinned official benchmark checkout')
    p.add_argument('--assets', type=Path, help='Mesh/texture assets directory; defaults to source/libero/libero/assets')
    p.add_argument('--bddl-files', type=Path, help='Optional separate BDDL directory')
    p.add_argument('--init-states', type=Path, help='Optional separate fixed initial-state directory')
    p.add_argument('--config-dir', required=True, type=Path)
    p.add_argument('--patch-numpy', action='store_true', help='Apply the published np.float_ -> np.float64 compatibility fix in a Plus checkout')
    args = p.parse_args()
    source = args.source.expanduser().resolve()
    root = source / 'libero/libero'
    if args.patch_numpy:
        if args.benchmark != 'plus':
            p.error('--patch-numpy is only for LIBERO-Plus')
        path = root / 'envs/env_wrapper.py'
        text = path.read_text()
        text = text.replace('maparray = np.empty((mapsize, mapsize), dtype=np.float_)',
                            'maparray = np.empty((mapsize, mapsize), dtype=np.float64)')
        path.write_text(text)
    specification = json.loads((ROOT / 'protocols/benchmarks.json').read_text())[args.benchmark]
    wrong = []
    for name, expected in specification['runtime_python_sha256'].items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            wrong.append(name)
    if wrong:
        raise ValueError(f'Checkout does not match pinned evaluation code: {wrong}')
    assets = (args.assets or root / 'assets').expanduser().resolve()
    values = {'benchmark_root': str(root), 'bddl_files': str((args.bddl_files or root / 'bddl_files').resolve()),
              'init_states': str((args.init_states or root / 'init_files').resolve()), 'assets': str(assets), 'datasets': str(source / 'datasets')}
    for name in ('bddl_files', 'init_states', 'assets'):
        if not Path(values[name]).is_dir():
            raise FileNotFoundError(f'Missing {name}: {values[name]}')
    for name, expected in specification.get('task_asset_sha256', {}).items():
        folder, relative = name.split('/', 1)
        asset = Path(values['init_states' if folder == 'init_files' else folder]) / relative
        if not asset.is_file() or hashlib.sha256(asset.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Fixed task asset mismatch: {name}')
    # Upstream reads this path but evaluation never requires demonstration datasets.
    Path(values['datasets']).mkdir(exist_ok=True)
    args.config_dir.mkdir(parents=True, exist_ok=True)
    path = args.config_dir / 'config.yaml'
    content = '\n'.join(key + ': ' + json.dumps(value) for key, value in values.items()) + '\n'
    if path.exists() and path.read_text() != content:
        raise FileExistsError(f'{path} already contains a different configuration; choose another directory')
    path.write_text(content)
    print(f'Configuration: {path.resolve()}')
    print(f'export PYTHONPATH={source}:$PYTHONPATH')
    print(f'export LIBERO_CONFIG_PATH={args.config_dir.resolve()}')


if __name__ == '__main__':
    main()
