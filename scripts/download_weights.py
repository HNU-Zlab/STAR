#!/usr/bin/env python3
"""Verify bundled weights or download them from an explicitly supplied public repository."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request
ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=['all', 'star_0p59m', 'star_4p96m'], default='all')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--repo', help='Published GitHub owner/repository (not a URL)')
    source.add_argument('--hf-repo', help='Published Hugging Face model repository')
    p.add_argument('--revision', help='Pinned commit/revision; required for downloads')
    args = p.parse_args()
    if (args.repo or args.hf_repo) and not args.revision:
        p.error('Supply --revision for reproducible downloads')
    models = json.loads((ROOT / 'models.json').read_text())['models']
    for key, specification in models.items():
        if args.model not in ('all', key):
            continue
        files = dict(specification['files'])
        manifest = ROOT / 'weights' / key / 'manifest.json'
        # The manifest is already supplied with this repository, not fetched from an unknown server.
        if not manifest.is_file():
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text(json.dumps({k: v for k, v in specification.items() if k != 'reference_results'}, indent=2) + '\n')
        for name, expected in files.items():
            target = manifest.parent / name
            if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == expected:
                print(f'OK {key}/{name}')
                continue
            if args.repo:
                url = f'https://raw.githubusercontent.com/{args.repo}/{args.revision}/weights/{key}/{name}'
            elif args.hf_repo:
                url = f'https://huggingface.co/{args.hf_repo}/resolve/{args.revision}/weights/{key}/{name}'
            else:
                raise FileNotFoundError(f'{target} is absent or has a different checksum. Restore it from this release, or provide a published --repo and --revision.')
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as stream:
                    temporary = Path(stream.name)
                    with urllib.request.urlopen(url, timeout=120) as response:
                        while chunk := response.read(1024 * 1024):
                            stream.write(chunk)
                if hashlib.sha256(temporary.read_bytes()).hexdigest() != expected:
                    raise ValueError(f'Download checksum mismatch: {key}/{name}')
                temporary.replace(target)
                print(f'Downloaded {key}/{name}')
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
