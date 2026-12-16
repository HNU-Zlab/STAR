#!/usr/bin/env python3
"""Frozen standard LIBERO / complete LIBERO-Plus evaluation, resumable by task shard."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)


def worker(args, jobs, fingerprint):
    import random
    import numpy as np
    import torch
    from star_policy import STARPolicy, libero_observation
    from star_policy.simulation import EnvironmentBatch
    random.seed(1000)
    np.random.seed(1000)
    torch.manual_seed(1000)
    torch.set_num_threads(args.threads)
    torch.backends.cudnn.benchmark = False
    # Match the reference evaluator's FP32 execution (no AMP).
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    policy = STARPolicy(args.model, 'cpu' if args.gpus == 'cpu' else 'cuda:0')
    limits = {'libero_spatial': 220 if args.benchmark == 'plus' else 280,
              'libero_object': 280, 'libero_goal': 300, 'libero_10': 520}
    output = Path(args.output)
    for index, job in enumerate(jobs):
        if index % args.workers != args.worker_index:
            continue
        path = output / 'episodes' / (job['key'] + '.json')
        if path.exists():
            previous = json.loads(path.read_text())
            if previous.get('fingerprint') != fingerprint:
                raise ValueError(f'Resume fingerprint mismatch: {path}')
            continue
        count = min(job['episodes'], 1) if args.smoke else job['episodes']
        batch_size = min(count, 1 if args.benchmark == 'plus' else 5)
        max_steps = min(2, limits[job['base_suite']]) if args.smoke else limits[job['base_suite']]
        environment = EnvironmentBatch(job, args.benchmark == 'plus', batch_size)
        records = []
        try:
            for start in range(0, count, batch_size):
                seeds = list(range(1000 + start, 1000 + start + batch_size))
                reset = environment.reset(seeds)
                observations = [item[0] for item in reset]
                initial_ids = [int(item[1]) for item in reset]
                policy.reset()
                active = np.ones(batch_size, dtype=bool)
                successes = np.zeros(batch_size, dtype=bool)
                lengths = np.zeros(batch_size, dtype=int)
                action_digest = [hashlib.sha256() for _ in range(batch_size)]
                for step in range(max_steps):
                    frames = [libero_observation(obs) for obs in observations]
                    actions = policy.select_action(np.stack([f[0] for f in frames]),
                                                   np.stack([f[1] for f in frames]),
                                                   [job['policy_task_index']] * batch_size).cpu().numpy()
                    transitions = environment.step(actions, active)
                    for rank, transition in enumerate(transitions):
                        if transition is None:
                            continue
                        action_digest[rank].update(actions[rank].tobytes())
                        observations[rank], success, done = transition
                        successes[rank] |= success
                        lengths[rank] += 1
                        active[rank] = not done
                    if not active.any():
                        break
                for rank in range(min(batch_size, count - start)):
                    records.append({'episode': start + rank, 'seed': seeds[rank],
                                    'initial_state_index': initial_ids[rank], 'steps': int(lengths[rank]),
                                    'success': bool(successes[rank]),
                                    'action_sha256': action_digest[rank].hexdigest()})
        finally:
            environment.close()
        result = {'key': job['key'], 'name': job['name'], 'category': job['category'],
                  'policy_task_index': job['policy_task_index'], 'fingerprint': fingerprint,
                  'smoke': args.smoke, 'episodes': records}
        atomic_json(path, result)
        print(json.dumps({'key': job['key'], 'successes': sum(e['success'] for e in records),
                          'episodes': len(records), 'smoke': args.smoke}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='star_0p59m', help='Model key or weight directory')
    parser.add_argument('--benchmark', choices=['standard', 'plus'], required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--gpus', default='0', help='Physical GPU indices, e.g. 0,1; cpu for policy on CPU')
    parser.add_argument('--workers', type=int, default=1, help='Concurrent task workers in total; each standard worker owns five simulators')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--smoke', action='store_true', help='One job, one episode, two steps; not a benchmark score')
    parser.add_argument('--max-jobs', type=int, help='Partial evaluation; never reported as a complete score')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--worker-index', type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers < 1 or args.threads < 1 or (args.max_jobs is not None and args.max_jobs < 1):
        parser.error('workers, threads, and max-jobs must be positive')
    if not os.environ.get('LIBERO_CONFIG_PATH') and not args.dry_run:
        parser.error('Set LIBERO_CONFIG_PATH to the benchmark-specific config directory; see docs/DATASETS.md')
    from star_policy.protocol import load_jobs, summarize
    from star_policy.policy import resolve_weights
    all_jobs = load_jobs(args.benchmark)
    jobs = all_jobs[:1] if args.smoke else all_jobs[:args.max_jobs]
    directory = resolve_weights(args.model).resolve()
    args.model = str(directory)
    versions = {name: importlib.metadata.version(name) for name in ('torch', 'torchvision', 'numpy', 'safetensors')}
    for name in ('mujoco', 'robosuite', 'Wand'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    source_hash = hashlib.sha256()
    for source_path in sorted((ROOT / 'src/star_policy').glob('*.py')) + [Path(__file__).resolve()]:
        source_hash.update(source_path.name.encode())
        source_hash.update(source_path.read_bytes())
    metadata = {'evaluator_sha256': source_hash.hexdigest(), 'model': json.loads((directory / 'manifest.json').read_text())['files'],
                'benchmark': args.benchmark, 'protocol_sha256': hashlib.sha256(json.dumps(all_jobs, sort_keys=True).encode()).hexdigest(),
                'seed': 1000, 'smoke': args.smoke, 'max_jobs': args.max_jobs,
                'versions': versions, 'matmul_tf32': True, 'cudnn_tf32': True,
                'cudnn_benchmark': False, 'device_kind': 'cpu' if args.gpus == 'cpu' else 'cuda'}
    # Include benchmark code and asset config in the resume identity.
    if not args.dry_run:
        from libero.libero import get_libero_path
        from star_policy.benchmark_check import verify_benchmark
        metadata['benchmark_runtime'] = verify_benchmark(args.benchmark)
        metadata['benchmark_config_sha256'] = hashlib.sha256(
            (Path(os.environ['LIBERO_CONFIG_PATH']) / 'config.yaml').read_bytes()).hexdigest()
    if args.benchmark == 'plus' and not args.dry_run:
        from wand.version import MAGICK_VERSION
        metadata['imagemagick'] = MAGICK_VERSION
    fingerprint = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()
    if args.dry_run:
        print(json.dumps({'jobs': len(jobs), 'episodes': sum(j['episodes'] for j in jobs),
                          'full_jobs': len(all_jobs), 'workers': args.workers, 'gpus': args.gpus,
                          'metadata': metadata}, indent=2))
        return
    if args.worker_index is not None:
        worker(args, jobs, fingerprint)
        return
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    run_file = output / 'run.json'
    if run_file.exists() and json.loads(run_file.read_text())['fingerprint'] != fingerprint:
        raise ValueError('Output belongs to a different model/protocol/runtime. Choose a new output directory.')
    atomic_json(run_file, {'fingerprint': fingerprint, **metadata})
    devices = args.gpus.split(',')
    processes = []
    try:
        for index in range(args.workers):
            device = devices[index % len(devices)]
            env = dict(os.environ, MUJOCO_GL='egl', PYOPENGL_PLATFORM='egl',
                       OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                       OPENBLAS_NUM_THREADS=str(args.threads), PYTHONDONTWRITEBYTECODE='1')
            if device != 'cpu':
                env['CUDA_VISIBLE_DEVICES'] = device
                env['MUJOCO_EGL_DEVICE_ID'] = '0'
                env['STAR_EGL_GPU_UUID'] = subprocess.check_output([
                    'nvidia-smi', '-i', device, '--query-gpu=uuid', '--format=csv,noheader'], text=True).strip()
            command = [sys.executable, '-B', str(Path(__file__).resolve()), *sys.argv[1:], '--worker-index', str(index)]
            log = (output / f'worker_{index:03d}.log').open('a')
            process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            log.close()
            processes.append(process)
        codes = [process.wait() for process in processes]
        records = [json.loads(path.read_text()) for path in sorted((output / 'episodes').rglob('*.json'))]
        for record in records:
            if record.get('fingerprint') != fingerprint:
                raise ValueError('Found results from a different run')
        expected_by_key = {job['key']: job for job in all_jobs}
        for record in records:
            expected = expected_by_key[record['key']]['episodes']
            if not args.smoke and len(record['episodes']) != expected:
                raise ValueError(f'Incomplete episode list: {record["key"]}')
        summary = summarize(records, [job['key'] for job in all_jobs])
        if args.smoke:
            summary['complete'] = False
            summary['note'] = 'Smoke test only; success rates are not benchmark results.'
        atomic_json(output / 'summary.json', summary)
        print(json.dumps(summary, indent=2))
        if any(codes):
            raise RuntimeError(f'Workers failed with exit codes {codes}; inspect worker logs. Errors are not counted as failures.')
    finally:
        # Only terminate subprocess groups launched by this invocation.
        import signal
        for process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        for process in processes:
            if process.poll() is None:
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


if __name__ == '__main__':
    main()
