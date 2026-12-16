#!/usr/bin/env python3
"""Predict one action from a safe NumPy input file, or run a synthetic smoke test."""
import argparse
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from star_policy import STARPolicy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='star_0p59m')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--input', type=Path, help='NPZ with images uint8 [B,2,H,W,3], state [B,8], task_index [B]')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    policy = STARPolicy(args.model, args.device)
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            action = policy.select_action(data['images'], data['state'], data['task_index']).cpu().numpy()
    else:
        action = policy.select_action(np.zeros((1,2,144,144,3), dtype=np.uint8),
                                      np.zeros((1,8), dtype=np.float32), [34]).cpu().numpy()
        print('Synthetic smoke test; this action is not a benchmark result.')
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, action)
    print(action)


if __name__ == '__main__':
    main()
