# STAR — inference code and paper checkpoints

[Project page](https://hnu-zlab.github.io/STAR/) · [Paper](https://arxiv.org/abs/2612.23995) · [Installation](docs/INSTALL.md) · [Benchmark assets](docs/DATASETS.md) · [Evaluation](docs/EVALUATION.md) · [Model card](docs/MODEL_CARD.md)

This repository releases the deployed STAR architecture, **the two paper model
sizes**, deterministic preprocessing, and standard LIBERO / complete LIBERO-Plus
evaluation scripts. STAR predicts robot actions from two cameras, two observation
frames, robot state, and a known task ID. A lightweight visual Refiner adjusts the
decoded action chunk using the existing CNN spatial features.

**Release scope:** inference and evaluation reproducibility. Training losses,
training strategies, training scripts, and the full training augmentation pipeline
are not included. This release does not reproduce the training procedure.

## Models and downloads

Weights are ordinary files bundled in this repository; **Git LFS is not required**.
The repository is hosted at [HNU-Zlab/STAR](https://github.com/HNU-Zlab/STAR).
Download each complete directory, including its configuration and normalization.

| Paper model | Download directory | Weight file | LIBERO | Plus six-category Total | Average |
|---|---|---|---:|---:|---:|
| STAR-0.59M | [star_0p59m](weights/star_0p59m/) | [safetensors](weights/star_0p59m/model.safetensors?raw=1) | 96.45 | 65.95 | 81.20 |
| STAR-4.96M | [star_4p96m](weights/star_4p96m/) | [safetensors](weights/star_4p96m/model.safetensors?raw=1) | 97.80 | 66.88 | 82.34 |

These are recorded experiment results, not results of a new evaluation run during
release preparation. Counts, all seven Plus categories, source/export hashes, and
parameter counts are in [models.json](models.json). Plus six-category Total pools
8,493 episodes after excluding language; it is **not** the unweighted category
mean. Average gives equal weight to LIBERO and that Plus Total. Full evaluation
still runs all 10,030 Plus episodes, including language.

Only the two paper checkpoints are released. No real-robot, CALVIN, baseline,
or ablation checkpoints or demonstration data are included.

## Quick start

Clone this repository, then install a matching PyTorch/TorchVision pair and the package:

```bash
git clone https://github.com/HNU-Zlab/STAR.git
cd STAR
python -m pip install -e .
python scripts/download_weights.py
OMP_NUM_THREADS=2 python scripts/infer.py --model star_0p59m --device cpu
OMP_NUM_THREADS=2 python scripts/infer.py --model star_4p96m --device cpu
```

The last two commands use synthetic input to check that inference works; they do
not measure task success. Use `--device cuda:0` for GPU inference. See
[INSTALL.md](docs/INSTALL.md) for the reference versions and simulator environments.

```python
import numpy as np
from star_policy import STARPolicy

policy = STARPolicy("star_0p59m", device="cuda:0")
policy.reset()  # Required at every episode boundary.
images = np.zeros((1, 2, 144, 144, 3), dtype=np.uint8)  # RGB, policy orientation
state = np.zeros((1, 8), dtype=np.float32)
action = policy.select_action(images, state, task_index=[34])  # [1, 7]
```

For **raw LIBERO observations**, use `policy.select_libero_action(obs, task_index)`;
it applies the required image orientation and quaternion-to-axis-angle conversion.
The two paths must not be combined, or images would be rotated twice.
This task-conditioned policy has no language encoder: description lookup selects
one of 40 known IDs. Plus variant suffixes never become language instructions.

## Evaluation

First follow [DATASETS.md](docs/DATASETS.md) in separate standard and Plus
environments. No demonstration dataset is needed for evaluation. With the relevant
benchmark's `PYTHONPATH` and `LIBERO_CONFIG_PATH` exported:

```bash
# First verify renderer, input adapter and policy execution.
python scripts/evaluate.py --benchmark standard --model star_0p59m \
  --gpus 0 --smoke --output outputs/smoke_standard

# Standard LIBERO: all 40 tasks, 50 episodes each.
python scripts/evaluate.py --benchmark standard --model star_0p59m \
  --gpus 0 --workers 1 --output outputs/star_0p59m_standard

# In the Plus environment: all 10,030 variants, including language.
python scripts/evaluate.py --benchmark plus --model star_0p59m \
  --gpus 0,1 --workers 2 --output outputs/star_0p59m_plus
```

Use `star_4p96m` for the second model. Worker count is explicit; one standard
worker owns five simulator subprocesses, whereas one Plus worker owns one.
[Evaluation details](docs/EVALUATION.md) cover seeds, reset semantics, time limits,
aggregation, concurrency, and resume. Runtime errors are reported separately and
are never silently converted into failed episodes.

## Verification and license

```bash
python -m pip install -e '.[test]'
OMP_NUM_THREADS=2 python -m pytest -q
python scripts/check_release.py
```

The inference export was checked against the original implementation for both
sizes: every inference tensor is unchanged, and CPU FP32 chunk and streaming
action comparisons had zero maximum absolute error. See
[validation.json](docs/validation.json) for scope and measurements.

Code and exported STAR weights: [Apache-2.0](LICENSE).
[Third-party notices](THIRD_PARTY_NOTICES.md) list inherited components; benchmark
source and assets retain their own licenses.
