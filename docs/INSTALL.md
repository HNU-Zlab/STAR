# Installation

Use Linux with an NVIDIA driver and EGL support for headless benchmark rendering.
Pure inference also works on CPU. Use an **editable installation from this checkout**
so the package can locate the bundled weights and protocols; this release is a
GitHub source distribution, not a standalone inference wheel.

## Inference only

```bash
python3.13 -m venv .venv-inference
source .venv-inference/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/inference.txt
python -m pip install -e . --no-deps
python scripts/download_weights.py
OMP_NUM_THREADS=2 python scripts/infer.py --model star_0p59m
```

The reference environment uses Python 3.13, PyTorch 2.11.0+cu128,
TorchVision 0.26.0+cu128, NumPy 2.2.6, einops 0.8.2 and safetensors 0.8.0.
Select PyTorch wheels appropriate for your installed driver. Other matching
PyTorch/TorchVision versions may run inference, but cross-version benchmark
numbers have not been validated by this release.

## Benchmark environments

Standard LIBERO and LIBERO-Plus use different MuJoCo/robosuite versions. Create
**two environments**, rather than replacing packages in an active environment:

```bash
python3.13 -m venv .venv-standard
source .venv-standard/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/libero-standard.txt
python -m pip install -e . --no-deps
```

For Plus, repeat with `.venv-plus` and `requirements/libero-plus.txt`.
The reference standard simulator is MuJoCo 3.3.2 / robosuite 1.4.0; Plus is
MuJoCo 3.7.0 / robosuite 1.4.1. The evaluator verifies these versions and the
benchmark's Python source hashes before running.

Plus sensor perturbations additionally require ImageMagick and its Wand binding:

```bash
sudo apt-get install libegl1 libexpat1 libfontconfig1 libmagickwand-dev
```

The recorded Plus runs used ImageMagick **7.1.1 Q16HDRI**. Distribution packages may
provide ImageMagick 6; Wand may still import, but this does not establish exact
sensor-noise equivalence. Use an isolated ImageMagick 7 installation matching the
recorded version for the closest reproduction. The evaluator records the loaded
ImageMagick version. It never changes system libraries or other users' environments.
See the official [LIBERO-Plus installation instructions](https://github.com/sylvestf/LIBERO-plus).

Then follow [DATASETS.md](DATASETS.md) to obtain and configure the pinned benchmark
code and assets. Run the two-step `--smoke` evaluation before a full evaluation.

## Downloading weights

Both model directories are already present. `python scripts/download_weights.py`
verifies their SHA-256 hashes without accessing the network. To restore missing
files from the checked-out commit, run

```bash
git restore --source=HEAD -- weights
```

To download the same revision directly from GitHub, run

```bash
python scripts/download_weights.py --repo HNU-Zlab/STAR --revision "$(git rev-parse HEAD)"
```

The two complete weight directories are also available from
[HNU-Zlab/STAR](https://github.com/HNU-Zlab/STAR/tree/main/weights).
