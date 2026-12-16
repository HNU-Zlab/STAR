# Benchmark code and assets

Evaluation requires simulator source, BDDL task definitions, fixed initial states,
meshes and textures. It **does not require demonstration datasets** or an account
with access to the authors' storage. Assets are downloaded from their upstream
publishers and are not redistributed here.

## Standard LIBERO

The recorded standard evaluations used the unperturbed four LIBERO suites through
the pinned LIBERO-PRO source below. This is a **standard LIBERO evaluation**, not a
Pro perturbation evaluation. Preserving the same source avoids silently changing
task order or simulator implementation.

```bash
mkdir -p external
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git external/LIBERO-PRO
git -C external/LIBERO-PRO checkout eafdb809426b13153aa1e4c42d6601844217dfec
python scripts/prepare_benchmarks.py --benchmark standard \
  --source external/LIBERO-PRO --config-dir external/config_standard
export PYTHONPATH="$PWD/external/LIBERO-PRO${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$PWD/external/config_standard"
```

Use the standard environment from [INSTALL.md](INSTALL.md), without another
installed `libero` package. The checkout supplies `libero/libero/bddl_files`,
`init_files` and `assets`. If assets have already been obtained separately from
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), supply `--assets /path/to/assets`.
If BDDL and initial states are stored separately, also supply `--bddl-files` and
`--init-states`. The 40 standard BDDL files and 40 initial-state files are checked
against frozen hashes, which match the pinned upstream Git blobs.
The script checks paths and source hashes and creates a dedicated configuration;
it does not overwrite an existing different configuration.

## LIBERO-Plus

Use the separate Plus environment. Obtain the pinned official source and asset
archive:

```bash
git clone https://github.com/sylvestf/LIBERO-plus.git external/LIBERO-plus
git -C external/LIBERO-plus checkout 4976dc30028e805ff8094b55501d532c48fec182
curl -L --fail --retry 5 --continue-at - \
  'https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/dd2bd61b7d9a6fef1abc52d606e983b41886a149/assets.zip' \
  -o external/libero_plus_assets.zip
```

Verify the archive SHA-256 before extraction:

```text
96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf
```

```bash
sha256sum external/libero_plus_assets.zip
unzip -o external/libero_plus_assets.zip -d external/LIBERO-plus/libero/libero
python scripts/prepare_benchmarks.py --benchmark plus \
  --source external/LIBERO-plus --config-dir external/config_plus --patch-numpy
export PYTHONPATH="$PWD/external/LIBERO-plus${PYTHONPATH:+:$PYTHONPATH}"
export LIBERO_CONFIG_PATH="$PWD/external/config_plus"
```

The extracted `assets/` directory must contain `new_objects`, `textures`,
`articulated_objects`, `scenes`, and the other upstream assets. The archive expands
to about 8.95 GB, in addition to the checkout. Keep the official BDDL and init files.
The one compatibility patch replaces removed `np.float_` with `np.float64` in the
upstream sensor-noise implementation; the resulting file is checked against the
same hash used in the recorded experiments.

The fixed [Plus plan](../protocols/libero_plus_jobs.json.gz) contains all 10,030
variants, their categories and **explicit canonical policy task IDs**. Filenames
with table/view/noise suffixes are benchmark identifiers, not policy instructions.
The script validates each variant name against the loaded benchmark before use.

## Preflight

```bash
python scripts/evaluate.py --benchmark standard --model star_0p59m \
  --gpus 0 --smoke --output outputs/smoke_standard
# In the Plus environment, use --benchmark plus and a separate output directory.
```

The recorded standard inputs are rendered at 360×360; Plus inputs at 256×256.
Both go through the model's deterministic 144×144 resize and 128×128 center crop.
Frozen protocol details are in [EVALUATION.md](EVALUATION.md).
