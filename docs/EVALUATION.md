# Evaluation protocol

## Fixed inputs and execution

| Setting | Standard LIBERO | LIBERO-Plus |
|---|---|---|
| Task suites | spatial, object, goal, long (`libero_10`) | corresponding four variant suites |
| Jobs / episodes | 40 / 2,000 | 10,030 / 10,030 |
| Episodes per job | 50 | 1 |
| Environment batch per job | 5 | 1 |
| Initial states | fixed upstream states, indices 0–49 | first corresponding fixed state |
| Episode seeds | 1000–1049 per task | 1000 per variant |
| Raw render resolution | 360×360 | 256×256 |
| Steps: spatial / object / goal / long | 280 / 280 / 300 / 520 | 220 / 280 / 300 / 520 |
| Simulator | MuJoCo 3.3.2, robosuite 1.4.0 | MuJoCo 3.7.0, robosuite 1.4.1 |

Both use two cameras (`agentview`, `robot0_eye_in_hand`), relative OSC_POSE control,
20 Hz, hard resets, ten settling steps with `[0,0,0,0,0,0,-1]`, and the benchmark's
`check_success()` predicate. Settling steps do not consume the policy step budget.

For each standard batch, sub-environment `i` starts from state `i`, then advances
by five on the next explicit episode reset. Finished environments are frozen until
the next batch; they never consume extra initial states through implicit autoreset.
Each simulator runs in a separate spawned process with its own RNG and EGL context.
The policy continues to receive a synchronized batch of five, as in the reference
implementation. Only active episodes are stepped or counted.

Inference is FP32, without AMP. CUDA matrix multiplication and cuDNN permit TF32;
cuDNN benchmarking is disabled, matching the reference evaluation settings.
CPU FP32 export parity is tested separately. Hardware and library changes can
introduce numerical differences in closed-loop execution; a parity check of the
model is not a fresh reproduction of every recorded success rate.

## Policy input and output

Raw simulator images are rotated 180 degrees, converted from uint8 RGB to [0,1],
and normalized with the supplied per-camera mean/std. They are then resized to
144×144 by bilinear interpolation with antialiasing and center-cropped to 128×128.
No random image processing is used at inference.

Each frame's state is eight-dimensional: end-effector XYZ, rotation axis-angle
converted from the simulator's xyzw quaternion, and two gripper joint positions.
State normalization uses the supplied min/max statistics. Two normalized frames
are retained; the first frame is duplicated at episode start.

The full decoded/refined chunk has 16 actions. The first position corresponds to
the previous observation and is removed, leaving 15 future/current predictions.
Temporal ensembling replans on every step, with coefficient 0.01. Positive
coefficients give older predictions slightly higher weight. Actions are then
unnormalized into native seven-dimensional simulator units; no additional clipping,
gripper threshold, candidate sampling, or action transformation is added.

The task ID is an explicit field of the frozen task plan. It selects one of the
checkpoint's 40 task embeddings. Language variants keep their canonical task ID;
these models do not evaluate free-form instruction understanding.

## Scores

Every episode records success, seed, initial-state index, step count, and a digest
of its executed action sequence. `summary.json` reports:

- `categories`: successes, episodes, and percent for each category.
- `all_categories_pooled`: all episodes, including language for Plus (10,030).
- `six_non_language_pooled`: Plus excluding language (8,493).
- `complete`: true only when the entire frozen job list has results.

For category set C, pooled success is `100 * sum(successes[C]) / sum(episodes[C])`.
It is not the arithmetic mean of category percentages. Paper Average is the mean
of the standard LIBERO percentage and the six-category pooled Plus percentage.
Reference experiment counts are supplied in [models.json](../models.json).
The standard summary's non-language field covers all standard episodes; the
six-category name is intended for Plus reporting.

`--smoke` runs one job, one episode and at most two steps. `--max-jobs N` runs a
partial task list. Neither is a complete benchmark result, even when it produces
some success counts. Runtime exceptions cause a nonzero exit status and do not
become failed episodes.

## Parallel evaluation and resume

`--workers N --gpus 0,1` distributes independent task jobs over the given physical
GPU indices. Each worker loads one model; standard workers additionally own five
simulators, Plus workers one. CUDA inference and EGL rendering are mapped to the
same physical GPU by UUID. Choose worker count according to free GPU, CPU and RAM;
this release defaults to one worker and does not inspect or stop unrelated jobs.

Repeat the same command/output directory to resume completed jobs. Checksums of
the model/config/statistics, frozen plan, benchmark source, software versions,
benchmark configuration and evaluation script identify the run. Different inputs
require a new output directory. Worker count/GPU assignment can change without
changing episode seeds or initial-state allocation. The loaded ImageMagick version
is recorded for Plus, since its sensor-noise rendering depends on that library.

The output is stored as `run.json`, `worker_*.log`, per-job `episodes/**/*.json`,
and `summary.json`. No videos are required or written by default.
