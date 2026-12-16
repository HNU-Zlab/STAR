# Model card

## Released models

Only the two paper checkpoints are included. Their release names refer to the
paper's complete model parameter counts:

| Name | Paper/source parameters | Exported inference parameters | Decoder | Refiner residual gain |
|---|---:|---:|---|---:|
| STAR-0.59M (`star_0p59m`) | 591,199 | 584,926 | Mixer, hidden 96 | 1.0 |
| STAR-4.96M (`star_4p96m`) | 4,955,903 | 4,939,390 | DiT, hidden 256 | 0.001 |

The unused progress-prediction head is omitted from each inference export. It
has no connection to action generation. All inference-path weights are unchanged;
the export's safetensors hash therefore differs from the original checkpoint hash.
Both hashes, byte-independent tensor parity checks, and exact parameter counts
are recorded in [models.json](../models.json) and [validation.json](validation.json).
Training-only feature projection is not part of the deployed network.

The small model has a depthwise CNN with widths [32,64,112,160], 48 spatial keypoints
and 96-dimensional per-camera features. The large model uses ordinary convolutions,
widths [32,64,128,256], 64 keypoints and 128-dimensional per-camera features.
Both combine task/view conditioning, two-frame robot state, direct action-chunk
decoding and one Refiner cross-attention block. The Refiner reuses the latest CNN
feature map from each camera, and returns a scaled residual added to the original
action chunk. Its hidden dimension is 64 and it has four attention heads.

No teacher model, language model, iterative denoising procedure, training projector,
or additional CNN forward pass is required at deployment. Necessary architecture
and deterministic inference settings are in each model's `config.json`.

## API

`STARPolicy(model, device)` loads a bundled model key or a complete external weight
directory. It verifies configuration, statistics and weight checksums, strictly
loads the inference tensors, and uses evaluation mode.

`select_action(images, state, task_index)` accepts:

- `images`: uint8 RGB, shape `[B,2,H,W,3]`, cameras in external/wrist order, already
  oriented as policy images. Floating-point image arrays are rejected to avoid
  silently applying a second division by 255.
- `state`: finite float array `[B,8]`, in native unnormalized simulator units.
- `task_index`: integer array `[B]`, IDs 0–39, using the supplied task mapping.

It returns a device tensor `[B,7]` in native action units. It manages two-frame
history and the online temporal ensemble. Reset it at each episode boundary; batch
size and task assignment cannot change mid-episode.

`select_libero_action(raw_observation, task_index)` adapts one unmodified LIBERO
observation and returns a NumPy action `[7]`. Do not rotate the images before
calling this adapter.

The lower-level `STARModel.forward` consumes normalized history tensors and returns
a full normalized chunk `[B,16,7]`. It intentionally does not handle raw pixels,
normalization, chunk slicing or ensembling; use `STARPolicy` for deployment/evaluation.

## Intended use and scope

The released inputs, action units, normalization and task map are specific to the
40 LIBERO tasks. These checkpoints are not the separately adapted real-robot or
CALVIN checkpoints. No real-robot recordings are included.

The release supports testing the published policies and inspecting their deployed
architecture. It does not include the procedure needed to reproduce training.
Full Plus evaluation includes language variants for protocol completeness; task-ID
conditioning must not be interpreted as language generalization.
