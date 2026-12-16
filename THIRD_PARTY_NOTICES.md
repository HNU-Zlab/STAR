# Third-party notices

The code and two exported STAR model files in this distribution are released under
[Apache License 2.0](LICENSE). Dependency licenses and external benchmark assets
remain governed by their respective authors.

- **MINERVA**: Copyright 2026 MINERVA contributors. Inference CNN, spatial pooling,
  conditioning and action decoding in `src/star_policy/modules.py` are adapted from
  [MINERVA](https://github.com/k1000dai/MINERVA), Apache-2.0. Changes isolate the
  inference architecture and remove training-only code and random preprocessing.
- **LeRobot**: Copyright 2024-2025 The HuggingFace Inc. team. The online ACT temporal
  ensemble in `src/star_policy/ensemble.py` and inference preprocessing/evaluation
  conventions are adapted from [LeRobot](https://github.com/huggingface/lerobot),
  Apache-2.0. Changes provide a standalone inference API and benchmark runner.
- **LIBERO, LIBERO-PRO and LIBERO-Plus** are separately downloaded evaluation
  dependencies. Their source, meshes, textures and initial-state assets are not
  bundled. See each linked repository and asset distribution for its licenses:
  [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO),
  [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO),
  [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus).

PyTorch, TorchVision, NumPy, einops, safetensors, MuJoCo, robosuite and other
installed libraries retain their upstream licenses. No upstream endorsement is implied.
