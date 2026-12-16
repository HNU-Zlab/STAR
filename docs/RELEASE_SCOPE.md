# Public release boundary

Included:

- The two paper model sizes, in safetensors format, with input/output statistics,
  architecture-only configuration, and checksums.
- Observation encoder, spatial pooling, action decoder and visual Refiner inference.
- Deterministic preprocessing, episode history, temporal action ensemble, and task map.
- Frozen standard LIBERO / complete LIBERO-Plus plans, evaluation runner and aggregation.
- Installation, benchmark preparation, model card, tests and export-validation summary.

Not included:

- Training losses, optimization/training strategies, training scripts or launchers.
- The full training data-augmentation pipeline or training configuration snapshots.
- Optimizer/scheduler state, teacher checkpoints, training-only projection modules.
- Real-robot/CALVIN data or weights, baseline weights, or ablation checkpoints.
- Existing experiment directories, private paths, process logs or repository history.

This is a source release for inference and evaluation reproducibility, not complete
training reproducibility. Both weight folders are bundled in the
[GitHub repository](https://github.com/HNU-Zlab/STAR), so evaluation does not depend
on a separate model-hosting service.
