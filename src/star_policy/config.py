"""Inference architecture and input schema, without optimization settings."""
from dataclasses import dataclass, fields
from pathlib import Path
from types import SimpleNamespace
import json


@dataclass(frozen=True)
class STARConfig:
    model_name: str
    n_obs_steps: int
    horizon: int
    num_tasks: int
    task_embed_dim: int
    cnn_widths: list[int]
    cnn_blocks_per_stage: int
    cnn_depthwise: bool
    num_keypoints: int
    vision_feature_dim: int
    image_resize_shape: list[int]
    image_crop_shape: list[int]
    state_feature_dim: int
    head_type: str
    token_mix_ratio: float
    cond_mode: str
    hidden_dim: int
    num_layers: int
    num_heads: int
    mlp_ratio: int
    share_adaln: bool
    num_loops: int
    dropout: float
    cond_dim: int
    timestep_embed_dim: int
    rope_base: float
    action_refiner_dim: int
    action_refiner_heads: int
    action_refiner_delta_scale: float
    state_dim: int
    action_dim: int
    camera_keys: list[str]
    task_to_index: dict[str, int]
    temporal_ensemble_coeff: float

    @classmethod
    def load(cls, path: str | Path):
        data = json.loads(Path(path).read_text())
        expected = {f.name for f in fields(cls)}
        if set(data) != expected:
            raise ValueError(f'Invalid inference config fields: {set(data) ^ expected}')
        config = cls(**data)
        if (config.n_obs_steps, config.horizon, config.state_dim, config.action_dim) != (2, 16, 8, 7):
            raise ValueError('This release supports the paper LIBERO models only')
        if len(config.camera_keys) != 2 or sorted(config.task_to_index.values()) != list(range(config.num_tasks)):
            raise ValueError('Invalid camera or task schema')
        if config.head_type not in ('mixer', 'dit') or config.dropout != 0:
            raise ValueError('Unsupported action decoder')
        return config

    @property
    def robot_state_feature(self):
        return SimpleNamespace(shape=(self.state_dim,))

    @property
    def action_feature(self):
        return SimpleNamespace(shape=(self.action_dim,))

    @property
    def image_features(self):
        return {key: SimpleNamespace(shape=(3, 256, 256)) for key in self.camera_keys}
