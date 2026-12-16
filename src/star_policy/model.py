"""STAR's deployed observation encoder, action decoder, and visual Refiner."""
import torch
from torch import nn
from .config import STARConfig
from .modules import TinyObservationEncoder, FlowTransformer
from .refiner import ActionRefiner


class ActionQueries(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, config.horizon, config.action_dim))


class STARModel(nn.Module):
    def __init__(self, config: STARConfig):
        super().__init__()
        self.config = config
        # Names preserve the original inference state dictionary, including shared parameters.
        self.observation_encoder = TinyObservationEncoder(config)
        self.velocity_model = FlowTransformer(config)
        self.objective = ActionQueries(config)
        self.action_refiner = ActionRefiner(
            config.cnn_widths[-1], horizon=config.horizon, action_dim=config.action_dim,
            dim=config.action_refiner_dim, heads=config.action_refiner_heads,
            cameras=len(config.camera_keys), grid=config.image_crop_shape[0] // 16,
            delta_scale=config.action_refiner_delta_scale,
        )

    def forward(self, images, state, task_index, *, return_base=False):
        """Normalized inputs B×2×2×3×H×W, B×2×8, B; normalized output B×16×7."""
        b = images.shape[0]
        cfg = self.config
        if images.ndim != 6 or images.shape[1:4] != (cfg.n_obs_steps, 2, 3):
            raise ValueError('Expected images [batch, history=2, cameras=2, RGB=3, height, width]')
        if state.shape != (b, cfg.n_obs_steps, cfg.state_dim) or task_index.shape != (b,):
            raise ValueError('Invalid state history or task index shape')
        cond, spatial = self.observation_encoder(
            {'observation.images': images, 'observation.state': state}, task_index, return_spatial=True)
        queries = self.objective.queries.expand(b, -1, -1)
        base = self.velocity_model(queries, torch.zeros(b, dtype=cond.dtype, device=cond.device), cond)
        refined = base + self.action_refiner(base, spatial)
        return (refined, base) if return_base else refined
