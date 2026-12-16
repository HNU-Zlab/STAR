# Copyright 2026 MINERVA contributors. All rights reserved.
# Adapted for the STAR inference release; licensed under Apache-2.0.
# See LICENSE, NOTICE and THIRD_PARTY_NOTICES.md.
import math
import torch
from torch import nn

class ActionRefiner(nn.Module):

    def __init__(self, channels, horizon=16, action_dim=7, dim=64, heads=4, cameras=2, grid=8, delta_scale=1.0):
        super().__init__()
        if dim % heads or dim % 4:
            raise ValueError('Refiner dimension must be divisible by heads and four')
        self.delta_scale = float(delta_scale)
        if not math.isfinite(self.delta_scale):
            raise ValueError('Residual gain must be finite')
        (self.grid, self.cameras, self.horizon) = (grid, cameras, horizon)
        self.action_proj = nn.Linear(action_dim, dim)
        self.visual_proj = nn.Linear(channels, dim)
        self.action_position = nn.Parameter(torch.empty(1, horizon, dim))
        self.camera_position = nn.Parameter(torch.empty(cameras, dim))
        xy = torch.linspace(-1.0, 1.0, grid)
        (yy, xx) = torch.meshgrid(xy, xy, indexing='ij')
        frequency = 10000.0 ** (-torch.arange(dim // 4).float() / max(1, dim // 4))
        x = xx.flatten()[:, None] * frequency[None] * math.pi
        y = yy.flatten()[:, None] * frequency[None] * math.pi
        self.register_buffer('spatial_position', torch.cat([x.sin(), x.cos(), y.sin(), y.cos()], -1))
        self.query_norm = nn.LayerNorm(dim)
        self.visual_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.output_norm = nn.LayerNorm(dim)
        self.output = nn.Linear(dim, action_dim)

    def forward(self, actions, spatial):
        (b, v, c, h, w) = spatial.shape
        if (v, h, w) != (self.cameras, self.grid, self.grid):
            raise ValueError(f'Unexpected spatial shape: {spatial.shape}')
        if actions.shape[1] != self.horizon:
            raise ValueError('Refine the complete chunk before the original history slicing')
        q = self.action_proj(actions) + self.action_position
        z = self.visual_proj(spatial.permute(0, 1, 3, 4, 2).reshape(b, v, h * w, c))
        z = z + self.spatial_position[None, None] + self.camera_position[None, :, None]
        z = self.visual_norm(z.flatten(1, 2))
        query = self.query_norm(q)
        (update, _) = self.attention(query, z, z, need_weights=False)
        x = q + update
        x = x + self.ffn(self.ffn_norm(x))
        return self.delta_scale * self.output(self.output_norm(x))
