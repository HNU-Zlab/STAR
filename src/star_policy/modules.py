# Copyright 2026 MINERVA contributors. All rights reserved.
# Adapted for the STAR inference release; licensed under Apache-2.0.
# See LICENSE, NOTICE and THIRD_PARTY_NOTICES.md.
from __future__ import annotations
import math
import numpy as np
import torch
import torchvision
import einops
from torch import nn, Tensor
from torch.nn import functional as F
from .config import STARConfig as TinyflowConfig
OBS_STATE = 'observation.state'
OBS_IMAGES = 'observation.images'

class FiLM(nn.Module):
    """Feature-wise linear modulation from a conditioning vector."""

    def __init__(self, cond_dim: int, num_channels: int):
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * num_channels)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        (scale, shift) = self.proj(cond).chunk(2, dim=-1)
        return x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]

def _conv3x3(in_ch: int, out_ch: int, stride: int=1, depthwise: bool=False) -> nn.Module:
    """3x3 conv, optionally factorized as depthwise 3x3 + pointwise 1x1 (MobileNet-style)."""
    if not depthwise:
        return nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1)
    return nn.Sequential(nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch), nn.Conv2d(in_ch, out_ch, 1))

class ResidualBlock(nn.Module):

    def __init__(self, channels: int, depthwise: bool=False):
        super().__init__()
        groups = min(8, channels)
        self.conv1 = _conv3x3(channels, channels, depthwise=depthwise)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv2 = _conv3x3(channels, channels, depthwise=depthwise)
        self.norm2 = nn.GroupNorm(groups, channels)

    def forward(self, x: Tensor) -> Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return F.silu(x + h)

class SpatialSoftmax(nn.Module):
    """Spatial soft-argmax over feature maps (Finn et al. 2015), as used in Diffusion Policy."""

    def __init__(self, input_shape: tuple[int, int, int], num_kp: int | None=None):
        super().__init__()
        (self._in_c, self._in_h, self._in_w) = input_shape
        if num_kp is not None:
            self.nets = torch.nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c
        (pos_x, pos_y) = np.meshgrid(np.linspace(-1.0, 1.0, self._in_w), np.linspace(-1.0, 1.0, self._in_h))
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        self.register_buffer('pos_grid', torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features: Tensor) -> Tensor:
        if self.nets is not None:
            features = self.nets(features)
        features = features.reshape(-1, self._in_h * self._in_w)
        attention = F.softmax(features, dim=-1)
        expected_xy = attention @ self.pos_grid
        return expected_xy.view(-1, self._out_c, 2)

class TinyVisionEncoder(nn.Module):
    """Shared task- and camera-conditioned CNN and spatial keypoint pooling."""

    def __init__(self, config: TinyflowConfig, film_cond_dim: int):
        super().__init__()
        widths = config.cnn_widths
        (crop_h, crop_w) = config.image_crop_shape if config.image_crop_shape is not None else config.image_resize_shape or next(iter(config.image_features.values())).shape[1:]
        self.stem = nn.Sequential(nn.Conv2d(3, widths[0], 3, stride=2, padding=1), nn.GroupNorm(min(8, widths[0]), widths[0]), nn.SiLU())
        self.stages = nn.ModuleList()
        self.films = nn.ModuleList()
        for (in_w, out_w) in zip(widths[:-1], widths[1:], strict=True):
            blocks: list[nn.Module] = [_conv3x3(in_w, out_w, stride=2, depthwise=config.cnn_depthwise), nn.GroupNorm(min(8, out_w), out_w), nn.SiLU()]
            blocks += [ResidualBlock(out_w, depthwise=config.cnn_depthwise) for _ in range(config.cnn_blocks_per_stage)]
            self.stages.append(nn.Sequential(*blocks))
            self.films.append(FiLM(film_cond_dim, out_w))
        num_downsamples = len(widths)
        feat_h = crop_h // 2 ** num_downsamples
        feat_w = crop_w // 2 ** num_downsamples
        self.pool = SpatialSoftmax((widths[-1], feat_h, feat_w), num_kp=config.num_keypoints)
        self.out = nn.Linear(config.num_keypoints * 2, config.vision_feature_dim)

    def forward(self, x: Tensor, film_cond: Tensor, return_spatial=False):
        x = self.stem(x)
        for (stage, film) in zip(self.stages, self.films, strict=True):
            x = stage(x)
            x = film(x, film_cond)
        keypoints = self.pool(x)
        vector = self.out(keypoints.flatten(start_dim=1))
        return (vector, x) if return_spatial else vector

class TinyObservationEncoder(nn.Module):
    """Fuses camera views, proprioceptive state, and task embedding into one conditioning vector."""

    def __init__(self, config: TinyflowConfig):
        super().__init__()
        self.config = config
        self.num_cameras = len(config.image_features)
        self.task_embedding = nn.Embedding(config.num_tasks, config.task_embed_dim)
        self.view_embedding = nn.Embedding(self.num_cameras, config.task_embed_dim)
        self.vision_encoder = TinyVisionEncoder(config, film_cond_dim=config.task_embed_dim)
        state_dim = config.robot_state_feature.shape[0]
        self.state_encoder = nn.Sequential(nn.Linear(state_dim, config.state_feature_dim), nn.SiLU(), nn.Linear(config.state_feature_dim, config.state_feature_dim))
        raw_cond_dim = (config.vision_feature_dim * self.num_cameras + config.state_feature_dim) * config.n_obs_steps + config.task_embed_dim
        self.cond_proj = nn.Sequential(nn.Linear(raw_cond_dim, config.cond_dim), nn.SiLU(), nn.Linear(config.cond_dim, config.cond_dim))
        self._setup_image_preprocessing(config)

    def _setup_image_preprocessing(self, config):
        self.resize = torchvision.transforms.Resize(config.image_resize_shape, interpolation=torchvision.transforms.InterpolationMode.BILINEAR, antialias=True)
        self.center_crop = torchvision.transforms.CenterCrop(config.image_crop_shape)

    def _preprocess_images(self, images):
        return self.center_crop(self.resize(images))

    def forward(self, batch: dict[str, Tensor], task_index: Tensor, return_spatial=False):
        state = batch[OBS_STATE]
        if state.dim() == 2:
            state = state.unsqueeze(1)
        (batch_size, n_obs_steps) = state.shape[:2]
        images = batch[OBS_IMAGES]
        if images.dim() == 5:
            images = images.unsqueeze(1)
        task_emb = self.task_embedding(task_index)
        images_flat = einops.rearrange(images, 'b s n c h w -> (b s n) c h w')
        images_flat = self._preprocess_images(images_flat)
        view_ids = torch.arange(self.num_cameras, device=images_flat.device)
        view_emb = self.view_embedding(view_ids)
        film_cond = task_emb[:, None, None, :] + view_emb[None, None, :, :]
        film_cond = film_cond.expand(batch_size, n_obs_steps, self.num_cameras, -1)
        film_cond = einops.rearrange(film_cond, 'b s n e -> (b s n) e')
        encoded = self.vision_encoder(images_flat, film_cond, return_spatial=return_spatial)
        if return_spatial:
            (visual_feats, spatial) = encoded
        else:
            visual_feats = encoded
        visual_feats = einops.rearrange(visual_feats, '(b s n) f -> b (s n f)', b=batch_size, s=n_obs_steps, n=self.num_cameras)
        state_feats = self.state_encoder(state).flatten(start_dim=1)
        raw_cond = torch.cat([visual_feats, state_feats, task_emb], dim=-1)
        cond = self.cond_proj(raw_cond)
        if return_spatial:
            spatial = spatial.reshape(batch_size, n_obs_steps, self.num_cameras, *spatial.shape[1:])[:, -1]
            return (cond, spatial)
        return cond

class SinusoidalPosEmb(nn.Module):

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: Tensor) -> Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)

class RotaryPositionalEmbedding(nn.Module):

    def __init__(self, head_dim: int, max_seq_len: int=512, base: float=10000.0):
        super().__init__()
        assert head_dim % 2 == 0, 'head_dim must be even for RoPE'
        inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2).float() / head_dim)
        self.register_buffer('inv_freq', inv_freq, persistent=False)
        self.max_seq_len = max_seq_len
        t = torch.arange(max_seq_len, dtype=inv_freq.dtype)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer('_cos_cached', emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer('_sin_cached', emb.sin()[None, None, :, :], persistent=False)

    def _rotate_half(self, x: Tensor) -> Tensor:
        x1 = x[..., :x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        seq_len = q.shape[2]
        if seq_len > self.max_seq_len:
            raise ValueError(f'Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}.')
        cos = self._cos_cached[:, :, :seq_len, :].to(q.dtype)
        sin = self._sin_cached[:, :, :seq_len, :].to(q.dtype)
        q_rot = q * cos + self._rotate_half(q) * sin
        k_rot = k * cos + self._rotate_half(k) * sin
        return (q_rot, k_rot)

class RoPEAttention(nn.Module):

    def __init__(self, hidden_size: int, num_heads: int, dropout: float=0.0, max_seq_len: int=512, rope_base: float=10000.0):
        super().__init__()
        assert hidden_size % num_heads == 0
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.qkv_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.dropout_p = dropout
        self.rope = RotaryPositionalEmbedding(head_dim=self.head_dim, max_seq_len=max_seq_len, base=rope_base)

    def forward(self, x: Tensor) -> Tensor:
        (batch_size, seq_len, _) = x.shape
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        (q, k, v) = (qkv[0], qkv[1], qkv[2])
        (q, k) = self.rope(q, k)
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout_p if self.training else 0.0)
        attn_out = attn_out.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size)
        return self.out_proj(attn_out)

def modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    return x * (1 + scale) + shift

class TokenMixer(nn.Module):
    """MLP-Mixer-style token mixing across the action-chunk axis (attention-free)."""

    def __init__(self, seq_len: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(seq_len, hidden)
        self.fc2 = nn.Linear(hidden, seq_len)

    def forward(self, x: Tensor) -> Tensor:
        h = x.transpose(1, 2)
        h = self.fc2(F.gelu(self.fc1(h)))
        return h.transpose(1, 2)

class DiTBlock(nn.Module):
    """DiT-style transformer block with AdaLN-Zero conditioning.

    When `shared_adaln` is given, the modulation MLP is shared across blocks (DiT-Air style)
    instead of owned per-block — a large parameter saving at small scale.
    """

    def __init__(self, config: TinyflowConfig, shared_adaln: nn.Module | None=None):
        super().__init__()
        hidden = config.hidden_dim
        self.head_type = config.head_type
        if config.head_type == 'dit':
            self.attn = RoPEAttention(hidden_size=hidden, num_heads=config.num_heads, dropout=config.dropout, max_seq_len=config.horizon, rope_base=config.rope_base)
        elif config.head_type == 'mixer':
            mix_hidden = max(4, int(config.horizon * config.token_mix_ratio))
            self.attn = TokenMixer(config.horizon, mix_hidden)
        else:
            self.attn = None
        self.norm1 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-06)
        self.norm2 = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-06)
        self.mlp = nn.Sequential(nn.Linear(hidden, hidden * config.mlp_ratio), nn.GELU(approximate='tanh'), nn.Linear(hidden * config.mlp_ratio, hidden))
        self.cond_mode = config.cond_mode
        if self.cond_mode == 'adaln':
            if shared_adaln is not None:
                self.adaln = shared_adaln
            else:
                self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(config.cond_dim, 6 * hidden, bias=True))
        elif self.cond_mode == 'film':
            self.adaln = shared_adaln or nn.Sequential(nn.SiLU(), nn.Linear(config.cond_dim, 4 * hidden, bias=True))
        else:
            self.adaln = None

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        if self.cond_mode == 'adaln':
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = self.adaln(cond).chunk(6, dim=1)
        elif self.cond_mode == 'film':
            (shift_msa, scale_msa, shift_mlp, scale_mlp) = self.adaln(cond).chunk(4, dim=1)
            gate_msa = gate_mlp = torch.ones_like(shift_msa)
        else:
            zero = torch.zeros(x.shape[0], x.shape[2], device=x.device, dtype=x.dtype)
            shift_msa = scale_msa = shift_mlp = scale_mlp = zero
            gate_msa = gate_mlp = torch.ones_like(zero)
        if self.attn is not None:
            attn_input = modulate(self.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
            x = x + gate_msa.unsqueeze(1) * self.attn(attn_input)
        mlp_input = modulate(self.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(mlp_input)
        return x

class FlowTransformer(nn.Module):
    """Direct action decoder evaluated at a fixed zero timestep."""

    def __init__(self, config: TinyflowConfig):
        super().__init__()
        self.config = config
        action_dim = config.action_feature.shape[0]
        self.time_mlp = nn.Sequential(SinusoidalPosEmb(config.timestep_embed_dim), nn.Linear(config.timestep_embed_dim, config.cond_dim), nn.SiLU(), nn.Linear(config.cond_dim, config.cond_dim))
        self.input_proj = nn.Linear(action_dim, config.hidden_dim)
        if config.head_type == 'dit':
            self.pos_embed = None
        else:
            self.pos_embed = nn.Parameter(torch.zeros(1, config.horizon, config.hidden_dim))
        self.cond_mode = config.cond_mode
        if self.cond_mode == 'concat':
            self.cond_to_token = nn.Linear(config.cond_dim, config.hidden_dim)
        else:
            self.cond_to_token = None
        shared_adaln = None
        if config.share_adaln and config.cond_mode in ('adaln', 'film'):
            n_mod = 6 if config.cond_mode == 'adaln' else 4
            shared_adaln = nn.Sequential(nn.SiLU(), nn.Linear(config.cond_dim, n_mod * config.hidden_dim, bias=True))
            if config.cond_mode == 'adaln':
                pass
        self.blocks = nn.ModuleList([DiTBlock(config, shared_adaln=shared_adaln) for _ in range(config.num_layers)])
        self.num_loops = config.num_loops
        if self.num_loops > 1:
            self.loop_embed = nn.Parameter(torch.zeros(self.num_loops, config.cond_dim))
        else:
            self.loop_embed = None
        self.output_proj = nn.Linear(config.hidden_dim, action_dim)

    def forward(self, x: Tensor, timestep: Tensor, cond: Tensor) -> Tensor:
        c = self.time_mlp(timestep) + cond
        h = self.input_proj(x)
        if self.pos_embed is not None:
            h = h + self.pos_embed[:, :h.shape[1]]
        if self.cond_to_token is not None:
            h = h + self.cond_to_token(c).unsqueeze(1)
        for loop in range(self.num_loops):
            c_loop = c if self.loop_embed is None else c + self.loop_embed[loop]
            for block in self.blocks:
                h = block(h, c_loop)
        return self.output_proj(h)
