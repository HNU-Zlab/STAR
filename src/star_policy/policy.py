"""Streaming inference: history, action decoding, temporal ensemble, and output units."""
from collections import deque
from pathlib import Path
import hashlib
import json
import torch
from safetensors.torch import load_model
from .config import STARConfig
from .model import STARModel
from .processing import Normalization, libero_observation
from .ensemble import ACTTemporalEnsembler

ROOT = Path(__file__).resolve().parents[2]


def resolve_weights(model):
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    path = ROOT / 'weights' / model
    if not path.is_dir():
        raise FileNotFoundError(f'Model {model!r} not found; pass a weight directory or download it first')
    return path


class STARPolicy:
    def __init__(self, model='star_0p59m', device='cpu', *, verify=True):
        self.directory = resolve_weights(model)
        self.device = torch.device(device)
        self.config = STARConfig.load(self.directory / 'config.json')
        if verify:
            manifest = json.loads((self.directory / 'manifest.json').read_text())
            for name, expected in manifest['files'].items():
                actual = hashlib.sha256((self.directory / name).read_bytes()).hexdigest()
                if actual != expected:
                    raise ValueError(f'Checksum mismatch for {name}')
        self.model = STARModel(self.config).to(self.device)
        load_model(self.model, str(self.directory / 'model.safetensors'), strict=True, device=str(self.device))
        self.model.eval()
        self.normalization = Normalization(self.directory / 'normalization.json', self.device)
        self.reset()

    def reset(self):
        """Call once at the start of every episode (or synchronized batch of episodes)."""
        self._images = deque(maxlen=self.config.n_obs_steps)
        self._state = deque(maxlen=self.config.n_obs_steps)
        self._batch_size = None
        self._task_ids = None
        self._ensemble = ACTTemporalEnsembler(self.config.temporal_ensemble_coeff,
                                              self.config.horizon - self.config.n_obs_steps + 1)

    def task_id(self, description):
        """Lookup of one of 40 known tasks; not free-form language encoding."""
        try:
            return self.config.task_to_index[description]
        except KeyError as exc:
            raise ValueError('Unknown task description; use the canonical task or explicit protocol task ID') from exc

    @torch.inference_mode()
    def select_action(self, images, state, task_index):
        """Inputs: uint8 RGB [B,2,H,W,3], float state [B,8], int task [B].

        Images must already have policy orientation; use select_libero_action for raw LIBERO.
        Output [B,7] has the original simulator action units. No action clipping is added.
        """
        self.model.eval()
        images = torch.as_tensor(images, device=self.device)
        if images.dtype != torch.uint8 or images.ndim != 5 or images.shape[1] != 2 or images.shape[-1] != 3:
            raise ValueError('Expected uint8 RGB images [batch,2,height,width,3]')
        b = images.shape[0]
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        task = torch.as_tensor(task_index, dtype=torch.long, device=self.device).reshape(-1)
        if state.shape != (b, 8) or task.shape != (b,) or not torch.isfinite(state).all():
            raise ValueError('Expected finite state [batch,8] and task IDs [batch]')
        if (task < 0).any() or (task >= self.config.num_tasks).any():
            raise ValueError('Task ID outside the released 40-task mapping')
        if self._batch_size is not None and (b != self._batch_size or not torch.equal(task, self._task_ids)):
            raise ValueError('Batch size/task changed within an episode; call reset() first')
        self._batch_size, self._task_ids = b, task.clone()
        images = images.permute(0, 1, 4, 2, 3).float() / 255
        images = self.normalization.images(images, self.config.camera_keys)
        state = self.normalization.state(state)
        self._images.append(images)
        self._state.append(state)
        while len(self._images) < self.config.n_obs_steps:
            self._images.append(images)
            self._state.append(state)
        chunk = self.model(torch.stack(list(self._images), dim=1),
                           torch.stack(list(self._state), dim=1), task)
        action = self._ensemble.update(chunk[:, self.config.n_obs_steps - 1:])
        return self.normalization.action(action)

    def select_libero_action(self, raw_observation, task_index):
        images, state = libero_observation(raw_observation)
        return self.select_action(images[None], state[None], [task_index])[0].cpu().numpy()
