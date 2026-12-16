"""Deterministic inference preprocessing for the released LIBERO models."""
import json
from pathlib import Path
import numpy as np
import torch


def quaternion_to_axisangle(quat):
    """LIBERO xyzw convention, matching LeRobot's float32 conversion."""
    quat = torch.as_tensor(quat, dtype=torch.float32)
    single = quat.ndim == 1
    quat = quat.reshape(-1, 4)
    w = quat[:, 3].clamp(-1.0, 1.0)
    denominator = torch.sqrt(torch.clamp(1.0 - w * w, min=0.0))
    result = torch.zeros((len(quat), 3), dtype=quat.dtype, device=quat.device)
    mask = denominator > 1e-10
    result[mask] = quat[mask, :3] / denominator[mask, None] * (2 * torch.acos(w[mask, None]))
    return result[0] if single else result


def libero_observation(raw):
    """Convert one raw simulator observation to policy-oriented RGB and an 8D state.

    This rotates both simulator images by 180 degrees. Do not apply it twice.
    """
    images = np.stack([np.ascontiguousarray(raw[k][::-1, ::-1])
                       for k in ('agentview_image', 'robot0_eye_in_hand_image')])
    state = torch.cat((torch.as_tensor(raw['robot0_eef_pos'], dtype=torch.float32),
                       quaternion_to_axisangle(raw['robot0_eef_quat']),
                       torch.as_tensor(raw['robot0_gripper_qpos'], dtype=torch.float32)))
    return images, state.numpy()


class Normalization:
    def __init__(self, path: str | Path, device):
        self.data = json.loads(Path(path).read_text())
        self.eps = self.data['eps']
        self.stats = {k: {s: torch.tensor(v, dtype=torch.float32, device=device)
                          for s, v in values.items()} for k, values in self.data['features'].items()}

    def images(self, images, camera_keys):
        return torch.stack([(images[:, i] - self.stats[key]['mean']) /
                            (self.stats[key]['std'] + self.eps) for i, key in enumerate(camera_keys)], dim=1)

    def state(self, state):
        stats = self.stats['observation.state']
        denominator = stats['max'] - stats['min']
        denominator = torch.where(denominator == 0, self.eps, denominator)
        return 2 * (state - stats['min']) / denominator - 1

    def action(self, action):
        stats = self.stats['action']
        denominator = stats['max'] - stats['min']
        denominator = torch.where(denominator == 0, self.eps, denominator)
        return (action + 1) / 2 * denominator + stats['min']
