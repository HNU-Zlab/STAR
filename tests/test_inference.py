"""CPU checks for checkpoint integrity, streaming state, and benchmark metrics."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from star_policy import STARPolicy
from star_policy.ensemble import ACTTemporalEnsembler
from star_policy.processing import quaternion_to_axisangle, libero_observation
from star_policy.protocol import load_jobs, summarize

torch.set_num_threads(2)


@pytest.mark.parametrize('model', ['star_0p59m', 'star_4p96m'])
def test_released_policy_stream_reset_and_task_boundary(model):
    policy = STARPolicy(model)
    rng = np.random.default_rng(42)
    images = rng.integers(0, 256, (1, 2, 144, 144, 3), dtype=np.uint8)
    state = np.zeros((1, 8), dtype=np.float32)
    first = policy.select_action(images, state, [34]).clone()
    assert first.shape == (1, 7) and torch.isfinite(first).all()
    for _ in range(17):
        assert torch.isfinite(policy.select_action(images, state, [34])).all()
    with pytest.raises(ValueError, match='reset'):
        policy.select_action(images, state, [22])
    policy.reset()
    torch.testing.assert_close(policy.select_action(images, state, [34]), first, rtol=0, atol=0)
    with pytest.raises(ValueError, match='Task ID'):
        policy.select_action(images, state, [40])


def test_online_ensemble_matches_independent_offline_weighted_average():
    ensemble = ACTTemporalEnsembler(.01, 15)
    chunks = torch.randn((22, 2, 15, 7), generator=torch.Generator().manual_seed(21))
    for t in range(len(chunks)):
        start = max(0, t - 14)
        values = torch.stack([chunks[i, :, t-i] for i in range(start, t+1)])
        weights = torch.exp(-.01 * torch.arange(len(values)))[:, None, None]
        reference = (values * weights).sum(0) / weights.sum(0)
        torch.testing.assert_close(ensemble.update(chunks[t]), reference, rtol=2e-6, atol=2e-6)


def test_native_libero_orientation_and_state_convention():
    image = np.arange(4 * 5 * 3, dtype=np.uint8).reshape(4, 5, 3)
    raw = {'agentview_image': image, 'robot0_eye_in_hand_image': image,
           'robot0_eef_pos': np.array([1., 2., 3.]), 'robot0_eef_quat': np.array([0., 0., 0., 1.]),
           'robot0_gripper_qpos': np.array([.01, -.01])}
    images, state = libero_observation(raw)
    np.testing.assert_array_equal(images[0], image[::-1, ::-1])
    np.testing.assert_allclose(state, [1,2,3,0,0,0,.01,-.01])
    torch.testing.assert_close(quaternion_to_axisangle([0,0,1,0]), torch.tensor([0.,0.,np.pi]))


def test_complete_protocol_and_six_category_episode_weights():
    standard, plus = load_jobs('standard'), load_jobs('plus')
    assert len(standard) == 40 and sum(j['episodes'] for j in standard) == 2000
    assert len(plus) == 10030 and len({j['key'] for j in plus}) == 10030
    assert sum(j['episodes'] for j in plus if j['category'] != 'language') == 8493
    assert all(0 <= j['policy_task_index'] < 40 for j in standard + plus)
    rows = [{'key':'a','category':'camera','episodes':[{'success':True}]},
            {'key':'b','category':'robot','episodes':[{'success':False}]*3},
            {'key':'c','category':'language','episodes':[{'success':True}]*4}]
    summary = summarize(rows, ['a','b','c'])
    assert summary['complete']
    assert summary['six_non_language_pooled']['percent'] == 25
    assert summary['all_categories_pooled']['percent'] == 62.5
    with pytest.raises(ValueError, match='Duplicate'):
        summarize(rows + [rows[0]], ['a','b','c'])
