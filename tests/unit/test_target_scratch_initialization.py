import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO

from panda_cable_grasp.rl.scratch_initialization import (
    record_scratch_initialization, validate_scratch_resume,
)


class ShapeEnv(gym.Env):
    observation_space = gym.spaces.Box(-10., 10., (109,), dtype=np.float32)
    action_space = gym.spaces.Box(-1., 1., (5,), dtype=np.float32)


@pytest.fixture
def model():
    torch.set_num_threads(1)
    return PPO('MlpPolicy', ShapeEnv(), n_steps=2, batch_size=2, gamma=.995,
               policy_kwargs=dict(activation_fn=torch.nn.ReLU,
                                  net_arch=dict(pi=[256, 256, 128], vf=[256, 256, 128])),
               seed=20261031)


def test_record_does_not_change_fresh_policy(model):
    before = {k: v.clone() for k, v in model.policy.state_dict().items()}
    marker = record_scratch_initialization(model)
    assert marker['source_checkpoint'] is None
    assert marker['actor'] == marker['critic'] == 'random'
    assert marker['initial_action_std'] == [1.] * 5
    assert all(torch.equal(before[k], v) for k, v in model.policy.state_dict().items())
    assert not model.policy.optimizer.state


def test_resume_preserves_learned_std(model):
    marker = record_scratch_initialization(model)
    with torch.no_grad():
        model.policy.log_std.fill_(-.3)
    model.num_timesteps = 100_000
    assert validate_scratch_resume(model) == marker
    assert torch.all(model.policy.log_std == -.3)


def test_resume_rejects_unmarked_weights(model):
    with pytest.raises(ValueError, match='compatible scratch'):
        validate_scratch_resume(model)


def test_rejects_zero_expanded_target_inputs(model):
    with torch.no_grad():
        model.policy.mlp_extractor.policy_net[0].weight[:, 99:].zero_()
    with pytest.raises(ValueError, match='randomly initialized'):
        record_scratch_initialization(model)


def test_cannot_label_trained_model_as_initial(model):
    model.num_timesteps = 1
    with pytest.raises(ValueError, match='zero samples'):
        record_scratch_initialization(model)
