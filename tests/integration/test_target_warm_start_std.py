"""Warm-start real PPO policies without running a simulator or collecting steps."""
import json
from pathlib import Path
import tempfile
import unittest

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import torch

from panda_cable_grasp.rl.environment import RLConfig, action_interface_version
from panda_cable_grasp.rl.target_node import warm_start_policy


class ShapeEnv(gym.Env):
    action_space = gym.spaces.Box(-1., 1., (5,), dtype=np.float32)
    action_mode = 'task_space_vertical_down'
    rl_config = RLConfig(target_node_task=True, lift_only_mode_enabled=True)

    def __init__(self, dimensions):
        self.observation_space = gym.spaces.Box(-10., 10., (dimensions,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        raise AssertionError('Warm-start verification must not collect training steps')


class WarmStartStdTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name)
        self.source = PPO('MlpPolicy', ShapeEnv(99), n_steps=8, batch_size=8,
                          seed=31, device='cpu')
        self.target = PPO('MlpPolicy', ShapeEnv(109), n_steps=8, batch_size=8,
                          seed=32, device='cpu')
        self.source_std = torch.tensor([.2, .4, .6, .8, .9])
        with torch.no_grad():
            self.source.policy.log_std.copy_(self.source_std.log())
        self.source.num_timesteps = 20_000_000
        self.source.policy.optimizer.state[self.source.policy.log_std] = dict(
            step=torch.tensor(7.), exp_avg=torch.ones(5), exp_avg_sq=torch.ones(5))
        self.source.save(self.path/'source.zip')
        (self.path/'training_config.json').write_text(json.dumps(dict(
            action_mode='task_space_vertical_down',
            rl_interface_version=action_interface_version('task_space_vertical_down', RLConfig()))))
        self.receipt = warm_start_policy(self.target, self.path/'source.zip')

    def tearDown(self):
        self.source.get_env().close()
        self.target.get_env().close()
        self.directory.cleanup()

    def test_actual_sampling_distribution_starts_with_five_unit_std(self):
        torch.testing.assert_close(self.target.policy.log_std, torch.zeros(5), rtol=0, atol=0)
        obs = torch.zeros((3,109))
        distribution = self.target.policy.get_distribution(obs).distribution
        torch.testing.assert_close(distribution.stddev, torch.ones((3,5)), rtol=0, atol=0)
        np.testing.assert_allclose(self.receipt['exploration']['source_action_std'], self.source_std)
        self.assertEqual(self.receipt['exploration']['initial_action_std'], [1.]*5)
        self.assertTrue(self.receipt['exploration']['action_std_trainable'])
        self.assertTrue(any(p is self.target.policy.log_std
                            for group in self.target.policy.optimizer.param_groups
                            for p in group['params']))
        self.assertFalse(self.target.policy.optimizer.state)
        self.assertEqual(self.target.num_timesteps, 0)

    def test_network_weights_means_and_values_are_preserved(self):
        old, new = self.source.policy.state_dict(), self.target.policy.state_dict()
        expanded = {'mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight'}
        for key in old:
            if key in expanded:
                torch.testing.assert_close(new[key][:,:99], old[key], rtol=0, atol=0)
                torch.testing.assert_close(new[key][:,99:], torch.zeros_like(new[key][:,99:]), rtol=0, atol=0)
            elif key != 'log_std':
                torch.testing.assert_close(new[key], old[key], rtol=0, atol=0)
        x = np.random.default_rng(17).normal(size=(8,109)).astype(np.float32)
        before = self.source.predict(x[:,:99], deterministic=True)[0]
        after = self.target.predict(x, deterministic=True)[0]
        np.testing.assert_allclose(after, before, rtol=0, atol=1e-6)
        with torch.no_grad():
            torch.testing.assert_close(self.target.policy.predict_values(torch.as_tensor(x)),
                self.source.policy.predict_values(torch.as_tensor(x[:,:99])), rtol=0, atol=1e-6)

    def test_checkpoint_resume_preserves_subsequent_std_instead_of_resetting(self):
        with torch.no_grad():
            self.target.policy.log_std.fill_(-.25)
        self.target.num_timesteps = 1234
        self.target.save(self.path/'resumed.zip')
        restored = PPO.load(self.path/'resumed.zip', device='cpu')
        torch.testing.assert_close(restored.policy.log_std,
            torch.full((5,),-.25), rtol=0, atol=0)
        self.assertEqual(restored.num_timesteps, 1234)
        self.assertEqual(restored.target_warm_start_exploration['initial_action_std'], [1.]*5)
        self.assertEqual(restored.target_warm_start_exploration['version'], 'reset_unit_std_v1')


if __name__ == '__main__':
    unittest.main()
