"""Real PPO/worker/checkpoint smoke checks with a synthetic, bank-free task."""
from copy import deepcopy
from functools import partial

import gymnasium as gym
import numpy as np
import pytest
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor

from panda_cable_grasp.rl.adaptive_scene_sampling import sampling_state
from panda_cable_grasp.rl.async_rollouts import FixedQuotaPPO, FixedQuotaVecEnv
from panda_cable_grasp.rl.rollout_curriculum import (
    ALL_SCENES, CONSOLIDATION_MIX, FAST_PROTOCOL, RolloutMotionCurriculum,
    checkpoint_phase, checkpoint_terminal_sampling, configure_env,
)


class AdaptiveProbeEnv(gym.Env):
    def __init__(self, saved):
        self.observation_space = gym.spaces.Box(-1., 1., (2,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1., 1., (1,), dtype=np.float32)
        self.first_reset_weights = None
        configure_env(self, 14, terminal_sampling=saved)

    def set_rollout_curriculum(self, phase, names, probabilities, difficulties):
        self.pending = (phase, names, probabilities, difficulties)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        phase, names, probabilities, difficulties = self.pending
        if self.first_reset_weights is None:
            self.first_reset_weights = dict(zip(names, probabilities))
        name = str(self.np_random.choice(names, p=probabilities))
        self.episode_info = dict(scenario_name=name, rollout_episode_phase=phase,
            rollout_episode_difficulty=difficulties[name], success=name != ALL_SCENES[2],
            loaded_lift=True, ever_grasped=True, lift_attempt=True)
        self.steps = 0
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        self.steps += 1
        return np.zeros(2, dtype=np.float32), 1., self.steps == 2, False, self.episode_info.copy()


@pytest.mark.parametrize('sampler', ['sync', 'async_fixed_quota'])
def test_real_optimizer_boundary_and_checkpoint_roundtrip(tmp_path, sampler):
    torch.set_num_threads(1)
    state = sampling_state(ALL_SCENES, CONSOLIDATION_MIX, 1_000_000)

    def vector(saved):
        factories = [partial(AdaptiveProbeEnv, saved), partial(AdaptiveProbeEnv, saved)]
        raw = (DummyVecEnv(factories) if sampler == 'sync' else
               FixedQuotaVecEnv(factories, start_method='spawn'))
        return VecMonitor(raw)

    cls = PPO if sampler == 'sync' else FixedQuotaPPO
    env = vector(state)
    try:
        model = cls('MlpPolicy', env, n_steps=4, batch_size=4, n_epochs=1,
                    policy_kwargs=dict(net_arch=[8]), device='cpu', seed=42)
        model.num_timesteps = 1_499_996
        model.rollout_gate_state = dict(version=FAST_PROTOCOL['version'], phase=14,
            scene_family='cable_x075_v1', terminal_sampling=state)
        callback = RolloutMotionCurriculum(output_dir=tmp_path/'first')
        model.learn(total_timesteps=16, reset_num_timesteps=False, callback=callback)
        saved = deepcopy(model.rollout_gate_state['terminal_sampling'])
        assert model.num_timesteps == 1_500_012 and model._n_updates == 2
        assert saved['update_count'] == 1
        assert saved['last_update_timesteps'] == 1_500_004
        assert saved['next_update_timesteps'] == 2_000_000
        assert sum(saved['weights'].values()) == pytest.approx(1.)
        assert all(.08-1e-12 <= value <= .30+1e-12 for value in saved['weights'].values())
        assert max(abs(saved['weights'][n]-state['weights'][n]) for n in ALL_SCENES) <= .03+1e-12
        path = tmp_path/'model.zip'
        model.save(path)
    finally:
        env.close()

    assert checkpoint_phase(path) == 14
    assert checkpoint_terminal_sampling(path) == saved
    continued = vector(checkpoint_terminal_sampling(path))
    try:
        resumed = cls.load(path, env=continued, device='cpu')
        callback = RolloutMotionCurriculum(output_dir=tmp_path/'continued')
        resumed.learn(total_timesteps=8, reset_num_timesteps=False, callback=callback)
        assert resumed.num_timesteps == 1_500_020 and resumed._n_updates == 3
        assert resumed.rollout_gate_state['terminal_sampling'] == saved
        assert continued.get_attr('first_reset_weights') == [saved['weights']]*2
        assert all(torch.isfinite(p).all() for p in resumed.policy.parameters())
    finally:
        continued.close()
