"""Completion order cannot change worker quotas, trajectories or action RNG."""
from dataclasses import dataclass
from collections import deque
import importlib.util
from io import StringIO
import multiprocessing as mp
from pathlib import Path
import sys
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest
import torch


@dataclass
class Transition:
    obs: object
    action: object
    value: float
    logp: float
    reward: float
    done: bool
    mask: object = None
    duration: float = 1.


@pytest.fixture
def runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, 'joint_selector_env', SimpleNamespace(
        LOW_GAMMA=.995, MACRO=25, SCENES=(), recording=SimpleNamespace(save=lambda *args: None)))
    monkeypatch.setitem(sys.modules, 'joint_node_timing_env', SimpleNamespace(
        CAPTURE_STEPS=100, HIGH_GAMMA=.995, worker=None))

    def receive(pipe):
        status, result = pipe.recv()
        assert status == 'ok'
        return result

    monkeypatch.setitem(sys.modules, 'train_joint_selector', SimpleNamespace(
        Learner=None, Transition=Transition, WEIGHT_INTERVAL=100_000, receive=receive, stamp=lambda: 'test'))
    path = Path(__file__).resolve().parents[2] / 'tools/rl/joint_node_timing_trainer.py'
    spec = importlib.util.spec_from_file_location('_timing_async_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize('train_lower', (True, False))
@pytest.mark.parametrize('quota', (100, 125))
def test_fast_worker_advances_without_replacing_slow_worker_quota(runtime, train_lower, quota):
    trainer = runtime.Trainer.__new__(runtime.Trainer)
    trainer.args = SimpleNamespace(rollout_steps=quota, steps=3000, freeze=500)
    trainer.output = Path('.')
    trainer.completed_updates = trainer.steps = trainer.episodes = 0
    trainer.committed_steps = trainer.upper_steps = trainer.frozen_control_steps = 0
    trainer.recent = {'test': deque(maxlen=100)}
    trainer.weights = np.ones(1)
    trainer.high_action = lambda index: (0, 0., 0.)
    value_policy = SimpleNamespace(predict_values=lambda obs: obs[:, :1])
    trainer.upper = trainer.lower = SimpleNamespace(policy=value_policy)
    trainer.states = [((np.zeros(1, dtype=np.float32), np.ones(1, dtype=bool)),
                       np.zeros(1, dtype=np.float32)) for _ in range(2)]
    trainer.pipes, trainer.processes = [], []
    fast_advanced = Event()
    threads = []
    errors = []

    def simulate(pipe, index):
        count = 0
        try:
            while True:
                request = pipe.recv()
                if request is None:
                    break
                if index == 1 and count == 0:
                    assert fast_advanced.wait(5), 'Fast worker was blocked by a per-decision barrier'
                count += 1
                if index == 0 and count == 3:
                    fast_advanced.set()
                used = 25 if index == 0 else 100
                done = count % 3 == 0
                transition = Transition(np.array([count-1]), 0, 0., 0., 0., done, duration=used)
                metrics = dict(scene='test', success=False, pure_lift_success=True) if done else None
                result = used, 0., done, metrics, [transition] if train_lower else []
                obs = np.array([count], dtype=np.float32)
                pipe.send(('ok', (result, (obs, np.ones(1, dtype=bool)), obs)))
        except BaseException as error:
            errors.append(error)
        finally:
            pipe.close()

    for index in range(2):
        parent, child = mp.Pipe()
        thread = Thread(target=simulate, args=(child, index), daemon=True)
        thread.start()
        trainer.pipes.append(parent)
        trainer.processes.append(SimpleNamespace(is_alive=thread.is_alive))
        threads.append(thread)
    try:
        upper, upper_last, lower, lower_last = trainer.collect_async(train_lower, StringIO(), 2 * quota)
        counts = [(quota + 24) // 25, (quota + 99) // 100]
        physical_steps = [25 * counts[0], 100 * counts[1]]
        assert trainer.last_collection['worker_decisions'] == counts
        assert trainer.last_collection['quota_unit'] == 'control_steps'
        assert trainer.last_collection['worker_quotas'] == [quota, quota]
        assert trainer.last_collection['worker_control_steps'] == physical_steps
        assert trainer.last_collection['worker_overshoot_steps'] == [value - quota for value in physical_steps]
        assert trainer.last_collection['maximum_worker_lead_steps'] >= 50
        assert trainer.steps == sum(physical_steps) and trainer.episodes == sum(n // 3 for n in counts)
        assert list(trainer.recent['test']) == [True] * trainer.episodes
        assert [step.obs[0] for step in upper[0]] == list(range(counts[0]))
        assert [step.obs[0] for step in upper[1]] == list(range(counts[1]))
        assert [step.duration for step in upper[0]] == [1.] * counts[0]
        assert [step.duration for step in upper[1]] == [4.] * counts[1]
        assert [len(sequence) for sequence in lower] == (counts if train_lower else [0, 0])
        np.testing.assert_array_equal(upper_last, counts)
        np.testing.assert_array_equal(lower_last, counts)
        assert 0 <= trainer.last_collection['tail_wait_worker_time_fraction'] <= 1
        assert not errors
    finally:
        fast_advanced.set()
        for pipe in trainer.pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError):
                pass
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()
        for pipe in trainer.pipes:
            pipe.close()


def test_action_rng_is_independent_of_arrival_order_and_resumes(runtime):
    def make_trainer():
        trainer = runtime.Trainer.__new__(runtime.Trainer)
        trainer.states = [((np.zeros(1, dtype=np.float32), np.ones(7, dtype=bool)), None)] * 2
        trainer.action_rng = [torch.Generator().manual_seed(seed).get_state() for seed in (71, 83)]

        def policy(obs, action_masks):
            return torch.multinomial(torch.ones(7), 1), torch.zeros(1), torch.zeros(1)

        trainer.upper = SimpleNamespace(policy=policy)
        return trainer

    before = torch.get_rng_state().clone()
    first, second = make_trainer(), make_trainer()
    expected = [[first.high_action(worker)[0] for _ in range(8)] for worker in range(2)]
    actual = [[], []]
    for worker in [1, 0] * 8:
        actual[worker].append(second.high_action(worker)[0])
    assert actual == expected and torch.equal(before, torch.get_rng_state())
    restored = make_trainer()
    restored.action_rng = [state.clone() for state in second.action_rng]
    for worker in (0, 1, 1, 0):
        assert restored.high_action(worker) == second.high_action(worker)


def test_scene_sampling_inherits_success_ema_and_waits_for_complete_windows(runtime, monkeypatch, tmp_path):
    scenes = tuple(f'scene_{i}' for i in range(7))
    monkeypatch.setattr(runtime, 'SCENES', scenes)
    trainer = runtime.Trainer.__new__(runtime.Trainer)
    trainer.output = tmp_path
    trainer.weights = np.full(7, 1 / 7)
    trainer.rates = dict.fromkeys(scenes, .8)
    trainer.recent = {name: deque([True] * 100, maxlen=100) for name in scenes}
    difficult = scenes[-1]
    trainer.recent[difficult] = deque([False] * 99, maxlen=100)
    trainer.steps, trainer.upper_steps, trainer.next_mix = 2_500_000, 99_999, 100_000
    trainer.update_weights()
    trainer.upper_steps += 1
    trainer.update_weights()
    assert not (tmp_path / 'sampling_updates.jsonl').exists()
    trainer.recent[difficult].append(False)
    trainer.update_weights()
    assert trainer.next_mix == 200_000 and trainer.rates[difficult] == pytest.approx(.6)
    assert trainer.weights[-1] == pytest.approx(1 / 7 + .03)
    assert sum(trainer.weights) == pytest.approx(1.)


def test_shared_models_preserve_lower_optimizer_and_export_full_ppo(runtime, tmp_path):
    from copy import deepcopy
    import gymnasium as gym
    from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
    from stable_baselines3 import PPO

    class TestEnv(gym.Env):
        observation_space = gym.spaces.Box(-10., 10., shape=(109,), dtype=np.float32)
        action_space = gym.spaces.Box(-1., 1., shape=(5,), dtype=np.float32)

    original = PPO('MlpPolicy', TestEnv(), n_steps=4, batch_size=4,
                   learning_rate=1e-5, policy_kwargs=dict(net_arch=dict(pi=[8], vf=[8])),
                   device='cpu')
    loss = sum(parameter.square().sum() for parameter in original.policy.parameters())
    loss.backward()
    original.policy.optimizer.step()
    saved = dict(policy=deepcopy(original.policy.state_dict()),
                 optimizer=deepcopy(original.policy.optimizer.state_dict()),
                 lr=1e-5, kl_streak=1, updates=290)
    original.save(tmp_path / 'original.zip')
    model, adapted = runtime.initialize_lower(tmp_path / 'original.zip', saved)
    model.policy.optimizer.load_state_dict(adapted['optimizer'])
    assert adapted['lr'] == 1e-5 and adapted['updates'] == 290
    for name, parameter in model.policy.state_dict().items():
        old = saved['policy'][name]
        if parameter.shape != old.shape:
            assert parameter.shape == (old.shape[0], 110)
            assert torch.equal(parameter[:, :109], old)
            assert torch.count_nonzero(parameter[:, 109]) == 0
        else:
            assert torch.equal(parameter, old)
    for identifier, fields in saved['optimizer']['state'].items():
        for name, value in fields.items():
            new = adapted['optimizer']['state'][identifier][name]
            if value.shape == new.shape:
                assert torch.equal(value, new)
            else:
                assert torch.equal(value, new[:, :109])
                assert torch.count_nonzero(new[:, 109]) == 0

    reference = MaskableActorCriticPolicy(
        gym.spaces.Box(-10., 10., shape=(660,), dtype=np.float32),
        gym.spaces.Discrete(41), lambda _: 1e-4, net_arch=dict(pi=[8], vf=[8]))
    reference.save(tmp_path / 'reference.pt')
    upper = runtime.initialize_upper(tmp_path / 'reference.pt')
    assert upper.observation_space.shape == (110,) and upper.action_space.n == 82
    with torch.no_grad():
        probability = upper.get_distribution(torch.zeros((1, 110))).distribution.probs
        assert probability[0, 41:].sum().item() == pytest.approx(.25)

    trainer = runtime.Trainer.__new__(runtime.Trainer)
    trainer.output = tmp_path
    trainer.upper = SimpleNamespace(policy=upper)
    trainer.lower = SimpleNamespace(policy=model.policy, lr=adapted['lr'])
    trainer.lower_model = model
    trainer.steps, trainer.frozen_control_steps = 1200, 400
    trainer.initial_lower_timesteps = 10000
    trainer.status = lambda status: {}
    trainer.export()
    restored = PPO.load(tmp_path / 'lower_policy.zip', device='cpu')
    assert restored.observation_space.shape == (110,) and restored.num_timesteps == 10800
    assert restored.joint_node_timing['modes'] == ['prepare', 'execute']
    observation = np.zeros(110, dtype=np.float32)
    np.testing.assert_array_equal(model.predict(observation, deterministic=True)[0],
                                  restored.predict(observation, deterministic=True)[0])
    # A joint update must also accept the padded Adam tensors.
    model.policy.optimizer.zero_grad()
    model.policy(torch.zeros((2, 110)))[1].sum().backward()
    model.policy.optimizer.step()
