"""Shared observations, timed upper decisions and contact-independent recovery."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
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
    policy_active: bool = True


@pytest.fixture
def runtime(monkeypatch):
    folder = Path(__file__).resolve().parents[2] / 'tools/rl'
    monkeypatch.setitem(sys.modules, 'joint_selector_env', SimpleNamespace(
        Episode=object, LOW_GAMMA=.995, MACRO=25, SWITCH_COST=.003))
    monkeypatch.setitem(sys.modules, 'train_joint_selector', SimpleNamespace(Transition=Transition))
    spec = importlib.util.spec_from_file_location('_timing_test_runtime', folder / 'joint_node_timing_env.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def episode(runtime, capture_at=None, lose_at=None, success_at=None):
    state = runtime.TimingEpisode.__new__(runtime.TimingEpisode)
    state.steps = state.choices = state.switches = 0
    state.low_return = state.upper_return = state.prepare_phi = 0.
    state.attempts = []
    state.active_attempt = None
    state.lifted = False
    state.phase = 'prepare'
    state.n = 2
    state.obs = np.arange(109, dtype=np.float32) / 109.
    state.height_band = (.1, .2)
    state.scene, state.seed = 'test', 1
    state.max_height_reference_violation = state.max_height_actual_violation = 0.
    held = False
    state.env = SimpleNamespace(data=SimpleNamespace(time=0.),
        set_preparation_height_band=lambda band: None)
    state.env.goal = SimpleNamespace(index=1, material_holding=lambda: held,
        matches=lambda: held, inside_xy=lambda: np.ones(2, dtype=bool))
    state.observe_lift = lambda qualification: qualification
    state.change_target = lambda node: setattr(state.env.goal, 'index', node)

    def step(collect_low, deterministic):
        nonlocal held
        observation = state.low_observation()
        tick = state.steps + 1
        state.env.data.time = tick * .02
        if capture_at is not None and tick == capture_at:
            held = True
        if lose_at is not None and tick == lose_at:
            held = False
            state.qualify_attempt(False)
            held = True
        strict = state.qualify_attempt(success_at is not None and tick == success_at)
        state.steps += 1
        transition = Transition(observation, np.zeros(5), 0., 0., 0., strict)
        return transition if collect_low else None, strict, strict, {'termination_reason': None}

    def recover(transitions, collect_low):
        state.phase = 'prepare'
        state.steps += 1
        state.env.data.time = state.steps * .02
        if collect_low:
            transitions.append(Transition(state.low_observation(), np.zeros(5), 0., 0.,
                                          0., False, policy_active=False))
        return False, {}

    state.step_policy = step
    state.recover = recover
    return state


def test_both_observations_are_original_state_and_one_binary_mode(runtime):
    state = episode(runtime)
    def forbidden():
        raise AssertionError('Contact labels must not enter observation or action masks')
    state.env.goal.material_holding = forbidden
    for phase, expected in (('prepare', 0.), ('execute', 1.)):
        state.phase = phase
        high, mask = state.decision_state()
        low = state.low_observation()
        assert high.shape == low.shape == (110,)
        np.testing.assert_array_equal(high[:109], state.obs)
        np.testing.assert_array_equal(high, low)
        assert high[-1] == expected
        if phase == 'execute':
            np.testing.assert_array_equal(np.flatnonzero(mask), [0, 3])


@pytest.mark.parametrize('capture_at,lose_at', [(None, None), (20, None), (20, 21)])
def test_initial_execution_always_returns_upper_after_one_hundred_controls(runtime, capture_at, lose_at):
    state = episode(runtime, capture_at=capture_at, lose_at=lose_at)
    used, reward, done, _, transitions = state.advance_decision(3, True)
    assert used == len(transitions) == 100
    assert reward == 0. and not done
    assert state.phase == 'execute' and state.active_attempt is state.attempts[0]
    assert 'outcome' not in state.active_attempt
    assert all(transition.obs[-1] == 1. for transition in transitions)
    assert state.active_attempt['target_lost'] == (lose_at is not None)


def test_continuation_is_twenty_five_controls_and_keeps_target_and_timer(runtime):
    state = episode(runtime)
    state.advance_decision(3, True)
    attempt = state.active_attempt
    for expected in (1, 2):
        result = state.advance_decision(3, True)
        assert result[0] == 25 and state.active_attempt is attempt
        assert state.active_attempt['start_step'] == 0
        assert state.active_attempt['continuation_decisions'] == expected
    with pytest.raises(ValueError):
        state.advance_decision(4, True)


def test_timely_capture_can_succeed_in_a_later_continuation(runtime):
    state = episode(runtime, capture_at=100, success_at=126)
    assert state.advance_decision(3, True)[0] == 100
    assert state.advance_decision(3, True)[0] == 25
    used, reward, done, metrics, transitions = state.advance_decision(3, True)
    assert used == len(transitions) == 1 and done and reward > 0.
    assert metrics['success'] and state.active_attempt is None
    assert state.attempts[0]['capture_time'] == pytest.approx(2.)


def test_late_capture_and_slip_affect_reward_without_aborting_execution(runtime):
    for capture_at, lose_at in ((101, None), (20, 21)):
        state = episode(runtime, capture_at=capture_at, lose_at=lose_at, success_at=126)
        state.advance_decision(3, True)
        state.advance_decision(3, True)
        result = state.advance_decision(3, True)
        assert result[0] == 25 and not result[2] and result[1] == 0.
        assert state.phase == 'execute' and state.active_attempt is not None


def test_upper_returns_to_preparation_then_can_select_another_target(runtime):
    state = episode(runtime)
    state.advance_decision(3, True)
    used, _, done, _, transitions = state.advance_decision(0, True)
    assert used == 1 and not done and not transitions[0].policy_active
    assert state.phase == 'prepare' and state.active_attempt is None
    assert state.attempts[0]['outcome'] == 'upper_return_to_prepare'
    assert state.attempts[0]['recovery_end_step'] == 101
    state.advance_decision(4, True)  # Execute with node zero.
    assert len(state.attempts) == 2
    assert state.attempts[1]['target'] == 0 and state.attempts[1]['start_step'] == 101


@pytest.mark.parametrize('initial_height', (.04, .15), ids=('below_band', 'inside_band'))
@pytest.mark.parametrize('collect_low', (False, True))
def test_recovery_uses_aperture_and_height_without_contact_labels(runtime, initial_height, collect_low):
    state = episode(runtime)
    del state.recover
    state.phase = 'execute'
    height = initial_height
    commands, bands, transitions = [], [], []
    state.env.base_env = SimpleNamespace(finger_aperture=.01)
    state.env.rl_config = SimpleNamespace(translation_delta_scale=.018)
    state.env._grasp_center_position = lambda: np.array([0., 0., height])
    state.env.set_preparation_height_band = bands.append
    state.open_aperture = .09
    state.potential = lambda: .2
    state.low = SimpleNamespace(predict_values=lambda obs: torch.zeros(1))

    def forbidden():
        raise AssertionError('Recovery must not request material holding')
    state.env.goal.material_holding = forbidden

    def step(action):
        nonlocal height
        commands.append(action.copy())
        state.env.base_env.finger_aperture = .1
        height += action[2] * .018
        state.env.data.time += .02
        return np.zeros(109), 0., False, False, dict.fromkeys(runtime.PREPARATION_COSTS, 0.)

    state.env.step = step
    done, _ = state.recover(transitions, collect_low)
    assert not done and state.phase == 'prepare'
    assert commands[0][2] == 0. and all(action[4] == 1. for action in commands)
    assert bands[0] is None and bands[-1] == state.height_band
    assert len(transitions) == (len(commands) if collect_low else 0)
    assert all(not transition.policy_active for transition in transitions)


@pytest.fixture
def learner_runtime(monkeypatch, tmp_path):
    folder = Path(__file__).resolve().parents[2] / 'tools/rl'
    monkeypatch.setitem(sys.modules, 'joint_selector_env', SimpleNamespace(
        MACRO=25, SCENES=(), LOW_GAMMA=.995, available_seeds=None,
        recording=SimpleNamespace(OUT=tmp_path), worker=None))
    spec = importlib.util.spec_from_file_location('_timing_test_learner', folder / 'train_joint_selector.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_gae_preserves_rule_step_rewards_and_elapsed_time(learner_runtime):
    module = learner_runtime
    first = module.Transition(np.zeros(1), 0, 0., 0., 0., False, duration=4.)
    recovery = module.Transition(np.zeros(1), 0, 0., 0., 1., True, policy_active=False)
    batch = module.make_batch([[first, recovery]], [0.], .9)
    assert batch['returns'][0].item() == pytest.approx((.9 * module.GAE) ** 4)
    assert batch['policy_active'].tolist() == [True, False]
    first.duration = 1.
    assert module.make_batch([[first, recovery]], [0.], .9)['returns'][0].item() == pytest.approx(.9 * module.GAE)


def test_rule_only_batch_updates_critic_without_updating_actor(learner_runtime):
    import gymnasium as gym
    from stable_baselines3.common.policies import ActorCriticPolicy
    module = learner_runtime
    policy = ActorCriticPolicy(gym.spaces.Box(-10., 10., shape=(2,), dtype=np.float32),
        gym.spaces.Box(-1., 1., shape=(1,), dtype=np.float32), lambda _: 1e-4,
        net_arch=dict(pi=[8], vf=[8]))
    learner = module.Learner(policy, 1e-4, 4, .01)
    before = {name: value.clone() for name, value in policy.state_dict().items()}
    rows = [module.Transition(np.ones(2, dtype=np.float32), np.zeros(1, dtype=np.float32),
                              0., -999., 1., True, policy_active=False) for _ in range(4)]
    learner.update([rows], [0.], .995)
    after = policy.state_dict()
    for name in before:
        if 'policy_net' in name or 'action_net' in name or name == 'log_std':
            assert torch.equal(before[name], after[name]), name
    assert any(not torch.equal(before[name], after[name]) for name in before if 'value' in name)
