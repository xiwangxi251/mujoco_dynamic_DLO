"""Attempt boundaries and elapsed-time credit must survive retries and rollout cuts."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest


@dataclass
class Transition:
    obs: np.ndarray
    action: object
    value: float
    logp: float
    reward: float
    done: bool
    mask: object = None
    duration: float = 1.


@pytest.fixture
def runtime(monkeypatch):
    """Use controlled physics events without external checkpoints or replay banks."""
    folder = Path(__file__).resolve().parents[2] / 'tools/rl'
    selector = SimpleNamespace(Episode=object, LOW_GAMMA=.995, MACRO=25, SWITCH_COST=.003)
    monkeypatch.setitem(sys.modules, 'joint_selector_env', selector)
    monkeypatch.setitem(sys.modules, 'train_joint_selector', SimpleNamespace(Transition=Transition))
    spec = importlib.util.spec_from_file_location('_timing_test_runtime', folder / 'joint_node_timing_env.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def episode(runtime, capture_at=None, lose_at=None, success_at=None):
    instance = runtime.TimingEpisode.__new__(runtime.TimingEpisode)
    instance.steps = instance.choices = instance.switches = 0
    instance.low_return = instance.upper_return = 0.
    instance.prepare_phi = 0.
    instance.attempts = []
    instance.active_attempt = None
    instance.target_lost = False
    instance.lifted = False
    instance.phase = 'prepare'
    instance.n = 2
    instance.height_band = (.1, .2)
    instance.scene = 'test'
    instance.seed = 1
    instance.max_height_reference_violation = instance.max_height_actual_violation = 0.
    held = False
    env = SimpleNamespace(data=SimpleNamespace(time=0.),
        set_preparation_height_band=lambda band: None)
    env.goal = SimpleNamespace(index=1, material_holding=lambda: held, matches=lambda: held)
    instance.env = env
    instance.observe_lift = lambda qualification: qualification
    instance.decision_state = lambda: (np.zeros(1), np.ones(6, dtype=bool))
    instance.change_target = lambda node: setattr(env.goal, 'index', node)

    def step(phase, elapsed, collect_low, deterministic):
        nonlocal held
        tick = instance.steps + 1
        env.data.time = tick * .02
        if capture_at is not None and tick == capture_at:
            held = True
        if lose_at is not None and tick == lose_at:
            held = False
            instance.qualify_attempt(False)
            # A different physical substep can reacquire within the same tick.
            held = True
        qualification = success_at is not None and tick == success_at
        strict = instance.qualify_attempt(qualification)
        instance.steps += 1
        info = {'termination_reason': None}
        transition = Transition(np.zeros(1), np.zeros(5), 0., 0., 0., strict)
        return transition if collect_low else None, strict, strict, info

    instance.step_policy = step
    instance.recover = lambda transitions: (False, None)
    return instance


def test_capture_timeout_is_exactly_one_hundred_controls(runtime):
    state = episode(runtime, capture_at=101)
    used, reward, done, _, transitions = state.advance_decision(3, True)
    assert used == 100 and len(transitions) == 100
    assert reward == 0. and not done
    assert state.attempts[0]['outcome'] == 'capture_timeout'
    assert state.attempts[0]['capture_time'] is None


def test_capture_on_deadline_can_continue_lifting_past_two_seconds(runtime):
    state = episode(runtime, capture_at=100, success_at=151)
    used, reward, done, metrics, _ = state.advance_decision(3, True)
    assert used == 151 and done and reward > 0.
    assert state.attempts[0]['capture_time'] == pytest.approx(2.)
    assert metrics['success']


def test_slip_and_reacquire_in_same_control_tick_ends_attempt(runtime):
    state = episode(runtime, capture_at=20, lose_at=21, success_at=22)
    used, reward, done, _, _ = state.advance_decision(3, True)
    assert used == 21 and reward == 0. and not done
    assert state.attempts[0]['outcome'] == 'lost_target_grasp'


def test_retries_keep_reward_on_the_successful_start(runtime):
    state = episode(runtime)
    first = state.advance_decision(3, True)
    count = 0

    def successful_step(phase, elapsed, collect_low, deterministic):
        nonlocal count
        count += 1
        state.steps += 1
        state.env.data.time = state.steps * .02
        state.active_attempt['capture_step'] = state.steps
        state.active_attempt['capture_time'] = state.env.data.time
        return Transition(np.zeros(1), np.zeros(5), 0., 0., 0., True), True, True, {}

    state.step_policy = successful_step
    second = state.advance_decision(3, True)
    assert first[1] == 0. and second[1] > 0. and count == 1
    assert [row['outcome'] for row in state.attempts] == ['capture_timeout', 'success']
    assert state.attempts[1]['start_step'] == 100


@pytest.mark.parametrize('initial_height', (.04, .15), ids=('below_band', 'inside_band'))
def test_recovery_opens_before_raising_and_preserves_height_band(runtime, initial_height):
    state = episode(runtime)
    del state.recover
    state.phase = 'recover'
    state.low_return = 0.
    state.height_band = (.1, .2)
    height = initial_height
    commands = []
    bands = []
    state.env._gripper_closed = True
    state.env.goal.material_holding = lambda: False
    state.env.base_env = SimpleNamespace(finger_aperture=.01)
    state.open_aperture = .09
    state.env.rl_config = SimpleNamespace(translation_delta_scale=.018)
    state.env._grasp_center_position = lambda: np.array([0., 0., height])
    state.env.set_preparation_height_band = bands.append
    state.potential = lambda: .2

    def step(action):
        nonlocal height
        commands.append(action.copy())
        state.env._gripper_closed = False
        state.env.base_env.finger_aperture = .1
        height += action[2] * .018
        info = dict.fromkeys(runtime.PREPARATION_COSTS, 0.)
        return np.zeros(109), 0., False, False, info

    state.env.step = step
    transitions = [Transition(np.zeros(1), 0, 0., 0., 0., False)]
    assert state.recover(transitions) == (False, None)
    assert commands[0][2] == 0. and all(action[4] == 1. for action in commands)
    if initial_height < state.height_band[0]:
        assert commands[1][2] > 0.
    else:
        assert len(commands) == 1
    assert state.height_band == (.1, .2) and state.phase == 'prepare'
    assert bands[0] is None and bands[-1] == state.height_band
    assert transitions[-1].duration == 1 + len(commands)


def test_gae_discounts_elapsed_time_and_preserves_unit_duration_behavior(monkeypatch):
    folder = Path(__file__).resolve().parents[2] / 'tools/rl'
    monkeypatch.setitem(sys.modules, 'joint_selector_env', SimpleNamespace(
        MACRO=25, SCENES=(), LOW_GAMMA=.995, available_seeds=None,
        recording=SimpleNamespace(OUT=Path('.')), worker=None))
    spec = importlib.util.spec_from_file_location('_timing_test_learner', folder / 'train_joint_selector.py')
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    first = module.Transition(np.zeros(1), 0, 0., 0., 0., False, duration=4.)
    last = module.Transition(np.zeros(1), 0, 0., 0., 1., True)
    batch = module.make_batch([[first, last]], [0.], .9)
    assert batch['returns'][0].item() == pytest.approx((.9 * module.GAE) ** 4)
    first.duration = 1.
    batch = module.make_batch([[first, last]], [0.], .9)
    assert batch['returns'][0].item() == pytest.approx(.9 * module.GAE)
