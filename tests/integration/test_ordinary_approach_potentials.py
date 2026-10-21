"""Controlled geometry inputs exercise the production reward accounting."""
import numpy as np
import pytest

from panda_cable_grasp.rl.environment import RLConfig, make_rl_env


@pytest.fixture
def sequence(monkeypatch, request):
    profile = getattr(request, 'param', 'session_height_v1')
    env = make_rl_env(robot='nero', action_mode='task_space_vertical_down',
                     scenario_names=['id_static'],
                     rl_config=RLConfig(ordinary_reward_profile=profile))
    state = dict(distance=.04, alignment=.2)
    monkeypatch.setattr(env, '_nearest_graspable_segment', lambda point:
        (np.zeros(3), state['distance'], np.array([1., 0., 0.]), 20, 0.))
    monkeypatch.setattr(env, '_alignment_terms', lambda distance, tangent:
        (state['alignment'], state['alignment']))
    # Isolate approach accounting from physical holding/height credit. These
    # are reward-path tests, not evidence of an executable policy trajectory.
    monkeypatch.setattr(env, '_current_lift_reward_holding', lambda status: False)
    try:
        env.reset(seed=81)

        def step(distance, alignment, held=False):
            state.update(distance=distance, alignment=alignment)
            status = env._empty_grasp_status()
            status.update(pinch_confirmed=held, raw_bilateral_contact=held,
                          grasp_lift_delta=0., grasp_body_height_above_table=.015)
            _, parts = env._reward(np.zeros(5), False,
                                   {'lifted_fraction': 0.}, status)
            return np.array([parts['reward_reach_progress'],
                             parts['reward_alignment_progress']])

        yield env, step, state
    finally:
        env.close()


def test_every_prefix_equals_current_minus_initial_potential(sequence):
    env, step, _ = sequence
    total = np.zeros(2)
    path = [(.12, .05, False), (.01, .8, False), (.01, .8, True),
            (.02, .4, True), (.02, .4, False), (.04, .2, False),
            (.01, .8, False)]
    for distance, alignment, held in path:
        total += step(distance, alignment, held)
        assert total == pytest.approx([6 * (.04-distance), 2 * (alignment-.2)])
    assert env._approach_progress_credit is None  # No high-water or balance cap.


@pytest.mark.parametrize('held_during_retreat', [False, True])
def test_repeated_grasp_release_cycles_close_without_leftover_reward(sequence, held_during_retreat):
    _, step, _ = sequence
    for _ in range(5):
        parts = [step(.01, .8), step(.01, .8, True),
                 step(.02, .4, held_during_retreat),
                 step(.02, .4), step(.04, .2)]
        assert np.sum(parts, axis=0) == pytest.approx([0., 0.])


def test_grasp_transitions_do_not_pay_or_refund_unchanged_geometry(sequence):
    _, step, _ = sequence
    assert step(.01, .8) == pytest.approx([.18, 1.2])
    assert step(.01, .8, True) == pytest.approx([0., 0.])
    assert step(.01, .8) == pytest.approx([0., 0.])
    assert step(.01, .8, True) == pytest.approx([0., 0.])


def test_reset_uses_new_initial_geometry_and_records_version(sequence):
    env, step, state = sequence
    step(.01, .8)
    state.update(distance=.09, alignment=.3)
    _, info = env.reset(seed=82)
    assert info['approach_progress_accounting_version'] == 'continuous_geometric_potential_v1'
    assert step(.09, .3, True) == pytest.approx([0., 0.])
    assert step(.08, .4, True) == pytest.approx([.06, .2])


@pytest.mark.parametrize('sequence', ['legacy', 'physical_progress_v1', 'physical_progress_v2'], indirect=True)
def test_other_ordinary_profiles_keep_pregrasp_only_shaping(sequence):
    _, step, _ = sequence
    assert step(.01, .8) == pytest.approx([.18, 1.2])
    assert step(.02, .4, True) == pytest.approx([0., 0.])
    assert step(.01, .8) == pytest.approx([.06, 0.])
