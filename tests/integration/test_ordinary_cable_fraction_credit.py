"""Exercise fraction accounting through the production reward function."""
import numpy as np
import pytest

from panda_cable_grasp.env.environment import GraspState
from panda_cable_grasp.rl.environment import RLConfig, make_rl_env


@pytest.fixture(params=['session_height_v1'])
def reward_step(request):
    env = make_rl_env(robot='nero', action_mode='task_space_vertical_down',
                      scenario_names=['cable_static_v1'],
                      rl_config=RLConfig(ordinary_reward_profile=request.param))
    try:
        _, info = env.reset(seed=81)
        assert env._cable_lift_credit_previous == 0.
        assert info['cable_lift_reward_version'] == 'held_intervals_release_debits_v1'
        env._current_lift_reward_holding = lambda status: status['pinch_confirmed']

        def step(fraction, holding):
            env.base_env.grasp_state = (GraspState(
                env.base_env.cable_ids[20], 0., True, 0., 0.) if holding else None)
            status = env._empty_grasp_status()
            status.update(pinch_confirmed=holding, raw_bilateral_contact=holding,
                          secured_grasp=False, grasp_lift_delta=.02,
                          grasp_body_height_above_table=.02,
                          strict_success_hold=0., height_band_hold=0.)
            _, parts = env._reward(np.zeros(5), False,
                                   {'lifted_fraction': fraction}, status)
            return parts['reward_cable_lift_progress']

        yield env, step
    finally:
        env.close()


@pytest.mark.parametrize('holding_during_fall', [False, True])
def test_drop_regrasp_cycles_have_zero_net_credit(reward_step, holding_during_fall):
    _, step = reward_step
    for _ in range(3):
        assert step(.30, True) == pytest.approx(.90)
        assert step(.30, False) == 0.
        assert step(0., holding_during_fall) == pytest.approx(-.90)
        assert step(0., False) == 0.


def test_only_paid_intervals_are_debited_after_external_motion(reward_step):
    _, step = reward_step
    assert step(.10, True) == pytest.approx(.30)
    assert step(.30, False) == 0.  # External rise earns nothing.
    assert step(.20, False) == 0.  # Its fall must not debit the lower paid interval.
    assert step(.05, False) == pytest.approx(-.15)
    assert step(.20, False) == 0.
    assert step(.05, False) == 0.  # A rebound cannot debit the same credit twice.
    assert step(0., False) == pytest.approx(-.15)
    assert step(0., False) == 0.


def test_fraction_cap_and_reset_clear_credit(reward_step):
    env, step = reward_step
    assert step(.60, True) == pytest.approx(.90)
    assert step(.40, False) == 0.
    assert step(.20, False) == pytest.approx(-.30)
    env.reset(seed=81)
    assert step(0., False) == 0.  # No debit from the preceding episode.
    assert step(.30, True) == pytest.approx(.90)


def test_opt_in_lift_only_reward_credits_target_geometry_without_grasp():
    env = make_rl_env(
        robot='nero', action_mode='task_space_vertical_down',
        scenario_names=['cable_static_v1'],
        rl_config=RLConfig(lift_only_mode_enabled=True),
    )
    try:
        env.reset(seed=81)
        status = env._empty_grasp_status()
        _, parts = env._reward(
            np.zeros(5), False,
            {
                'lifted_fraction': 0.0,
                'success_lifted_fraction': 0.30,
                'success_highest_node_z': 0.25,
                'success_hold': 0.0,
            },
            status,
        )
        assert parts['reward_cable_lift_progress'] == pytest.approx(.90)
        assert env._last_lift_reward_grasp_gate_bypassed
    finally:
        env.close()
