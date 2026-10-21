"""Production reward paths with controlled grasp and break-event inputs."""
import numpy as np
import pytest

from panda_cable_grasp.env.environment import GraspState
from panda_cable_grasp.rl.environment import RLConfig, make_rl_env


@pytest.fixture
def release_sequence(monkeypatch):
    env = make_rl_env(robot='nero', action_mode='task_space_vertical_down',
                     scenario_names=['id_static'], rl_config=RLConfig())
    try:
        env.reset(seed=81)
        base = env.base_env
        top = env.data.geom_xpos[base.table_geom_id, 2] + env.model.geom_size[base.table_geom_id, 2]
        monkeypatch.setattr(env, '_current_lift_reward_holding',
                            lambda status: status['pinch_confirmed'] and base.grasp_state is not None)
        status = env._empty_grasp_status()

        def reward(height, fraction, held):
            env.data.xpos[base.cable_ids, 2] = top + height
            status.update(pinch_confirmed=held, raw_bilateral_contact=held,
                          secured_grasp=held, grasp_lift_delta=max(0., height-.02),
                          grasp_body_height_above_table=height)
            return env._reward(np.zeros(5), False, {'lifted_fraction': fraction}, status)[1]

        reward(.02, 0., False)

        def hold():
            base.grasp_state = GraspState(base.cable_ids[20], 0., True, 0., 0.)
            base.last_grasp_break = None
            env._secured_session_active = True
            return reward(.12, .30, True)

        def release(cause, token=1.):
            base.grasp_state = None
            base.last_grasp_break = dict(time=token, reason='physical_grasp_geometry_lost',
                                        causal_class=cause)
            return reward(.02, 0., False)

        yield env, hold, release
    finally:
        env.close()


@pytest.mark.parametrize('cause,expected_open', [('physical_slip', 0.),
                                               ('open_during_contact_loss', 0.),
                                               ('active_open', -8.)])
def test_default_release_penalties_keep_refunds_and_diagnostics(release_sequence, cause, expected_open):
    env, hold, release = release_sequence
    paid = hold()
    lost = release(cause)
    assert lost['reward_physical_slip'] == 0.
    assert lost['reward_active_open_after_secured'] == expected_open
    assert lost['reward_lift_progress'] == pytest.approx(-paid['reward_lift_progress'])
    assert lost['reward_cable_lift_progress'] == pytest.approx(-paid['reward_cable_lift_progress'])
    assert env._current_grasp_loss_causal_class == cause
    assert not env._contact_loss_penalty_applied
    counts = (env._physical_slip_after_secured_count,
              env._open_during_contact_loss_count, env._active_open_after_secured_count)
    assert sum(counts) == 1
    duplicate = release(cause)
    assert duplicate['reward_physical_slip'] == duplicate['reward_active_open_after_secured'] == 0.
    assert counts == (env._physical_slip_after_secured_count,
                      env._open_during_contact_loss_count, env._active_open_after_secured_count)


def test_passive_release_does_not_waive_later_active_open_penalty(release_sequence):
    env, hold, release = release_sequence
    hold()
    assert release('physical_slip')['reward_physical_slip'] == 0.
    hold()
    assert release('active_open', 2.)['reward_active_open_after_secured'] == -8.
    hold()
    assert release('active_open', 3.)['reward_active_open_after_secured'] == 0.
    assert env._physical_slip_after_secured_count == 1
    assert env._active_open_after_secured_count == 2


def test_saved_explicit_penalty_and_other_profiles_are_preserved():
    assert RLConfig().reward_slip == 0.
    assert RLConfig(ordinary_reward_profile='session_height_v1', reward_slip=-3.).reward_slip == -3.
    for profile in ['legacy', 'physical_progress_v1', 'physical_progress_v2']:
        assert RLConfig(ordinary_reward_profile=profile).reward_slip == -3.
    assert RLConfig(target_node_task=True).reward_slip == -3.
