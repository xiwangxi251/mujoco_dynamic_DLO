import numpy as np
import pytest

from panda_cable_grasp.dynamicvla.adapter import DynamicVLATaskSpaceAdapter
from panda_cable_grasp.env.environment import CableGraspEnv
from panda_cable_grasp.env.factory import build_env_config
from panda_cable_grasp.env.kinematics import rotation_to_quat
from panda_cable_grasp.evaluation.protocol import episode_outcome, warmup_transitions
from panda_cable_grasp.rl.environment import RLConfig
from panda_cable_grasp.scenarios import get_scenario


@pytest.mark.parametrize("robot", ("nero", "panda"))
def test_twenty_ready_steps_then_shared_pose_ik(robot):
    cfg = build_env_config(get_scenario("cable_combined_motion_v1"), robot=robot, seed=20260834)
    env = CableGraspEnv(cfg)
    try:
        adapter = DynamicVLATaskSpaceAdapter(env)
        ready_arm = env.data.qpos[env.arm_qpos_adr].copy()
        original_cable = env.data.xpos[env.cable_ids].copy()
        observation_times = []
        for action, (_, _, terminated, truncated, info) in warmup_transitions(
            env, lambda: observation_times.append(float(env.data.time)),
        ):
            np.testing.assert_array_equal(action, env.ready_ctrl)
            np.testing.assert_array_equal(env.data.qpos[env.arm_qpos_adr], ready_arm)
            assert not (terminated or truncated)
            assert not episode_outcome(info, terminated, truncated)["success"]
        assert env.data.time == pytest.approx(.80)
        np.testing.assert_allclose(observation_times, .04 * np.arange(20), atol=1e-12, rtol=0.)
        assert np.max(np.abs(env.data.xpos[env.cable_ids] - original_cable)) > .01
        assert cfg.episode_seconds == 6.3 and env.control_dt == .04
        assert env.model.opt.timestep == .002
        assert RLConfig().translation_delta_scale / env.control_dt == pytest.approx(.90)
        assert RLConfig().yaw_delta_scale / env.control_dt == pytest.approx(4.)
        quat = rotation_to_quat(env.data.xmat[env.hand_id])
        adapter.set_model_action(np.r_[env.hand_position + [-.025, .01, .01], quat, .2])
        action = adapter.action()
        command = adapter.ik_command
        assert command is not None and command.control_dt == .04
        env.step(action, ik_command=command)
        assert env._last_arm_command_execution_mode == "ik_checked"
        assert np.max(np.abs(env.data.qpos[env.arm_qpos_adr] - ready_arm)) > 1e-6
        assert env._table_execution_guard.steps == 20
        base = env.model.body(env.robot_spec.base_body_name).id
        geoms = env.model.geom_bodyid == base
        assert not (env.model.geom_contype[geoms].any() or env.model.geom_conaffinity[geoms].any())
        assert np.isfinite(env.data.qpos).all()
    finally:
        env.close()


def test_common_success_score_requires_consistent_environment_flags():
    success = {"ever_success": True, "termination_reason": "success"}
    assert episode_outcome(success, True, False)["base_success"]
    timeout = {"ever_success": False, "termination_reason": "episode_time_limit"}
    assert not episode_outcome(timeout, False, True)["base_success"]
    with pytest.raises(RuntimeError, match="Inconsistent"):
        episode_outcome(success, False, True)
