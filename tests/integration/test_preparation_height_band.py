"""A sustained downward policy request must brake before leaving the height band."""
import numpy as np

from panda_cable_grasp.rl.environment import RLConfig, VerticalDownRLCableGraspEnv


def test_downward_commands_preserve_reference_and_actual_preparation_height():
    env = VerticalDownRLCableGraspEnv(robot='nero', scenario_names=('dev_static_x075_v1',),
        controller_profile='enhanced7_continuous_v1', dynamicvla_cameras_enabled=False,
        rl_config=RLConfig())
    try:
        env.reset(seed=20260804)
        while env._ready_action_wait():
            env.step(np.zeros(5))
        base = env.base_env
        table = base.table_geom_id
        table_top = env.data.geom_xpos[table, 2] + env.model.geom_size[table, 2]
        initial = env._grasp_center_position()[2]
        band = ((initial + table_top) / 2, initial)
        env.set_preparation_height_band(band)
        actual_heights = []
        for _ in range(100):
            _, reward, done, truncated, _ = env.step(np.array([0., 0., -1., 0., 1.]))
            reference = env._last_ik_target_position[2]
            actual = env._grasp_center_position()[2]
            actual_heights.append(actual)
            assert band[0] - 1e-8 <= reference <= band[1] + 1e-8
            assert band[0] - .003 <= actual <= band[1] + .003
            assert np.isfinite(reward) and not (done or truncated)
        assert min(actual_heights) < initial - .03
        env.reset(seed=20260804)
        assert env._preparation_height_band is None
    finally:
        env.close()
