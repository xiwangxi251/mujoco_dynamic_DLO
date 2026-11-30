"""Every segment of a resized cable keeps the same table contact law."""

import mujoco
import numpy as np
import pytest

from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig


@pytest.mark.parametrize('scale,count', [(0.55, 22), (1.0, 40), (1.50, 60)])
def test_compiled_table_friction_for_every_segment(scale, count):
    env = CableGraspEnv(EnvConfig(robot='nero', cable_length_scale=scale))
    try:
        model = env.model
        table = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, 'table')
        expected = np.array([.12, .12, .003, .0001, .0001])
        segment_lengths = []
        for i in range(count):
            cable = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'cableG{i}')
            assert cable >= 0
            segment_lengths.append(2 * model.geom_size[cable, 1])
            matches = [j for j in range(model.npair)
                       if {int(model.pair_geom1[j]), int(model.pair_geom2[j])} == {table, cable}]
            assert len(matches) == 1
            np.testing.assert_array_equal(model.pair_friction[matches[0]], expected)
        assert sum(segment_lengths) == pytest.approx(.8 * scale)
        # Composite geometry generation rounds intermediate vertices to float32.
        np.testing.assert_allclose(segment_lengths, .8 * scale / count, atol=2e-7)
        assert mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f'cableG{count}') == -1
    finally:
        env.close()
