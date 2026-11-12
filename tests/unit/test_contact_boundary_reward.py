from types import SimpleNamespace

import numpy as np
import pytest

from panda_cable_grasp.rl.contact_boundary_reward import ContactBoundaryReward, signed_sector_distance


def collector(margins):
    reward = ContactBoundaryReward.__new__(ContactBoundaryReward)
    reward.base = SimpleNamespace(data=SimpleNamespace(time=0.),
                                  config=SimpleNamespace(scenario_name='shape'))
    reward.scenes = {'shape'}
    reward.coefficient = 20.
    reward.memory = .3
    values = iter(margins)
    reward.margin = lambda: next(values)
    reward.reset()
    return reward


def test_signed_distance_includes_inner_outer_and_side_boundaries():
    cell = [.28, .56, -30, 70, 0., .2]
    angle = np.deg2rad(20.)
    center = np.array([.35, 0.])
    for radius, expected in [(.42, .14), (.25, -.03), (.60, -.04)]:
        point = center + radius * np.array([np.cos(angle), np.sin(angle)])
        assert signed_sector_distance(point, center, cell) == pytest.approx(expected)


def test_contact_window_scores_interior_motion_and_expires_after_point_three_seconds():
    reward = collector([.10, .08, -.02, -.03, -.04])
    reward.base.data.time = 1.
    reward.contact = True
    assert reward.update()[0] == pytest.approx(-.4)
    reward.begin_step()
    reward.base.data.time = 1.3
    assert reward.update()[0] == pytest.approx(-2.)
    reward.base.data.time = 1.32
    assert reward.update()[0] == 0.
    reward.contact = True
    assert reward.update()[0] == pytest.approx(-.2)


def test_return_motion_credits_within_window_and_reset_clears_contact_history():
    reward = collector([.10, .08, .10, .05, .03])
    reward.contact = True
    assert reward.update()[0] == pytest.approx(-.4)
    reward.begin_step()
    reward.base.data.time = .1
    assert reward.update()[0] == pytest.approx(.4)
    reward.reset()
    reward.base.data.time = .12
    assert reward.update()[0] == 0.


def test_other_scenes_return_zero():
    reward = collector([.10])
    reward.base.config.scenario_name = 'combined'
    reward.reset()
    reward.contact = True
    assert reward.update()[0] == 0.
