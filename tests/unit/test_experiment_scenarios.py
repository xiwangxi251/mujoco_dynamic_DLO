import math
import unittest

import numpy as np

from panda_cable_grasp.evaluation.motion_diagnostics import MotionTracker
from panda_cable_grasp.scenarios.registry import (
    CABLE_MOTION_SCENES, ScenarioConfig, get_scenario, list_scenario_names,
)


def test_core_registry_round_trip():
    names = tuple(name for name, _, _ in CABLE_MOTION_SCENES)
    assert list_scenario_names("id") == names
    assert len(list_scenario_names()) == 12
    for name in names:
        scenario = get_scenario(name)
        assert ScenarioConfig.from_dict(scenario.asdict()) == scenario


class MotionMetricTests(unittest.TestCase):
    def test_tracker_removes_synthetic_rigid_motion(self) -> None:
        x = np.linspace(-0.4, 0.4, 40)
        reference = np.column_stack((x, 0.03 * np.sin(5.0 * x), np.zeros_like(x)))
        angle = 0.73
        rotation = np.array([
            [math.cos(angle), math.sin(angle)],
            [-math.sin(angle), math.cos(angle)],
        ])
        current = reference.copy()
        current[:, :2] = reference[:, :2] @ rotation + np.array([0.2, -0.1])
        tracker = MotionTracker(reference, np.ones(40))
        info = {
            "shape_acceleration_rms": 0.0,
            "rigid_translation_acceleration_rms": 1.0,
            "rigid_rotation_acceleration_rms": 1.0,
        }
        tracker.record(0.1, current, info)
        summary = tracker.summary()
        self.assertLess(float(summary["shape_change_rms_m"]), 1e-12)
        self.assertAlmostEqual(
            float(summary["rigid_rotation_max_rad"]), angle, delta=1e-12
        )


if __name__ == "__main__":
    unittest.main()
