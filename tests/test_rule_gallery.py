import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools' / 'analysis'))
import build_rule_v2_gallery as gallery


def test_pick_four_even_when_all_results_identical():
    rows = {arm: {seed: {'task_success': 'True'} for seed in range(10)}
            for arm in ('left', 'right')}
    assert len(gallery.pick_seeds(rows)) == 4
    with pytest.raises(ValueError, match='fewer than four'):
        gallery.pick_seeds({arm: dict(list(values.items())[:3]) for arm, values in rows.items()})


def test_cross_robot_pair_checks_material_state_not_body_hash(monkeypatch):
    fields = ('actual_episode_seed', 'scenario_name', 'initial_cable_dx', 'initial_cable_dy',
              'disturbance_phase', 'disturbance_spatial_phase', 'cable_length_scale',
              'cable_stiffness_scale', 'cable_damping_scale', 'cable_density_scale',
              'cable_friction_scale', 'rigid_motion_nominal_speed')
    left = {key: 'same' for key in fields}
    right = dict(left)
    left['base_scene_fingerprint'], right['base_scene_fingerprint'] = 'different', 'robot'
    state = (np.zeros(3), np.zeros(2), np.zeros((2, 3)), 1)
    monkeypatch.setattr(gallery, 'cable_initial_state', lambda row: state)
    gallery.verify_cross_robot_pair(left, right)
    right['initial_cable_dx'] = 'different'
    with pytest.raises(ValueError, match='initial_cable_dx'):
        gallery.verify_cross_robot_pair(left, right)
    right['initial_cable_dx'] = 'same'
    monkeypatch.setattr(gallery, 'cable_initial_state',
                        lambda row: state if row is left else (np.ones(3), *state[1:]))
    with pytest.raises(ValueError, match='initial cable state'):
        gallery.verify_cross_robot_pair(left, right)
