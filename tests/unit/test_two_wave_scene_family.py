import importlib.util
from pathlib import Path

import numpy as np

from panda_cable_grasp.scenarios.registry import ACTIVE_SCENARIO_FAMILIES, SCENARIO_FAMILIES, get_scenario


def test_two_wave_family_replaces_the_two_motion_slots():
    old = SCENARIO_FAMILIES['cable_x075_fixed080_collision_v1']
    new = SCENARIO_FAMILIES['cable_x075_two_wave_period2_v1']
    replacements = {
        'dev_shape_nominal_current_x075_fixed080_collision_v1': 'cable_two_wave_period2_v1',
        'dev_combined_l1_nominal_x075_fixed080_collision_v1': 'cable_two_wave_period2_combined_v1',
    }
    assert new == tuple(replacements.get(name, name) for name in old)
    assert len(set(new)) == 7
    assert set(old) & set(new) == set(old) - replacements.keys()
    assert ACTIVE_SCENARIO_FAMILIES['cable_x075_two_wave_period2_v1'] == new
    assert all(get_scenario(name).name == name for name in new)


def test_joint_checkpoint_migration_keeps_name_based_sampling_and_policy_state():
    path = Path(__file__).resolve().parents[2] / 'tools/rl/migrate_joint_scene_family.py'
    spec = importlib.util.spec_from_file_location('migrate_joint_scene_family', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    family = SCENARIO_FAMILIES['cable_x075_fixed080_collision_v1']
    names = (family[0], family[4], family[1], family[6], family[5], family[2], family[3])
    weights = np.array([.1, .11, .12, .13, .14, .19, .21])
    state = dict(
        upper={'policy': object()}, lower={'policy': object()}, steps=10_000_000,
        weights=weights, rates={name: .7 for name in names},
        recent={name: [dict(scene=name, success=1)] for name in names},
        config=dict(steps=10_000_000, freeze=1_000_000),
    )
    migrated = module.migrate_checkpoint(state, 'cable_x075_two_wave_period2_v1', 10_000_000)
    assert migrated['scene_names'][:5] == list(names[:5])
    assert migrated['scene_names'][5:] == ['cable_two_wave_period2_v1', 'cable_two_wave_period2_combined_v1']
    np.testing.assert_allclose(migrated['weights'], [.1, .11, .12, .13, .14, .2, .2])
    for name in names[:5]:
        assert migrated['rates'][name] == state['rates'][name]
        assert migrated['recent'][name] == state['recent'][name]
    for name in migrated['scene_names'][5:]:
        assert migrated['rates'][name] == .5
        assert migrated['recent'][name] == []
    assert migrated['upper'] is state['upper'] and migrated['lower'] is state['lower']
    assert migrated['steps'] == state['steps']
    assert migrated['config'] == dict(steps=20_000_000, freeze=1_000_000)
    assert state['config']['steps'] == 10_000_000
