import json
from dataclasses import replace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from panda_cable_grasp.env.cable_discretization import spaced_cable_xml
from panda_cable_grasp.env.environment import EnvConfig, XML_PATH
from panda_cable_grasp.env.replay_bank import ReplayBank
from panda_cable_grasp.scenarios.registry import CABLE_MOTION_FAMILY, SCENARIO_FAMILIES, get_scenario


def test_six_scene_benchmark_uses_one_cable_collision_model():
    scenes = [get_scenario(name) for name in SCENARIO_FAMILIES[CABLE_MOTION_FAMILY]]
    assert len(scenes) == 6
    for scene in scenes:
        assert scene.cable_length_scale == 1.0
        assert scene.cable_length_scale_range is None
        assert scene.cable_discretization == "spacing_020_v1"
    assert get_scenario("cable_two_wave_period2_v1").cable_discretization == "legacy_v1"
    assert get_scenario("cable_two_wave_period2_combined_v1").cable_discretization == "legacy_v1"


def test_family_preserves_v3_motion_and_uses_its_own_collision_bank():
    old = SCENARIO_FAMILIES['cable_x075_sector_speed_v3']
    new = SCENARIO_FAMILIES['cable_x075_fixed080_collision_v1']
    assert len(new) == len(set(new)) == 7
    for a, b in zip(map(get_scenario, old), map(get_scenario, new)):
        ao, bo = a.to_env_overrides(), b.to_env_overrides()
        for key in ('shape_motion_scale', 'rigid_motion_speed_range',
                    'motion_frequency_scale', 'initial_placement_version',
                    'initial_placement_min_fraction', 'arm_motion_start_delay'):
            assert ao[key] == bo[key]
        assert b.cable_length_scale == 1.0 and b.cable_length_scale_range is None
        assert bo['cable_discretization'] == 'spacing_020_v1'
        for key in ('replay_bank', 'initial_shape_bank'):
            assert bo[key] == ('replay_src_shape_fixed080_collision_v1' if ao[key] else None)
        assert get_scenario(a.name).cable_discretization == 'legacy_v1'


def test_collision_exclusions_are_exactly_overlapping_material_neighbors():
    root = ET.fromstring(spaced_cable_xml(XML_PATH.read_text(), .8))
    assert root.find(".//composite[@prefix='cable']").get('count') == '41 1 1'
    exclusions = root.findall('./contact/exclude')
    assert len(exclusions) == 38
    names = ['cableB_first'] + [f'cableB_{i}' for i in range(1, 39)] + ['cableB_last']
    assert {(e.get('body1'), e.get('body2')) for e in exclusions} == {
        (names[i], names[i + 2]) for i in range(38)
    }
    assert len(root.findall('./contact/pair')) == 40


def bank_file(tmp_path, *, mixed=False):
    p = tmp_path / 'bank.npz'
    np.savez(p, format_version=2, meta_json=json.dumps(dict(control_dt=.02,
        source_env_overrides=dict(cable_length_scale=1.))),
        seeds=np.array([1, 2]), positions_xy=np.zeros((2, 3, 4, 2)),
        valid_steps=np.array([3, 3]), placed_com_xy=np.zeros((2, 2)),
        target_index=np.zeros(2), cable_ids=np.tile(np.arange(4), (2, 1)),
        node_counts=np.array([4, 3 if mixed else 4]), length_scales=np.ones(2))
    return p


def test_fixed_topology_v2_bank_retains_legacy_identity_api(tmp_path):
    bank = ReplayBank(bank_file(tmp_path))
    assert bank.node_count == 4 and bank.entry_count == 2
    bank.check_compatible(np.arange(4), .02)
    # Cross-platform material-name compatibility must remain available.
    bank.check_compatible(np.arange(4) + 10, .02,
        node_names=('a', 'b', 'c', 'd'), bank_node_names=('a', 'b', 'c', 'd'))
    with pytest.raises(ValueError, match='ordering'):
        bank.check_compatible(np.arange(4) + 10, .02)
    assert bank.trajectory(1, 2).delta_position.shape == (3, 2)


def test_mixed_topology_bank_is_not_silently_reinterpreted(tmp_path):
    with pytest.raises(ValueError, match='uniform fixed-topology'):
        ReplayBank(bank_file(tmp_path, mixed=True))


def test_invalid_discretization_is_rejected():
    with pytest.raises(ValueError, match='discretization'):
        EnvConfig(cable_discretization='typo')
    with pytest.raises(ValueError, match='discretization'):
        replace(get_scenario(SCENARIO_FAMILIES['cable_x075_fixed080_collision_v1'][0]),
                cable_discretization='typo')
