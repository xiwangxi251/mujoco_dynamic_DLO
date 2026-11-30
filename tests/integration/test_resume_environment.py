"""Resume retains its task population and physical environment, not just RLConfig."""
from dataclasses import asdict
import json
import sys
import zipfile

import pytest

from panda_cable_grasp.rl import train
from panda_cable_grasp.rl.environment import RLConfig, action_interface_version
from panda_cable_grasp.rl.workspace import WORKSPACE_SCENE_FAMILIES


def saved_checkpoint(root, **changes):
    root.mkdir(parents=True, exist_ok=True)
    model = root / 'model.zip'
    with zipfile.ZipFile(model, 'w') as stream:
        stream.writestr('data', '{}')
    bank = root / 'bank'
    bank.mkdir()
    saved = dict(robot='nero', action_mode='task_space_vertical_down',
        rl_interface_version=action_interface_version('task_space_vertical_down', RLConfig()),
        controller_profile='enhanced7_continuous_v1', table_execution_guard_enabled=True,
        table_finger_collision_filter_enabled=False, eval_freq=0, eval_workers=0,
        rollout_ability_curriculum=False, ordinary_family_curriculum=False,
        rl_config=asdict(RLConfig()), episode_seconds=8., seed=123,
        training_distribution='id', training_scenario_names=['cable_static_v1', 'cable_two_wave_deformation_v1'],
        training_scenario_weights=[.25, .75], eval_distribution='id',
        eval_scenario_names=['cable_static_v1'], curriculum_stage_steps=0,
        initial_shape_bank_dir=str(bank.resolve()), initial_shape_seed_fallback='error')
    saved.update(changes)
    (root / 'training_config.json').write_text(json.dumps(saved))
    return model, saved


def parse(monkeypatch, model, *extra):
    monkeypatch.setattr(sys, 'argv', ['train', '--resume', str(model), *extra])
    return train.parse_args()


def test_family_and_separate_evaluation_are_restored_without_selector_conflicts(tmp_path, monkeypatch):
    names = list(WORKSPACE_SCENE_FAMILIES['cable_motion_v1'])
    weights = [.5, .1, .1, .1, .1, .1]
    model, _ = saved_checkpoint(tmp_path, workspace_scene_family='cable_motion_v1',
        training_distribution='l1', training_scenario_names=names, training_scenario_weights=weights)
    args = parse(monkeypatch, model)
    assert args.training_scenario_names == names and args.training_scenario_weights == weights
    assert args.eval_scenario_names == ['cable_static_v1']
    assert args.environment_config_resolution['changes'] == {}


def test_missing_bank_fails_early_and_explicit_replacement_is_reported(tmp_path, monkeypatch):
    model, _ = saved_checkpoint(tmp_path, initial_shape_bank_dir=str(tmp_path / 'missing'))
    with pytest.raises(SystemExit):
        parse(monkeypatch, model)
    args = parse(monkeypatch, model, '--initial-shape-bank-dir', str(tmp_path / 'bank'))
    assert 'initial_shape_bank_dir' in args.environment_config_resolution['changes']


def test_inactive_evaluation_bank_does_not_block_training(tmp_path, monkeypatch):
    model, _ = saved_checkpoint(tmp_path, eval_initial_shape_bank_dir=str(tmp_path / 'missing_eval'))
    args = parse(monkeypatch, model)
    assert args.eval_freq == 0 and args.eval_initial_shape_bank_dir.name == 'missing_eval'
    with pytest.raises(SystemExit):
        parse(monkeypatch, model, '--eval-freq', '1000')


def test_training_distribution_override_drops_old_family(tmp_path, monkeypatch):
    names = list(WORKSPACE_SCENE_FAMILIES['cable_motion_v1'])
    model, _ = saved_checkpoint(tmp_path, workspace_scene_family='cable_motion_v1',
        training_distribution='l1', training_scenario_names=names, training_scenario_weights=None)
    args = parse(monkeypatch, model, '--training-distribution', 'id')
    assert args.workspace_scene_family is None and args.training_scenario_names == list(WORKSPACE_SCENE_FAMILIES["cable_motion_v1"])
    assert args.training_scenario_weights is None


def test_target_workspace_restores_identity_and_start_protocol(tmp_path, monkeypatch):
    from panda_cable_grasp.rl.workspace import WorkspaceMask, DEFAULT_TARGET_WORKSPACE
    workspace = WorkspaceMask(DEFAULT_TARGET_WORKSPACE).manifest()
    workspace['path'] = 'Z:/old_host/unavailable.npz'
    model, _ = saved_checkpoint(tmp_path,
        rl_config=asdict(RLConfig(target_node_task=True, lift_only_mode_enabled=True)), target_workspace=workspace,
        workspace_start_protocol='physical_entry_v1', workspace_entry_seconds=4.,
        workspace_reset_attempts=9)
    args = parse(monkeypatch, model)
    assert args.target_workspace == DEFAULT_TARGET_WORKSPACE
    assert args.workspace_start_protocol == 'physical_entry_v1'
    assert args.workspace_entry_seconds == 4. and args.workspace_reset_attempts == 9
    assert args.environment_config_resolution['effective']['target_workspace']['sha256'] == workspace['sha256']


def test_saved_absence_of_target_workspace_is_preserved(tmp_path, monkeypatch):
    model, _ = saved_checkpoint(tmp_path,
        rl_config=asdict(RLConfig(target_node_task=True, lift_only_mode_enabled=True)), target_workspace=None)
    args = parse(monkeypatch, model)
    assert args.target_node_task and args.target_workspace is None


def test_pointcloud_frontend_restores_saved_fields_and_cli_override(tmp_path, monkeypatch):
    from panda_cable_grasp.rl.pointcloud import PointCloudObservationConfig
    cloud = json.loads(json.dumps(asdict(PointCloudObservationConfig(
        point_count=64, width=64, height=64, sensor_delay_steps=1,
        position_scale_m=.4, target_mask_radius_m=.01, depth_noise_std_at_1m=.002))))
    model, _ = saved_checkpoint(tmp_path, observation_mode='pointcloud', pointcloud=cloud)
    args = parse(monkeypatch, model)
    assert args.observation_mode == 'pointcloud'
    assert args.environment_config_resolution['effective']['pointcloud'] == cloud
    args = parse(monkeypatch, model, '--pointcloud-delay-steps', '2')
    effective = args.environment_config_resolution['effective']['pointcloud']
    assert effective == dict(cloud, sensor_delay_steps=2)


@pytest.mark.parametrize('change', [dict(training_scenario_weights=[1.]),
    dict(training_scenario_weights=[-1., 2.])])
def test_invalid_saved_environment_fails_before_workers(tmp_path, monkeypatch, change):
    model, _ = saved_checkpoint(tmp_path, **change)
    with pytest.raises(SystemExit):
        parse(monkeypatch, model)
