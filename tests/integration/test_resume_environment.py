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
        controller_profile='enhanced6_bounded_dls_v1', table_execution_guard_enabled=True,
        table_finger_collision_filter_enabled=False, eval_freq=0, eval_workers=0,
        rollout_ability_curriculum=False, ordinary_family_curriculum=False,
        rl_config=asdict(RLConfig()), episode_seconds=8., disturbance=.7,
        geometric_safety_enabled=True, contact_read_cache_enabled=False, seed=123,
        training_distribution='legacy', training_scenario_names=['id_static', 'id_shape_nominal_current'],
        training_scenario_weights=[.25, .75], eval_distribution='legacy',
        eval_scenario_names=['id_static'], curriculum_stage_steps=0,
        replay_bank_dir=str(bank.resolve()), replay_seed_fallback='error')
    saved.update(changes)
    (root / 'training_config.json').write_text(json.dumps(saved))
    return model, saved


def parse(monkeypatch, model, *extra):
    monkeypatch.setattr(sys, 'argv', ['train', '--resume', str(model), *extra])
    return train.parse_args()


def test_saved_environment_and_population_reach_actual_worker(tmp_path, monkeypatch):
    model, saved = saved_checkpoint(tmp_path)
    args = parse(monkeypatch, model)
    assert args.episode_seconds == 8. and args.disturbance == .7 and args.seed == 123
    assert args.geometric_safety and not args.contact_read_cache
    assert args.training_scenario_names == saved['training_scenario_names']
    assert args.training_scenario_weights == [.25, .75]
    assert args.eval_scenario_names == ['id_static']
    assert str(args.replay_bank_dir) == saved['replay_bank_dir']
    assert args.environment_config_resolution['changes'] == {}
    env = train.make_worker(0, args)()
    try:
        _, info = env.reset(seed=123)
        actual = env.execution_configuration()['env_config']
        assert actual['episode_seconds'] == 8.
        assert actual['geometric_safety_enabled'] and not actual['contact_read_cache_enabled']
        assert actual['replay_seed_fallback'] == 'error'
        assert env._final_disturbance_scale == pytest.approx(.7 / 1.5)
        assert tuple(env._active_scenario_probabilities) == (.25, .75)
    finally:
        env.close()


def test_cli_changes_do_not_retain_old_scene_weights(tmp_path, monkeypatch):
    model, saved = saved_checkpoint(tmp_path)
    args = parse(monkeypatch, model, '--training-scenarios', 'id_static',
        '--episode-seconds', '9', '--disturbance', '1.1', '--no-geometric-safety')
    assert args.episode_seconds == 9. and args.disturbance == 1.1
    assert not args.geometric_safety
    assert args.training_scenario_names == args.eval_scenario_names == ['id_static']
    assert args.training_scenario_weights is None
    changes = args.environment_config_resolution['changes']
    assert changes['episode_seconds'] == dict(saved=8., effective=9.)
    assert changes['geometric_safety_enabled'] == dict(saved=True, effective=False)
    assert changes['training_scenario_names']['saved'] == saved['training_scenario_names']


def test_family_and_separate_evaluation_are_restored_without_selector_conflicts(tmp_path, monkeypatch):
    names = list(WORKSPACE_SCENE_FAMILIES['cable_x075_v1'])
    weights = [.4, .1, .1, .1, .1, .1, .1]
    model, _ = saved_checkpoint(tmp_path, workspace_scene_family='cable_x075_v1',
        training_distribution='l1', training_scenario_names=names, training_scenario_weights=weights)
    args = parse(monkeypatch, model)
    assert args.training_scenario_names == names and args.training_scenario_weights == weights
    assert args.eval_scenario_names == ['id_static']
    assert args.environment_config_resolution['changes'] == {}


def test_missing_bank_fails_early_and_explicit_replacement_is_reported(tmp_path, monkeypatch):
    model, _ = saved_checkpoint(tmp_path, replay_bank_dir=str(tmp_path / 'missing'))
    with pytest.raises(SystemExit):
        parse(monkeypatch, model)
    args = parse(monkeypatch, model, '--replay-bank-dir', str(tmp_path / 'bank'))
    assert 'replay_bank_dir' in args.environment_config_resolution['changes']


def test_inactive_evaluation_bank_does_not_block_training(tmp_path, monkeypatch):
    model, _ = saved_checkpoint(tmp_path, eval_replay_bank_dir=str(tmp_path / 'missing_eval'))
    args = parse(monkeypatch, model)
    assert args.eval_freq == 0 and args.eval_replay_bank_dir.name == 'missing_eval'
    with pytest.raises(SystemExit):
        parse(monkeypatch, model, '--eval-freq', '1000')


def test_training_distribution_override_drops_old_family(tmp_path, monkeypatch):
    names = list(WORKSPACE_SCENE_FAMILIES['cable_x075_v1'])
    model, _ = saved_checkpoint(tmp_path, workspace_scene_family='cable_x075_v1',
        training_distribution='l1', training_scenario_names=names, training_scenario_weights=None)
    args = parse(monkeypatch, model, '--training-distribution', 'legacy')
    assert args.workspace_scene_family is None and args.training_scenario_names is None
    assert args.training_scenario_weights is None


def test_target_workspace_restores_identity_and_start_protocol(tmp_path, monkeypatch):
    from panda_cable_grasp.rl.workspace import WorkspaceMask, DEFAULT_TARGET_WORKSPACE
    workspace = WorkspaceMask(DEFAULT_TARGET_WORKSPACE).manifest()
    workspace['path'] = 'Z:/old_host/unavailable.npz'
    model, _ = saved_checkpoint(tmp_path,
        rl_config=asdict(RLConfig(target_node_task=True)), target_workspace=workspace,
        workspace_start_protocol='physical_entry_v1', workspace_entry_seconds=4.,
        workspace_reset_attempts=9)
    args = parse(monkeypatch, model)
    assert args.target_workspace == DEFAULT_TARGET_WORKSPACE
    assert args.workspace_start_protocol == 'physical_entry_v1'
    assert args.workspace_entry_seconds == 4. and args.workspace_reset_attempts == 9
    assert args.environment_config_resolution['effective']['target_workspace']['sha256'] == workspace['sha256']


def test_saved_absence_of_target_workspace_is_preserved(tmp_path, monkeypatch):
    model, _ = saved_checkpoint(tmp_path,
        rl_config=asdict(RLConfig(target_node_task=True)), target_workspace=None)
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
    dict(training_scenario_weights=[-1., 2.]), dict(geometric_safety_enabled='false')])
def test_invalid_saved_environment_fails_before_workers(tmp_path, monkeypatch, change):
    model, _ = saved_checkpoint(tmp_path, **change)
    with pytest.raises(SystemExit):
        parse(monkeypatch, model)


def test_real_spawned_resume_keeps_environment_without_repeating_cli(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, 'plot_training_curves', lambda *a, **kw: None)
    first, resumed = tmp_path / 'first', tmp_path / 'resumed'
    bank = tmp_path / 'bank'
    bank.mkdir()
    common = ['--workers', '2', '--n-steps', '2', '--batch-size', '2', '--n-epochs', '1',
              '--torch-threads', '1', '--timesteps', '8']
    monkeypatch.setattr(sys, 'argv', ['train', '--output', str(first),
        '--training-scenarios', 'id_static:.25,id_shape_nominal_current:.75',
        '--eval-scenarios', 'id_static', '--curriculum-stage-steps', '0',
        '--episode-seconds', '.04', '--disturbance', '.7', '--seed', '123',
        '--replay-bank-dir', str(bank), '--replay-seed-fallback', 'error', *common])
    train.main()
    monkeypatch.setattr(sys, 'argv', ['train', '--output', str(resumed),
        '--resume', str(first / 'final_model.zip'), *common])
    train.main()
    assert 'resume_environment ' in capsys.readouterr().out
    a = json.loads((first / 'training_config.json').read_text())
    b = json.loads((resumed / 'training_config.json').read_text())
    for key in ('episode_seconds', 'disturbance', 'seed', 'replay_bank_dir',
        'replay_seed_fallback', 'training_scenario_names', 'training_scenario_weights', 'eval_scenario_names'):
        assert a[key] == b[key]
    assert b['environment_config_resolution']['changes'] == {}
    audit = json.loads((resumed / 'worker_configuration_audit.json').read_text())
    assert all(row['env_config']['episode_seconds'] == .04 for row in audit)
    assert all(row['env_config']['replay_seed_fallback'] == 'error' for row in audit)
    assert b['starting_timesteps'] == 8
    from stable_baselines3 import PPO
    assert PPO.load(resumed / 'final_model.zip', device='cpu').num_timesteps == 16
