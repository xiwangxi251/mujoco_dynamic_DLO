"""Resume keeps the trained reward/action contract, including worker execution."""
from dataclasses import asdict
import hashlib
import json
import sys
import zipfile

import pytest

from panda_cable_grasp.rl import train
from panda_cable_grasp.rl.environment import RLConfig, action_interface_version
from panda_cable_grasp.rl.evaluate import evaluation_rl_config


def checkpoint(root, rl=None, **extra):
    from panda_cable_grasp.rl.resume_config import restored_action_values
    interface = action_interface_version('task_space_vertical_down',
        RLConfig(**restored_action_values(rl)) if rl is not None else None)
    root.mkdir(parents=True, exist_ok=True)
    model = root / 'model.zip'
    with zipfile.ZipFile(model, 'w') as archive:
        archive.writestr('data', json.dumps(dict(
            rl_interface_version=interface)))
    config = dict(robot='nero', action_mode='task_space_vertical_down',
        rl_interface_version=interface,
        controller_profile='enhanced6_bounded_dls_v1', table_execution_guard_enabled=True,
        table_finger_collision_filter_enabled=False, eval_freq=0, eval_workers=0,
        ordinary_family_curriculum=False, rollout_ability_curriculum=False,
        **extra)
    if rl is not None:
        config['rl_config'] = rl
    (root / 'training_config.json').write_text(json.dumps(config))
    return model


def parse(monkeypatch, model, *extra):
    monkeypatch.setattr(sys, 'argv', ['train', '--resume', str(model), *extra])
    return train.parse_args()


def selected_config():
    return asdict(RLConfig(arm_velocity_limit_scale=2., translation_delta_scale=.02,
        yaw_delta_scale=.04, reward_slip=-3., reward_active_open_after_secured=-9.,
        reward_reach_progress=7., height_band_low_m=.16, height_band_high_m=.22,
        reward_overheight_step=-.07, singularity_avoidance_enabled=False,
        safety_reward_enabled=True, reward_table_contact_step=-.08))


def test_acceleration_switch_restores_and_explicit_disable_wins(tmp_path, monkeypatch):
    saved = asdict(RLConfig(arm_acceleration_limits_enabled=True))
    model = checkpoint(tmp_path / 'acceleration', saved)
    args = parse(monkeypatch, model)
    assert train.rl_config_from_args(args).arm_acceleration_limits_enabled is True
    args = parse(monkeypatch, model, '--no-arm-acceleration-limits')
    assert train.rl_config_from_args(args).arm_acceleration_limits_enabled is False
    assert args.rl_config_resolution['changes']['arm_acceleration_limits_enabled'] == dict(
        saved=True, effective=False)


def test_lift_only_mode_is_saved_restored_and_can_be_disabled(tmp_path, monkeypatch):
    from panda_cable_grasp.env.environment import PUBLIC_SUCCESS_LIFT_GEOMETRY_VERSION

    saved = asdict(RLConfig(lift_only_mode_enabled=True))
    model = checkpoint(tmp_path / 'lift-only', saved)
    args = parse(monkeypatch, model)
    assert train.rl_config_from_args(args).lift_only_mode_enabled
    assert evaluation_rl_config(type('Args', (), {'model': model})()).lift_only_mode_enabled

    env = train.make_configured_env(args, seed=17, scenario_names=('id_static',))
    try:
        env.reset(seed=17)
        assert env.base_env.config.public_success_version == PUBLIC_SUCCESS_LIFT_GEOMETRY_VERSION
        assert env.execution_configuration()['rl_config'] == saved
    finally:
        env.close()

    args = parse(monkeypatch, model, '--no-lift-only-mode')
    assert not train.rl_config_from_args(args).lift_only_mode_enabled
    assert args.rl_config_resolution['changes']['lift_only_mode_enabled'] == dict(
        saved=True, effective=False)


def test_missing_historical_lift_only_field_stays_off_on_resume_and_evaluation(tmp_path, monkeypatch):
    saved = asdict(RLConfig())
    saved.pop('lift_only_mode_enabled')
    model = checkpoint(tmp_path / 'historical-lift-mode', saved)
    args = parse(monkeypatch, model)
    assert not train.rl_config_from_args(args).lift_only_mode_enabled
    assert not evaluation_rl_config(type('Args', (), {'model': model})()).lift_only_mode_enabled
    assert 'lift_only_mode_enabled' in args.rl_config_resolution['missing_fields']
    args = parse(monkeypatch, model, '--lift-only-mode')
    assert train.rl_config_from_args(args).lift_only_mode_enabled


def test_full_config_matches_saved_evaluation_and_first_worker(tmp_path, monkeypatch):
    saved = selected_config()
    model = checkpoint(tmp_path / 'original', saved)
    args = parse(monkeypatch, model)
    assert asdict(train.rl_config_from_args(args)) == saved
    assert asdict(evaluation_rl_config(type('Args', (), {'model': model})())) == saved
    assert args.rl_config_resolution['changes'] == {}
    assert args.rl_config_resolution['missing_fields'] == []
    assert args.arm_velocity_limit_scale == 2.
    assert args.height_band_low_m == .16 and args.enable_safety_penalties
    env = train.make_configured_env(args, seed=17, scenario_names=('id_static',))
    try:
        env.reset(seed=17)
        actual = env.execution_configuration()
        assert actual['rl_config'] == saved
        assert actual['effective_full6_profile']['angular_velocity_limit'] == 8.
    finally:
        env.close()


def test_cli_overrides_only_named_fields(tmp_path, monkeypatch):
    saved = selected_config()
    model = checkpoint(tmp_path, saved)
    args = parse(monkeypatch, model, '--arm-velocity-limit-scale=1',
        '--height-band-low-m', '.15', '--reward-overheight-step=-0.09')
    expected = dict(saved, arm_velocity_limit_scale=1., height_band_low_m=.15,
                    reward_overheight_step=-.09)
    assert asdict(train.rl_config_from_args(args)) == expected
    assert set(args.rl_config_resolution['changes']) == {
        'arm_velocity_limit_scale', 'height_band_low_m', 'reward_overheight_step'}


def test_reference_overlays_checkpoint_then_cli_wins(tmp_path, monkeypatch):
    saved = selected_config()
    model = checkpoint(tmp_path, saved)
    reference = tmp_path / 'reference.json'
    reference.write_text(json.dumps({'rl_config': dict(
        reward_slip=0., reward_active_open_after_secured=-8., arm_velocity_limit_scale=3.)}))
    args = parse(monkeypatch, model, '--rl-config-file', str(reference),
                 '--arm-velocity-limit-scale', '1')
    assert asdict(train.rl_config_from_args(args)) == dict(saved, reward_slip=0.,
        reward_active_open_after_secured=-8., arm_velocity_limit_scale=1.)


def test_boolean_overrides_and_historical_missing_fields(tmp_path, monkeypatch):
    saved = dict(ordinary_reward_profile='legacy', arm_velocity_limits_enabled=True,
                 height_band_reward_enabled=True, singularity_avoidance_enabled=True)
    model = checkpoint(tmp_path, saved)
    args = parse(monkeypatch, model, '--no-arm-velocity-limits',
                 '--disable-height-band-reward', '--disable-singularity-avoidance',
                 '--enable-safety-penalties')
    config = train.rl_config_from_args(args)
    assert not config.arm_velocity_limits_enabled
    assert not config.height_band_reward_enabled
    assert not config.singularity_avoidance_enabled
    assert config.safety_reward_enabled and config.reward_slip == -3.
    assert 'reward_slip' in args.rl_config_resolution['missing_fields']


def test_saved_target_identity_is_restored_before_default_resolution(tmp_path, monkeypatch):
    saved = asdict(RLConfig(target_node_task=True, target_reward_profile='tolerance_progress_v5',
        reward_slip=-2., target_u_min=.2, target_u_max=.8,
        target_wrong_event_penalty=3., target_wrong_event_cap=9.))
    model = checkpoint(tmp_path, saved, workspace_scene_family='cable_x075_v1')
    args = parse(monkeypatch, model)
    assert args.target_node_task and args.target_reward_profile == 'tolerance_progress_v5'
    assert asdict(train.rl_config_from_args(args)) == saved
    args = parse(monkeypatch, model, '--target-reward-profile', 'tolerance_progress_v6')
    assert asdict(train.rl_config_from_args(args)) == dict(saved,
        target_reward_profile='tolerance_progress_v6')


def test_workspace_reference_and_cli_overrides_survive_relocation(tmp_path, monkeypatch):
    from panda_cable_grasp.rl.action_workspace import DEFAULT_ACTION_WORKSPACE, LEGACY_ACTION_WORKSPACE
    saved = selected_config()
    saved.update(action_workspace_path='Z:/old_host/unavailable.json',
        action_workspace_sha256=hashlib.sha256(DEFAULT_ACTION_WORKSPACE.read_bytes()).hexdigest())
    model = checkpoint(tmp_path, saved)
    args = parse(monkeypatch, model)
    assert args.action_workspace == DEFAULT_ACTION_WORKSPACE
    assert train.rl_config_from_args(args).action_workspace_sha256 == saved['action_workspace_sha256']

    reference = tmp_path / 'workspace.json'
    reference.write_text(json.dumps(dict(action_workspace_path=str(LEGACY_ACTION_WORKSPACE),
        action_workspace_sha256=hashlib.sha256(LEGACY_ACTION_WORKSPACE.read_bytes()).hexdigest())))
    args = parse(monkeypatch, model, '--rl-config-file', str(reference))
    assert args.action_workspace == LEGACY_ACTION_WORKSPACE
    assert train.rl_config_from_args(args).action_workspace_path == str(LEGACY_ACTION_WORKSPACE.resolve())
    args = parse(monkeypatch, model, '--rl-config-file', str(reference), '--disable-action-workspace')
    resolved = train.rl_config_from_args(args)
    assert resolved.action_workspace_path is resolved.action_workspace_sha256 is None


def test_missing_rl_config_retains_legacy_fallback_and_reports_missing_fields(tmp_path, monkeypatch):
    model = checkpoint(tmp_path)
    args = parse(monkeypatch, model)
    config = train.rl_config_from_args(args)
    assert config.ordinary_reward_profile == 'legacy' and config.reward_slip == -3.
    assert 'translation_delta_scale' in args.rl_config_resolution['missing_fields']


@pytest.mark.parametrize('bad', [None, [], {'typo_reward': 1.}])
def test_invalid_saved_rl_config_fails_before_training(tmp_path, monkeypatch, bad):
    model = checkpoint(tmp_path)
    path = tmp_path / 'training_config.json'
    config = json.loads(path.read_text())
    config['rl_config'] = bad
    path.write_text(json.dumps(config))
    with pytest.raises(SystemExit):
        parse(monkeypatch, model)


def test_real_spawned_resume_preserves_custom_config(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(train, 'plot_training_curves', lambda *a, **kw: None)
    def forbidden(*a, **kw):
        raise AssertionError('Independent evaluation must stay disabled')
    monkeypatch.setattr(train, 'make_eval_worker', forbidden)
    reference = tmp_path / 'reference.json'
    reference.write_text(json.dumps({'rl_config': selected_config()}))
    first, resumed = tmp_path / 'first', tmp_path / 'resumed'
    common = ['--workers', '2', '--torch-threads', '1', '--n-steps', '2',
        '--batch-size', '2', '--n-epochs', '1', '--episode-seconds', '.04',
        '--timesteps', '8', '--training-scenarios', 'id_static', '--curriculum-stage-steps', '0']
    monkeypatch.setattr(sys, 'argv', ['train', '--output', str(first),
        '--rl-config-file', str(reference), *common])
    train.main()
    monkeypatch.setattr(sys, 'argv', ['train', '--output', str(resumed),
        '--resume', str(first / 'final_model.zip'), *common])
    train.main()
    assert 'resume_rl_config ' in capsys.readouterr().out
    for root in (first, resumed):
        config = json.loads((root / 'training_config.json').read_text())
        assert config['rl_config'] == selected_config()
        audit = json.loads((root / 'worker_configuration_audit.json').read_text())
        assert all(row['rl_config'] == selected_config() for row in audit)
    config = json.loads((resumed / 'training_config.json').read_text())
    assert config['rl_config_resolution']['changes'] == {}
    assert config['starting_timesteps'] == 8
    from stable_baselines3 import PPO
    assert PPO.load(resumed / 'final_model.zip', device='cpu').num_timesteps == 16
