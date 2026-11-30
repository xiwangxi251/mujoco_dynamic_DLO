import json
import sys
import zipfile
import pytest
from panda_cable_grasp.rl import train
from panda_cable_grasp.rl.evaluate import evaluation_rl_config


@pytest.mark.parametrize('options', [[], ['--future-geometry'], ['--target-node-task']])
def test_fresh_training_disables_acceleration(monkeypatch, options):
    monkeypatch.setattr(sys, 'argv', ['train', *options])
    args = train.parse_args()
    assert train.rl_config_from_args(args).arm_acceleration_limits_enabled is False


@pytest.mark.parametrize('saved', [False, True, None, 'missing'])
def test_reference_and_explicit_disable(monkeypatch, tmp_path, saved):
    reference = tmp_path / 'reference.json'
    values = {} if saved == 'missing' else {'arm_acceleration_limits_enabled': saved}
    reference.write_text(json.dumps({'rl_config': values}))
    monkeypatch.setattr(sys, 'argv', ['train', '--rl-config-file', str(reference)])
    assert train.rl_config_from_args(train.parse_args()).arm_acceleration_limits_enabled is (
        False if saved == 'missing' else saved)
    monkeypatch.setattr(sys, 'argv', ['train', '--rl-config-file', str(reference),
                                    '--no-arm-acceleration-limits'])
    assert train.rl_config_from_args(train.parse_args()).arm_acceleration_limits_enabled is False
    monkeypatch.setattr(sys, 'argv', ['train', '--rl-config-file', str(reference),
                                    '--arm-acceleration-limits'])
    assert train.rl_config_from_args(train.parse_args()).arm_acceleration_limits_enabled is True


@pytest.mark.parametrize('saved', [False, True, None, 'missing'])
def test_resume_and_evaluation_do_not_adopt_fresh_default(monkeypatch, tmp_path, saved):
    checkpoint = tmp_path / 'model.zip'
    with zipfile.ZipFile(checkpoint, 'w') as z:
        z.writestr('data', json.dumps({'rl_interface_version': 'baseline_v6_task_space_vertical_down'}))
    values = {} if saved == 'missing' else {'arm_acceleration_limits_enabled': saved}
    values['ordinary_reward_profile'] = "session_height_v1"
    config = dict(robot='nero', action_mode='task_space_vertical_down',
        rl_interface_version='baseline_v6_task_space_vertical_down',
        controller_profile='enhanced7_continuous_v1', table_execution_guard_enabled=True,
        table_finger_collision_filter_enabled=False, rl_config=values,
        eval_freq=0, eval_workers=0, ordinary_family_curriculum=False,
        rollout_ability_curriculum=False)
    (tmp_path / 'training_config.json').write_text(json.dumps(config))
    monkeypatch.setattr(sys, 'argv', ['train', '--resume', str(checkpoint)])
    args = train.parse_args()
    expected = None if saved == 'missing' else saved
    assert train.rl_config_from_args(args).arm_acceleration_limits_enabled is expected
    assert evaluation_rl_config(type('Args', (), {'model': checkpoint})()).arm_acceleration_limits_enabled is expected
    if saved == 'missing':
        env = train.make_configured_env(args, seed=17, scenario_names=('cable_two_wave_deformation_v1',))
        try:
            assert env.base_env.config.arm_acceleration_limit_enabled is False
        finally:
            env.close()
