"""Default training gates, explicit alternatives, and saved-run restoration."""
import json
import sys
import zipfile

import pytest

from panda_cable_grasp.rl import train
from panda_cable_grasp.rl.workspace import WORKSPACE_SCENE_FAMILIES


def args(monkeypatch, extra=()):
    monkeypatch.setattr(sys, 'argv', ['train', *extra])
    return train.parse_args()


def test_bare_ordinary_run_uses_training_gates_and_no_evaluation(monkeypatch):
    a = args(monkeypatch)
    assert a.timesteps == 20_000_000 and a.workers == 48
    overridden = args(monkeypatch, ['--timesteps', '32', '--workers', '1'])
    assert overridden.timesteps == 32 and overridden.workers == 1
    assert overridden.rollout_ability_curriculum and len(overridden.training_scenario_names) == 7
    assert a.eval_freq == a.eval_workers == 0
    assert a.rollout_ability_curriculum and a.ordinary_family_curriculum and a.ordered_ability_curriculum
    assert a.rollout_gate_profile == 'fast' and a.rollout_initial_phase == 0
    assert a.workspace_scene_family == 'cable_x075_v1'
    assert set(a.training_scenario_names) == set(WORKSPACE_SCENE_FAMILIES['cable_x075_v1'])
    assert len(a.curriculum_training_mixes) == 7  # Six ability groups + adaptive terminal stage.
    assert a.curriculum_training_mixes[-1] == tuple(
        (name, .3 if 'midshape' in name else .08)
        for name, _ in a.curriculum_training_mixes[-1])


@pytest.mark.parametrize('extra', [
    ['--training-scenarios', 'id_static', '--curriculum-stage-steps', '0'],
    ['--no-rollout-ability-curriculum'],
    ['--no-ordinary-family-curriculum'],
    ['--execution-profile', 'legacy'],
])
def test_explicit_alternatives_are_not_replaced_by_default_course(monkeypatch, extra):
    a = args(monkeypatch, extra)
    assert not a.rollout_ability_curriculum and not a.ordinary_family_curriculum
    assert a.workspace_scene_family is None
    assert a.eval_freq == a.eval_workers == 0


def test_explicit_independent_evaluation_remains_available(monkeypatch):
    a = args(monkeypatch, ['--eval-freq', '100000'])
    assert not a.rollout_ability_curriculum
    assert (a.eval_freq, a.eval_workers) == (100000, 4)
    a = args(monkeypatch, ['--eval-freq', '50000', '--eval-workers', '1'])
    assert (a.eval_freq, a.eval_workers) == (50000, 1)
    with pytest.raises(SystemExit):
        args(monkeypatch, ['--rollout-ability-curriculum', '--eval-freq', '100000'])


def test_target_defaults_keep_their_own_evaluation_course(monkeypatch):
    a = args(monkeypatch, ['--target-node-task'])
    assert not a.rollout_ability_curriculum and not a.ordinary_family_curriculum
    assert (a.eval_freq, a.eval_workers) == (100000, 4)


@pytest.mark.parametrize('saved_gates', [False, True])
def test_resume_restores_gate_mode_family_and_evaluation(tmp_path, monkeypatch, saved_gates):
    model = tmp_path/'model.zip'
    state = dict(version='ordered_rollout_gate_v1', phase=0, scene_family='cable_x075_v1')
    with zipfile.ZipFile(model, 'w') as archive:
        archive.writestr('data', json.dumps({'rollout_gate_state': state} if saved_gates else {}))
    config = dict(robot='nero', action_mode='task_space_vertical_down',
        controller_profile='enhanced6_bounded_dls_v1', table_execution_guard_enabled=True,
        table_finger_collision_filter_enabled=False, rl_interface_version='baseline_v6_task_space_vertical_down',
        ordinary_family_curriculum=saved_gates, rollout_ability_curriculum=saved_gates,
        rollout_gate_profile='strict', workspace_scene_family='cable_x075_v1' if saved_gates else None,
        eval_freq=0 if saved_gates else 200000, eval_workers=0 if saved_gates else 2)
    (tmp_path/'training_config.json').write_text(json.dumps(config))
    a = args(monkeypatch, ['--resume', str(model)])
    assert a.rollout_ability_curriculum == a.ordinary_family_curriculum == saved_gates
    assert a.workspace_scene_family == config['workspace_scene_family']
    assert (a.eval_freq, a.eval_workers) == (config['eval_freq'], config['eval_workers'])
    if saved_gates:
        assert a.rollout_gate_profile == 'strict' and a.rollout_initial_phase == 0
        a = args(monkeypatch, ['--resume', str(model), '--no-rollout-ability-curriculum',
                              '--eval-freq', '100000'])
        assert not a.rollout_ability_curriculum
        assert (a.eval_freq, a.eval_workers) == (100000, 4)


def test_default_spawned_training_and_resume_never_create_evaluation_workers(tmp_path, monkeypatch):
    from stable_baselines3 import PPO

    def forbidden(*a, **kw):
        raise AssertionError('Independent evaluation was constructed')

    monkeypatch.setattr(train, 'make_eval_worker', forbidden)
    monkeypatch.setattr(train, 'plot_training_curves', lambda *a, **kw: None)
    common = ['--workers', '2', '--torch-threads', '1', '--n-steps', '2',
              '--batch-size', '2', '--n-epochs', '1', '--episode-seconds', '.04', '--timesteps', '8']
    first = tmp_path/'first'
    monkeypatch.setattr(sys, 'argv', ['train', '--output', str(first), *common])
    train.main()
    previous_episodes = 0
    for out, checkpoint in [(first, None), (tmp_path/'resumed', first/'final_model.zip')]:
        if checkpoint is not None:
            monkeypatch.setattr(sys, 'argv', ['train', '--output', str(out), '--resume', str(checkpoint), *common])
            train.main()
        config = json.loads((out/'training_config.json').read_text())
        assert config['ready_gripper_version'] == 'open_during_arm_ready_wait_v1'
        assert config['ready_action_version'] == 'discard_policy_actions_during_arm_ready_wait_v1'
        assert config['actual_eval_workers'] == config['eval_freq'] == config['eval_workers'] == 0
        assert not config['independent_evaluation_enabled'] and config['rollout_ability_curriculum']
        assert config['rollout_gate_profile'] == 'fast'
        assert len(config['training_scenario_names']) == 7
        model = PPO.load(out/'final_model.zip', device='cpu')
        assert model.num_timesteps == (8 if checkpoint is None else 16)
        assert model.rollout_gate_state['phase'] == 0
        assert model.rollout_gate_state['episode_counter'] > previous_episodes
        previous_episodes = model.rollout_gate_state['episode_counter']
        assert (out/'rollout_episodes.csv').is_file()
