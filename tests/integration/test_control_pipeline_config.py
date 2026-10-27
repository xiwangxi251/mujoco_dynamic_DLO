"""Whole-pipeline selection, honest overrides and exact saved-contract replay."""
from copy import deepcopy
import json
from unittest.mock import patch

import mujoco
import numpy as np
import pytest

from panda_cable_grasp.env.control_pipeline import (
    CONTROL_PIPELINES, configuration_hash, pipeline_defaults, validate_snapshot,
)
from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig
from panda_cable_grasp.rl.environment import VerticalDownRLCableGraspEnv
from panda_cable_grasp.rl import train, evaluate


def args(options=()):
    with patch('sys.argv', ['train', *options]):
        return train.parse_args()


@pytest.mark.parametrize('name', CONTROL_PIPELINES)
@pytest.mark.parametrize('robot', ['nero', 'panda'])
def test_cli_and_direct_api_resolve_the_same_six_layers(name, robot):
    parsed = args(['--control-pipeline', name, '--robot', robot])
    via_cli = train.make_configured_env(parsed, seed=17, scenario_names=('id_static',))
    direct = VerticalDownRLCableGraspEnv(robot=robot, control_pipeline=name,
        scenario_names=('id_static',)) if name != 'legacy' else None
    try:
        snapshot = via_cli.execution_configuration()['control_pipeline_config']
        assert validate_snapshot(snapshot) == snapshot
        assert snapshot['name'] == name and not snapshot['overrides']
        assert snapshot['layers']['control_dt'] == (.04 if name == 'legacy' else .02)
        if direct is not None:
            assert direct.execution_configuration()['control_pipeline_config'] == snapshot
        assert parsed.controller_profile == name
        if name == 'enhanced7_continuous_v1':
            assert not snapshot['env']['arm_acceleration_limit_enabled']
            assert not snapshot['rl']['arm_acceleration_limits_enabled']
            assert not snapshot['rl']['ik_acceleration_constraints_enabled']
            assert snapshot['env']['continuous_execution_reference_enabled']
            assert snapshot['env']['arm_velocity_limits_enabled']
            assert snapshot['env']['table_execution_guard_enabled']
    finally:
        via_cli.close()
        if direct is not None:
            direct.close()


@pytest.mark.parametrize('robot', ['nero', 'panda'])
def test_custom_snapshot_restores_full_contract_and_identical_physical_trace(robot):
    parsed = args(['--robot', robot, '--no-table-execution-guard',
                   '--ik-acceleration-soft-weight', '.3'])
    original = train.make_configured_env(parsed, seed=17, scenario_names=('id_static',))
    restored = None
    try:
        snapshot = original.execution_configuration()['control_pipeline_config']
        assert snapshot['name'] == 'custom'
        assert 'env.table_execution_guard_enabled' in snapshot['overrides']
        assert 'rl.ik_acceleration_soft_weight' in snapshot['overrides']
        # JSON round trip also checks tuples/ndarrays have a portable identity.
        snapshot = json.loads(json.dumps(snapshot))
        restored = VerticalDownRLCableGraspEnv(robot=robot,
            scenario_names=('id_static',), control_pipeline_config=snapshot)
        assert restored.execution_configuration()['control_pipeline_config'] == snapshot
        states = []
        for env in (original, restored):
            env.reset(seed=17)
            rows = []
            for action in ([.1, 0, -.1, .1, 1], [0, .1, 0, -.1, 1])*4:
                env.step(np.asarray(action))
                state = np.zeros(mujoco.mj_stateSize(env.model, mujoco.mjtState.mjSTATE_FULLPHYSICS))
                mujoco.mj_getState(env.model, env.data, state, mujoco.mjtState.mjSTATE_FULLPHYSICS)
                rows.append(np.r_[state, env.data.ctrl])
            states.append(rows)
        np.testing.assert_array_equal(states[0], states[1])
    finally:
        original.close()
        if restored is not None:
            restored.close()


def test_rule_environment_uses_same_lower_contract_and_records_adapter():
    from panda_cable_grasp.policies.scripted import DynamicCableGraspPolicy
    base = CableGraspEnv(EnvConfig(robot='nero', control_pipeline='enhanced7_continuous_v1'))
    try:
        DynamicCableGraspPolicy(base)
        snapshot = base.control_pipeline_configuration()
        assert snapshot['name'] == 'enhanced7_continuous_v1'
        assert snapshot['layers']['strategy_input'] == 'scripted_absolute_pose'
        assert snapshot['layers']['adapter']
        assert not snapshot['rl']  # Rule methods do not pretend to have PPO decoding.
        base.step(base.ready_ctrl.copy())
        assert base._uses_continuous_execution_reference()
    finally:
        base.close()


def test_bad_snapshot_and_incompatible_robot_fail_before_execution():
    base = CableGraspEnv(EnvConfig(robot='nero', control_pipeline='enhanced7_continuous_v1'))
    try:
        snapshot = base.control_pipeline_configuration()
    finally:
        base.close()
    bad = deepcopy(snapshot)
    bad['env']['table_execution_guard_enabled'] = False
    with pytest.raises(ValueError, match='hash mismatch'):
        EnvConfig(control_pipeline_config=bad)
    bad = deepcopy(snapshot)
    bad['layers']['physics_dt'] = .1
    bad['sha256'] = configuration_hash({k:v for k,v in bad.items() if k != 'sha256'})
    with pytest.raises(ValueError, match='compiled contract mismatch'):
        CableGraspEnv(EnvConfig(robot='nero', control_pipeline_config=bad))
    with pytest.raises(ValueError, match='robot mismatch'):
        CableGraspEnv(EnvConfig(robot='panda', control_pipeline_config=snapshot))


def test_saved_pipeline_reaches_training_and_evaluation_and_cli_override(tmp_path):
    parsed = args(['--no-table-execution-guard', '--ik-acceleration-soft-weight', '.2',
                   '--arm-acceleration-limits', '--ik-acceleration-constraints'])
    env = train.make_configured_env(parsed, seed=17, scenario_names=('id_static',))
    try:
        audit = env.execution_configuration()
    finally:
        env.close()
    saved = dict(robot='nero', action_mode='task_space_vertical_down',
        controller_profile='enhanced7_continuous_v1', table_execution_guard_enabled=False,
        table_finger_collision_filter_enabled=False, rl_config=audit['rl_config'],
        control_pipeline_config=audit['control_pipeline_config'],
        rl_interface_version='baseline_v7_vertical_down_instantaneous_yaw')
    (tmp_path/'training_config.json').write_text(json.dumps(saved))
    model = tmp_path/'model.zip'
    model.touch()
    resumed = args(['--resume', str(model)])
    assert train.rl_config_from_args(resumed).arm_acceleration_limits_enabled is True
    assert train.rl_config_from_args(resumed).ik_acceleration_constraints_enabled is True
    assert train.rl_config_from_args(resumed).ik_acceleration_soft_weight == .2
    restored = train.make_configured_env(resumed, seed=17, scenario_names=('id_static',))
    try:
        assert restored.execution_configuration()['control_pipeline_config'] == saved['control_pipeline_config']
    finally:
        restored.close()
    with patch('sys.argv', ['eval', '--model', str(model)]):
        evaluated = evaluate.parse_args()
    assert evaluate.evaluation_rl_config(evaluated).ik_acceleration_soft_weight == .2
    assert evaluate.evaluation_rl_config(evaluated).arm_acceleration_limits_enabled is True
    assert evaluate.evaluation_rl_config(evaluated).ik_acceleration_constraints_enabled is True
    override = args(['--resume', str(model), '--ik-acceleration-soft-weight', '.7'])
    assert train.rl_config_from_args(override).ik_acceleration_soft_weight == .7
    fresh = args(['--control-pipeline-config', str(tmp_path/'training_config.json')])
    assert train.rl_config_from_args(fresh).ik_acceleration_soft_weight == .2
    assert fresh.table_execution_guard is False
    copied = train.make_configured_env(fresh, seed=17, scenario_names=('id_static',))
    try:
        assert copied.execution_configuration()['control_pipeline_config'] == saved['control_pipeline_config']
    finally:
        copied.close()


def test_conflicting_names_fail_and_old_alias_remains_usable():
    with pytest.raises(SystemExit):
        args(['--control-pipeline', 'legacy', '--controller-profile', 'enhanced7_continuous_v1'])
    old = args(['--controller-profile', 'enhanced6_bounded_dls_v1'])
    assert old.control_pipeline == 'enhanced6_bounded_dls_v1'
    assert train.rl_config_from_args(old).yaw_control_mode == 'accumulated_target'


@pytest.mark.parametrize('acceleration', [False, None])
@pytest.mark.parametrize('velocity', [False, True])
def test_reference_choices_reach_runtime_custom_snapshot_and_resume(tmp_path, acceleration, velocity):
    scale = 1.7 if velocity else 1.0
    reference = tmp_path/'reference.json'
    reference.write_text(json.dumps({'rl_config': {
        'arm_acceleration_limits_enabled': acceleration,
        'arm_velocity_limits_enabled': velocity,
        'arm_velocity_limit_scale': scale,
    }}))
    parsed = args(['--rl-config-file', str(reference)])
    env = train.make_configured_env(parsed, seed=17, scenario_names=('id_static',))
    restored = None
    try:
        audit = env.execution_configuration()
        snapshot = audit['control_pipeline_config']
        assert snapshot['name'] == 'custom'
        assert snapshot['rl']['arm_acceleration_limits_enabled'] is acceleration
        assert snapshot['rl']['arm_velocity_limits_enabled'] is velocity
        assert snapshot['rl']['arm_velocity_limit_scale'] == scale
        assert env.base_env.config.arm_acceleration_limit_enabled is False
        assert env.base_env.config.arm_velocity_limits_enabled is velocity
        assert env.base_env.config.arm_velocity_limit_scale == scale
        if acceleration is None:
            assert 'rl.arm_acceleration_limits_enabled' in snapshot['overrides']
        assert validate_snapshot(snapshot) == snapshot
        saved = dict(robot='nero', action_mode='task_space_vertical_down',
            controller_profile='enhanced7_continuous_v1',
            table_execution_guard_enabled=env.base_env.config.table_execution_guard_enabled,
            table_finger_collision_filter_enabled=env.table_finger_collision_filter_enabled,
            rl_interface_version=train.action_interface_version(env.action_mode, env.rl_config), **audit)
        (tmp_path/'training_config.json').write_text(json.dumps(saved))
        model = tmp_path/'model.zip'
        model.touch()
        resumed = args(['--resume', str(model)])
        restored = train.make_configured_env(resumed, seed=17, scenario_names=('id_static',))
        assert restored.execution_configuration()['control_pipeline_config'] == snapshot
    finally:
        env.close()
        if restored is not None:
            restored.close()
    override = args(['--rl-config-file', str(reference), '--arm-velocity-limits',
                     '--arm-velocity-limit-scale', '2.0', '--arm-acceleration-limits'])
    resolved = train.rl_config_from_args(override)
    assert resolved.arm_acceleration_limits_enabled is True
    assert resolved.arm_velocity_limits_enabled is True
    assert resolved.arm_velocity_limit_scale == 2.0


def test_snapshot_defaults_do_not_leak_between_callers():
    first = pipeline_defaults('enhanced7_continuous_v1')
    first['env']['table_execution_guard_enabled'] = False
    assert pipeline_defaults('enhanced7_continuous_v1')['env']['table_execution_guard_enabled']


def test_recording_worker_receives_saved_lower_contract(tmp_path):
    from argparse import Namespace
    from panda_cable_grasp.env.control_pipeline import (
        pipeline_job_kwargs, resolve_cli_pipeline, configure_env_from_args,
    )
    base = CableGraspEnv(EnvConfig(robot='nero', control_pipeline='enhanced7_continuous_v1',
        table_execution_guard_enabled=False))
    worker = None
    try:
        base.configure_nero_pd_gains('amplified_v1')
        snapshot = base.control_pipeline_configuration()
        path = tmp_path/'pipeline.json'
        path.write_text(json.dumps(snapshot))
        parsed = Namespace(control_pipeline=None, controller_profile='enhanced7_continuous_v1',
            control_pipeline_config=path, table_execution_guard=None)
        resolve_cli_pipeline(parsed, ['--control-pipeline-config', str(path)])
        job = Namespace(**pipeline_job_kwargs(parsed), controller_profile=parsed.controller_profile,
                        table_execution_guard=parsed.table_execution_guard)
        config = configure_env_from_args(EnvConfig(robot='nero'), job)
        worker = CableGraspEnv(config)
        assert worker.control_pipeline_configuration() == snapshot
    finally:
        base.close()
        if worker is not None:
            worker.close()


@pytest.mark.parametrize('generic', [False, True])
def test_nullable_historical_switch_and_optional_geometry_restore_exactly(tmp_path, generic):
    from panda_cable_grasp.rl.environment import RLConfig
    original = VerticalDownRLCableGraspEnv(robot='nero', control_pipeline='enhanced7_continuous_v1',
        scenario_names=('id_static',), geometric_safety_enabled=generic,
        rl_config=RLConfig(arm_acceleration_limits_enabled=None))
    other = None
    try:
        snapshot = original.execution_configuration()['control_pipeline_config']
        path = tmp_path/'pipeline.json'
        path.write_text(json.dumps(snapshot))
        parsed = args(['--control-pipeline-config', str(path)])
        assert train.rl_config_from_args(parsed).arm_acceleration_limits_enabled is None
        other = train.make_configured_env(parsed, seed=17, scenario_names=('id_static',))
        assert other.execution_configuration()['control_pipeline_config'] == snapshot
    finally:
        original.close()
        if other is not None:
            other.close()


def test_named_env_honors_explicit_false_and_adapter_configuration_restores():
    from panda_cable_grasp.policies.scripted import DynamicCableGraspPolicy, PolicyConfig
    base = CableGraspEnv(EnvConfig(robot='nero', control_pipeline='enhanced7_continuous_v1',
        table_execution_guard_enabled=False, arm_acceleration_limit_enabled=False))
    other = None
    try:
        policy = DynamicCableGraspPolicy(base, PolicyConfig(follow_target_tangent=False))
        snapshot = base.control_pipeline_configuration()
        assert snapshot['name'] == 'custom'
        assert not snapshot['env']['table_execution_guard_enabled']
        assert not snapshot['env']['arm_acceleration_limit_enabled']
        other = CableGraspEnv(EnvConfig(robot='nero', control_pipeline_config=snapshot))
        restored = DynamicCableGraspPolicy(other)
        assert restored.config == policy.config
        assert other.control_pipeline_configuration() == snapshot
    finally:
        base.close()
        if other is not None:
            other.close()


def test_table_parameters_and_actual_pd_overrides_survive_a_saved_contract():
    base = CableGraspEnv(EnvConfig(robot='nero', control_pipeline='enhanced7_continuous_v1',
        control_pipeline_overrides={'table_execution_guard_parameters': {'margin_m': .002}}))
    other = None
    try:
        base.step(base.ready_ctrl.copy())
        assert base._table_execution_guard.config.margin_m == .002
        base.configure_nero_pd_gains('amplified_v1')
        snapshot = base.control_pipeline_configuration()
        assert snapshot['name'] == 'custom' and 'actuation.kp' in snapshot['overrides']
        other = CableGraspEnv(EnvConfig(robot='nero', control_pipeline_config=snapshot))
        other.step(other.ready_ctrl.copy())
        assert other._table_execution_guard.config.margin_m == .002
        assert other.control_pipeline_configuration() == snapshot
    finally:
        base.close()
        if other is not None:
            other.close()


@pytest.mark.parametrize('module,required', [
    ('run_grasp', []),
    ('run_dynamicvla', ['--scenario', 'id_static']),
    ('run_diffusion_policy', ['--scenario', 'id_static', '--model', 'unused.zip']),
    ('run_lowdim_diffusion_policy', ['--scenario', 'id_static', '--model', 'unused.zip', '--output-dir', 'unused']),
    ('run_pi05', ['--checkpoint', 'unused']),
])
@pytest.mark.parametrize('name', CONTROL_PIPELINES)
def test_strategy_cli_entries_share_the_pipeline_resolver(module, required, name, tmp_path):
    from importlib import import_module
    entry = import_module('panda_cable_grasp.cli.'+module)
    checkpoint = tmp_path/'unused.zip'
    checkpoint.touch()
    required = [str(checkpoint) if item == 'unused.zip' else item for item in required]
    with patch('sys.argv', [module, *required, '--control-pipeline', name]):
        parsed = entry.parse_args()
    assert parsed.control_pipeline == parsed.controller_profile == name
    assert parsed.table_execution_guard == (name != 'legacy')
