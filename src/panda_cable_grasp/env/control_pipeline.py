"""Versioned strategy-to-actuator contracts shared by all environment entries.

Only configuration lives here. The controller, solver and physical step remain
in their existing modules. Old callers without a pipeline retain their settings.
"""
from copy import deepcopy
from dataclasses import asdict, is_dataclass
import hashlib
import json
from functools import lru_cache

DEFAULT_CONTROL_PIPELINE = 'enhanced7_continuous_v1'
CONTROL_PIPELINES = ('legacy', 'enhanced6_bounded_dls_v1', DEFAULT_CONTROL_PIPELINE)
SCHEMA = 'control_pipeline_v1'


@lru_cache(maxsize=1)
def _default_workspace():
    from ..rl.action_workspace import DEFAULT_ACTION_WORKSPACE
    path = DEFAULT_ACTION_WORKSPACE.resolve()
    return str(path), hashlib.sha256(path.read_bytes()).hexdigest()

ENV_FIELDS = (
    'controller_profile', 'frame_skip', 'arm_velocity_limits_enabled',
    'arm_velocity_limit_scale', 'arm_acceleration_limit_enabled',
    'arm_joint_velocity_limits', 'arm_joint_acceleration_limits',
    'hand_cartesian_velocity_limit_enabled', 'hand_linear_velocity_limit',
    'hand_angular_velocity_limit', 'continuous_execution_reference_enabled',
    'table_execution_guard_enabled', 'nero_pd_gain_profile',
    'table_execution_guard_parameters',
    'geometric_safety_enabled', 'gripper_finger_velocity_limit',
    'low_level_velocity_guard_fraction',
    'geometric_safety_hard_margin', 'geometric_safety_soft_margin',
    'geometric_safety_skip_distance', 'geometric_safety_path_samples',
    'geometric_safety_projection_steps', 'geometric_safety_braking_time',
    'geometric_safety_recovery_lift',
)
RL_FIELDS = (
    'translation_delta_scale', 'yaw_delta_scale', 'yaw_control_mode',
    'vertical_down_tilt_gain', 'arm_velocity_limits_enabled',
    'arm_velocity_limit_scale', 'arm_acceleration_limits_enabled',
    'ik_acceleration_constraints_enabled', 'ik_acceleration_constraint_mode',
    'ik_acceleration_soft_weight', 'ik_damping', 'singularity_avoidance_enabled',
    'action_workspace_path', 'action_workspace_sha256',
    'singularity_soft_sigma', 'singularity_hard_sigma', 'singularity_max_damping',
    'singularity_posture_gain', 'singularity_joint_limit_gain',
    'singularity_joint_limit_buffer_ratio', 'singularity_nullspace_velocity_limit',
    'singularity_joint_margin_ratio', 'gripper_close_threshold',
    'gripper_open_threshold', 'gripper_closed_ctrl',
)


def pipeline_defaults(name):
    if name not in CONTROL_PIPELINES:
        raise ValueError(f'Unknown control pipeline: {name}')
    enhanced = name != 'legacy'
    modern = name == DEFAULT_CONTROL_PIPELINE
    result = dict(
        env=dict(controller_profile=name, frame_skip=10 if enhanced else 20,
            arm_velocity_limits_enabled=True, arm_velocity_limit_scale=1.,
            arm_acceleration_limit_enabled=not modern,
            hand_cartesian_velocity_limit_enabled=enhanced,
            hand_linear_velocity_limit=.9 if enhanced else 1.,
            hand_angular_velocity_limit=4. if enhanced else 2.,
            continuous_execution_reference_enabled=modern,
            table_execution_guard_enabled=enhanced,
            nero_pd_gain_profile='reference_v1' if modern else 'amplified_v1',
            geometric_safety_enabled=False, gripper_finger_velocity_limit=.20,
            low_level_velocity_guard_fraction=1.),
        rl=dict(translation_delta_scale=.018 if modern else .010,
            yaw_delta_scale=.080 if modern else .020,
            yaw_control_mode='instantaneous' if modern else 'accumulated_target',
            vertical_down_tilt_gain=50., arm_velocity_limits_enabled=True,
            arm_velocity_limit_scale=1., arm_acceleration_limits_enabled=not modern,
            ik_acceleration_constraints_enabled=False,
            ik_acceleration_constraint_mode='soft' if modern else 'hard',
            ik_acceleration_soft_weight=1.),
    )
    if enhanced:
        path, digest = _default_workspace()
        result['rl'].update(action_workspace_path=path, action_workspace_sha256=digest)
    from .table_execution_guard import GuardConfig
    result['env']['table_execution_guard_parameters'] = asdict(GuardConfig())
    return result


def _plain(value):
    from pathlib import Path
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if hasattr(value, 'tolist'):
        return _plain(value.tolist())
    return value


def configuration_hash(payload):
    return hashlib.sha256(json.dumps(_plain(payload), sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def restore_adapter_config(config_type, values):
    from dataclasses import fields
    values = deepcopy(values)
    for field in fields(config_type):
        if isinstance(field.default, tuple) and isinstance(values.get(field.name), list):
            values[field.name] = tuple(values[field.name])
    return config_type(**values)


def validate_snapshot(snapshot):
    if not isinstance(snapshot, dict) or snapshot.get('schema') != SCHEMA:
        raise ValueError('Unsupported saved control pipeline schema')
    payload = {k: v for k, v in snapshot.items() if k != 'sha256'}
    if snapshot.get('sha256') != configuration_hash(payload):
        raise ValueError('Saved control pipeline hash mismatch')
    if snapshot.get('base_pipeline') not in CONTROL_PIPELINES:
        raise ValueError('Unknown saved base control pipeline')
    if snapshot.get('robot') not in ('nero', 'panda'):
        raise ValueError('Unknown saved control pipeline robot')
    if snapshot.get('name') not in ('custom', snapshot['base_pipeline']):
        raise ValueError('Invalid saved control pipeline name')
    for group, allowed in (('env', ENV_FIELDS), ('rl', RL_FIELDS)):
        values = snapshot.get(group)
        if not isinstance(values, dict) or set(values)-set(allowed):
            raise ValueError(f'Invalid saved control pipeline {group} fields')
    if set(snapshot['env']) != set(ENV_FIELDS):
        raise ValueError('Saved control pipeline is missing environment fields')
    layers = snapshot.get('layers')
    required = {'strategy_input', 'adapter', 'full6', 'fourth', 'fifth', 'table_geometry',
                'table_parameters', 'physics_dt', 'control_dt', 'gravity_feedforward',
                'kp', 'kd', 'actuator_force_limits', 'joint_ranges', 'pd_semantics'}
    if not isinstance(layers, dict) or not required.issubset(layers):
        raise ValueError('Saved control pipeline is missing layer definitions')
    return deepcopy(snapshot)


def apply_env_pipeline(config, name, overrides=None, *, saved=None):
    """Resolve a named preset or an exact saved contract before compilation."""
    if saved is not None:
        saved = validate_snapshot(saved)
        name = saved['base_pipeline']
        values = deepcopy(saved['env'])
    else:
        values = pipeline_defaults(name)['env']
    overrides = dict(overrides or {})
    if set(overrides)-set(ENV_FIELDS):
        raise ValueError(f'Unknown environment pipeline overrides: {sorted(set(overrides)-set(ENV_FIELDS))}')
    values.update(overrides)
    for key, value in values.items():
        setattr(config, key, value)
    config.control_pipeline = name
    config.control_pipeline_overrides = deepcopy(values)
    config.control_pipeline_config = deepcopy(saved)
    return config


def restore_saved_actuation(base, snapshot):
    """Restore recorded gain overrides; force limits/robot geometry are verified, never rewritten."""
    import numpy as np
    saved = validate_snapshot(snapshot)
    for key in ('kp', 'kd'):
        values = np.asarray(saved['layers'].get(key), dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError(f'Invalid saved pipeline actuation: {key}')
    ids = base.arm_actuator_ids
    base.model.actuator_gainprm[ids, 0] = saved['layers']['kp']
    base.model.actuator_biasprm[ids, 1] = -np.asarray(saved['layers']['kp'])
    base.model.actuator_biasprm[ids, 2] = -np.asarray(saved['layers']['kd'])


def resolve_cli_pipeline(args, argv, *, saved=None):
    """Explicit CLI > saved contract > named defaults; aliases remain supported."""
    supplied = {s.split('=', 1)[0] for s in argv if s.startswith('--')}
    explicit = '--control-pipeline' in supplied
    path = getattr(args, 'control_pipeline_config', None)
    if path is not None:
        if explicit:
            raise ValueError('Choose --control-pipeline or --control-pipeline-config, not both')
        from pathlib import Path
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        saved = {**(saved or {}), 'control_pipeline_config': data.get('control_pipeline_config', data)}
    name = getattr(args, 'control_pipeline', None)
    snapshot = saved.get('control_pipeline_config') if saved else None
    if snapshot is not None and not explicit:
        snapshot = validate_snapshot(snapshot)
        for key, value in (saved.get('rl_config') or {}).items():
            if key in snapshot['rl'] and _plain(value) != snapshot['rl'][key]:
                raise ValueError(f'Saved pipeline disagrees with RLConfig: {key}')
        for key in ('controller_profile', 'table_execution_guard_enabled'):
            if key in saved and saved[key] != snapshot['env'][key]:
                raise ValueError(f'Saved pipeline disagrees with execution metadata: {key}')
        name = snapshot['base_pipeline']
        if '--robot' not in supplied:
            args.robot = snapshot['robot']
        if hasattr(args, 'action_mode') and '--action-mode' not in supplied and snapshot['rl']:
            args.action_mode = snapshot['layers']['strategy_input']
    elif name is None:
        name = getattr(args, 'controller_profile', None) or DEFAULT_CONTROL_PIPELINE
    defaults = pipeline_defaults(name)
    # The old lower-level flag is an alias for choosing a base pipeline. A
    # conflicting pair is almost always an entry-point mistake, so reject it.
    if explicit and '--controller-profile' in supplied and args.controller_profile != name:
        raise ValueError('--control-pipeline conflicts with --controller-profile')
    args.control_pipeline = name
    args._control_pipeline_explicit = explicit
    args._control_pipeline_compatibility = bool(saved and snapshot is None and not explicit)
    args._control_pipeline_snapshot = snapshot if not explicit else None
    if explicit and hasattr(args, 'action_mode') and '--action-mode' not in supplied and not saved:
        args.action_mode = 'task_space' if name == 'legacy' else 'task_space_vertical_down'
    if snapshot is not None and hasattr(args, 'disable_table_finger_collision_filter'):
        adapter = snapshot['layers']['adapter']
        if ('table_finger_collision_filter_enabled' in adapter
                and not supplied.intersection({'--disable-table-finger-collision-filter', '--enable-table-finger-collision-filter'})):
            args.disable_table_finger_collision_filter = not adapter['table_finger_collision_filter_enabled']
    elif explicit and hasattr(args, 'disable_table_finger_collision_filter'):
        if not supplied.intersection({'--disable-table-finger-collision-filter', '--enable-table-finger-collision-filter'}):
            args.disable_table_finger_collision_filter = name != 'legacy'
    source = snapshot['env'] if snapshot is not None and not explicit else defaults['env']
    aliases = dict(controller_profile='controller_profile',
        table_execution_guard='table_execution_guard_enabled',
        arm_acceleration_limits='arm_acceleration_limit_enabled',
        arm_velocity_limits='arm_velocity_limits_enabled',
        geometric_safety='geometric_safety_enabled')
    for argument, field in aliases.items():
        option = '--'+argument.replace('_', '-')
        if option in supplied or '--no-'+argument.replace('_', '-') in supplied:
            continue
        if explicit or snapshot is not None or getattr(args, argument, None) is None:
            # Historical manifests without a full snapshot already restored
            # their settings in the existing compatibility resolver.
            if not saved or snapshot is not None or explicit:
                setattr(args, argument, source[field])
    if explicit or snapshot is not None:
        for argument, field in (
                ('ik_acceleration_constraints', 'ik_acceleration_constraints_enabled'),
                ('ik_acceleration_constraint_mode', 'ik_acceleration_constraint_mode'),
                ('ik_acceleration_soft_weight', 'ik_acceleration_soft_weight')):
            option = '--'+argument.replace('_', '-')
            if hasattr(args, argument) and option not in supplied and '--no-'+argument.replace('_', '-') not in supplied:
                values = snapshot['rl'] if snapshot is not None and not explicit else defaults['rl']
                if field in values:
                    setattr(args, argument, values[field])
    return args


def env_pipeline_kwargs(args):
    name = getattr(args, 'control_pipeline', None)
    if name is None or getattr(args, '_control_pipeline_compatibility', False):
        return {}
    overrides = {}
    for argument, key in (('controller_profile', 'controller_profile'),
            ('table_execution_guard', 'table_execution_guard_enabled'),
            ('arm_acceleration_limits', 'arm_acceleration_limit_enabled'),
            ('arm_velocity_limits', 'arm_velocity_limits_enabled'),
            ('geometric_safety', 'geometric_safety_enabled')):
        value = getattr(args, argument, None)
        if value is not None:
            overrides[key] = value
    return dict(control_pipeline=name, control_pipeline_overrides=overrides,
        control_pipeline_config=getattr(args, '_control_pipeline_snapshot', None))


def pipeline_job_kwargs(args):
    """Keep the resolved contract intact across recording worker processes."""
    return {key: deepcopy(getattr(args, key, None)) for key in (
        'control_pipeline', '_control_pipeline_snapshot', '_control_pipeline_compatibility',
        'arm_acceleration_limits', 'arm_velocity_limits', 'geometric_safety')}


def configure_env_from_args(config, args):
    kwargs = env_pipeline_kwargs(args)
    if kwargs:
        apply_env_pipeline(config, kwargs['control_pipeline'],
            kwargs['control_pipeline_overrides'], saved=kwargs['control_pipeline_config'])
        config.__post_init__()
    return config


def verify_restored_pipeline(base, snapshot):
    """Fail before the first controlled step if compiled semantics drifted."""
    saved = validate_snapshot(snapshot)
    if saved['robot'] != base.robot:
        raise ValueError('Saved control pipeline robot mismatch')
    current = pipeline_snapshot(base)
    # These fields are derived from executable code or the compiled robot;
    # restoring scalar flags alone must never silently ignore a model change.
    for key in ('table_parameters', 'physics_dt', 'kp', 'kd',
                'actuator_force_limits', 'joint_ranges'):
        if current['layers'][key] != saved['layers'][key]:
            raise ValueError(f'Saved control pipeline compiled contract mismatch: {key}')
    for key in ('linear_gain', 'angular_gain', 'damping', 'ready_posture_gain', 'target_horizon'):
        if (current['layers']['full6'] or {}).get(key) != (saved['layers']['full6'] or {}).get(key):
            raise ValueError(f'Saved control pipeline solver contract mismatch: {key}')


def pipeline_snapshot(base, rl_config=None, *, action_mode=None, adapter=None):
    """Describe actual settings and compiled actuation, not intended defaults."""
    from .control import scaled_full6_profile
    from .table_execution_guard import GuardConfig
    name = base.config.control_pipeline or base.config.controller_profile
    preset = pipeline_defaults(name)
    env = {key: _plain(getattr(base.config, key)) for key in ENV_FIELDS}
    guard = getattr(base, '_table_execution_guard', None)
    table_parameters = asdict(guard.config) if guard is not None else dict(base.config.table_execution_guard_parameters)
    env['table_execution_guard_parameters'] = table_parameters
    rl = ({key: _plain(getattr(rl_config, key)) for key in RL_FIELDS
           if hasattr(rl_config, key)} if rl_config is not None else {})
    overrides = {}
    from dataclasses import fields, MISSING
    # Parameters not specialized by the named preset still belong to the
    # contract. Robot-specific joint capabilities are resolved by EnvConfig.
    from .environment import EnvConfig
    baseline = EnvConfig(robot=base.robot, controller_profile=env['controller_profile'])
    expected_env = {key: _plain(getattr(baseline, key)) for key in ENV_FIELDS}
    expected_env.update(preset['env'])
    expected_rl = {}
    if rl_config is not None:
        expected_rl = {f.name: _plain(f.default) for f in fields(rl_config)
                       if f.name in RL_FIELDS and f.default is not MISSING}
        expected_rl.update(preset['rl'])
    for group, actual, expected_values in (('env', env, expected_env), ('rl', rl, expected_rl)):
        for key, expected in expected_values.items():
            if key in actual and actual[key] != expected:
                # Panda's actuation is native regardless of the NERO selector.
                if key == 'nero_pd_gain_profile' and base.robot != 'nero':
                    continue
                overrides[f'{group}.{key}'] = dict(default=expected, effective=actual[key])
    ids = base.arm_actuator_ids
    if action_mode is not None:
        expected_mode = 'task_space' if name == 'legacy' else 'task_space_vertical_down'
        if action_mode != expected_mode:
            overrides['input.action_mode'] = dict(default=expected_mode, effective=action_mode)
        filter_actual = (adapter or {}).get('table_finger_collision_filter_enabled')
        if filter_actual is not None and filter_actual != (name == 'legacy'):
            overrides['adapter.table_finger_collision_filter_enabled'] = dict(
                default=name == 'legacy', effective=filter_actual)
    else:
        kind = getattr(base, '_control_input_adapter', 'joint_targets')
        actual_adapter = _plain(adapter or getattr(base, '_control_adapter_config', {}))
        expected_adapter = None
        if kind == 'scripted_absolute_pose':
            from ..policies.scripted import PolicyConfig
            expected_adapter = _plain(PolicyConfig())
            expected_adapter['tangent_yaw_control_mode'] = (
                'weighted' if base.robot == 'nero' and env['controller_profile'] != 'legacy' else 'full6')
        elif kind == 'dynamicvla_pose':
            from ..dynamicvla.adapter import DynamicVLAAdapterConfig
            expected_adapter = _plain(DynamicVLAAdapterConfig())
        if expected_adapter is not None:
            for key, expected in expected_adapter.items():
                if actual_adapter.get(key) != expected:
                    overrides['adapter.'+key] = dict(default=expected, effective=actual_adapter.get(key))
    if base.robot == 'nero' and env['controller_profile'] != 'legacy':
        from .environment import NERO_REFERENCE_KP, NERO_REFERENCE_KD, NERO_AMPLIFIED_KP, NERO_AMPLIFIED_KD
        kp, kd = ((NERO_REFERENCE_KP, NERO_REFERENCE_KD) if name == DEFAULT_CONTROL_PIPELINE
                  else (NERO_AMPLIFIED_KP, NERO_AMPLIFIED_KD))
        for key, expected, actual in (
                ('kp', list(kp), base.model.actuator_gainprm[ids, 0].tolist()),
                ('kd', list(kd), (-base.model.actuator_biasprm[ids, 2]).tolist())):
            if expected != actual:
                overrides['actuation.'+key] = dict(default=expected, effective=actual)
    else:
        native = getattr(base, '_pipeline_native_actuation', {})
        for key, actual in (
                ('kp', base.model.actuator_gainprm[ids, 0].tolist()),
                ('kd', (-base.model.actuator_biasprm[ids, 2]).tolist())):
            if key in native and native[key] != actual:
                overrides['actuation.'+key] = dict(default=native[key], effective=actual)
    native = getattr(base, '_pipeline_native_actuation', {})
    force = base.model.actuator_forcerange[ids].tolist()
    if 'actuator_force_limits' in native and native['actuator_force_limits'] != force:
        overrides['actuation.force_limits'] = dict(default=native['actuator_force_limits'], effective=force)
    layers = dict(
        strategy_input=action_mode or getattr(base, '_control_input_adapter', 'joint_targets'),
        adapter=_plain(adapter or getattr(base, '_control_adapter_config', {})),
        full6=_plain(scaled_full6_profile(base.config.arm_velocity_limit_scale))
            if base.config.controller_profile != 'legacy' else None,
        fourth='checked_ik_or_common_limiter' if base.config.controller_profile == DEFAULT_CONTROL_PIPELINE else 'common_limiter',
        fifth='continuous' if base._uses_continuous_execution_reference() else 'historical',
        numerical_recovery='finite_soft_ik_backup_and_continuous_braking_v1',
        table_geometry='flange/hand/fingers; existing model-specific coverage',
        table_parameters=table_parameters,
        physics_dt=float(base.model.opt.timestep),
        control_dt=float(base.model.opt.timestep*base.config.frame_skip),
        gravity_feedforward=base._gravity_ff_enabled,
        kp=base.model.actuator_gainprm[ids, 0].tolist(),
        kd=(-base.model.actuator_biasprm[ids, 2]).tolist(),
        actuator_force_limits=base.model.actuator_forcerange[ids].tolist(),
        joint_ranges=base.model.jnt_range[base.arm_joint_ids].tolist(),
        pd_semantics='position PD + gravity feedforward + original torque saturation',
    )
    payload = dict(schema=SCHEMA, name='custom' if overrides else name,
        base_pipeline=name, robot=base.robot, env=env, rl=rl,
        overrides=overrides, layers=layers)
    payload['sha256'] = configuration_hash(payload)
    return payload
