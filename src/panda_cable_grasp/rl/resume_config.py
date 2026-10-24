"""Restore saved RL parameters before training defaults and CLI validation."""
from dataclasses import asdict, fields
import json
from pathlib import Path

from .environment import RLConfig
from .target_defaults import checkpoint_configuration


# Most RL fields use the same name in argparse. These switches use a different
# name or polarity; argparse defaults must never override a saved value.
ARGUMENTS = {
    'lift_only_mode_enabled': ('lift_only_mode', False),
    'ik_acceleration_constraints_enabled': ('ik_acceleration_constraints', False),
    'arm_acceleration_limits_enabled': ('arm_acceleration_limits', False),
    'arm_velocity_limits_enabled': ('arm_velocity_limits', False),
    'singularity_avoidance_enabled': ('disable_singularity_avoidance', True),
    'height_band_reward_enabled': ('disable_height_band_reward', True),
    'safety_reward_enabled': ('enable_safety_penalties', False),
}


def restored_action_values(values):
    """Missing action fields in historical manifests retain their old contract."""
    result = dict(values)
    result.setdefault('translation_delta_scale', .010)
    result.setdefault('yaw_delta_scale', .020)
    result.setdefault('yaw_control_mode', 'accumulated_target')
    return result


def restored_ik_acceleration_values(values):
    """Old enabled checkpoints used hard IK bounds; missing switches were off."""
    result = dict(values)
    result.setdefault('ik_acceleration_constraints_enabled', False)
    result.setdefault('ik_acceleration_constraint_mode', 'hard')
    result.setdefault('ik_acceleration_soft_weight', 1.0)
    return result


def read_rl_values(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    values = data.get('rl_config', data)
    validate_rl_values(values)
    return values


def validate_rl_values(values):
    if not isinstance(values, dict):
        raise ValueError('Saved RLConfig must be a JSON object')
    unknown = set(values) - {field.name for field in fields(RLConfig)}
    if unknown:
        raise ValueError(f'Unknown RLConfig fields: {sorted(unknown)}')


def explicit_rl_overrides(args):
    supplied = getattr(args, '_explicit_options', set())
    result = {}
    for field in fields(RLConfig):
        argument, invert = ARGUMENTS.get(field.name, (field.name, False))
        option = '--' + argument.replace('_', '-')
        if option in supplied or '--no-' + argument.replace('_', '-') in supplied:
            value = getattr(args, argument)
            result[field.name] = not value if invert else value
    return result


def configure_resume_rl_config(args, argv):
    args._explicit_options = {item.split('=', 1)[0] for item in argv if item.startswith('--')}
    if args.resume is None:
        return
    saved = checkpoint_configuration(args.resume)
    original = saved.get('rl_config', {})
    validate_rl_values(original)
    values = dict(original)
    if args.rl_config_file is not None:
        values.update(read_rl_values(args.rl_config_file))
    # Preserve the legacy missing-profile fallback in the normal default
    # resolver. Metadata from older manifests may live outside RLConfig.
    for name in ('target_node_task', 'target_reward_profile', 'ordinary_reward_profile'):
        if name not in values and name in saved:
            values[name] = saved[name]
    args._resume_rl_config = values
    args._checkpoint_rl_config = dict(original)
    explicit = explicit_rl_overrides(args)
    for name, value in values.items():
        argument, invert = ARGUMENTS.get(name, (name, False))
        if name not in explicit and hasattr(args, argument):
            setattr(args, argument, not value if invert else value)


def resolution_record(args, resolved):
    if args.resume is None:
        return None
    effective = asdict(resolved)
    original = args._checkpoint_rl_config
    return dict(
        version='resume_rl_config_v1', checkpoint=str(args.resume.resolve()),
        reference_file=str(args.rl_config_file.resolve()) if args.rl_config_file else None,
        precedence='explicit CLI > reference RLConfig > checkpoint RLConfig > defaults for missing fields',
        missing_fields=sorted(set(effective) - set(args._resume_rl_config)),
        explicit_overrides=explicit_rl_overrides(args),
        changes={key: dict(saved=value, effective=effective[key])
                 for key, value in original.items() if value != effective[key]},
    )
