"""Restore the environment surrounding a resumed PPO reward/action contract."""
import hashlib
import json
from pathlib import Path

import numpy as np

from .target_defaults import checkpoint_configuration


FIELDS = (
    'episode_seconds', 'disturbance', 'seed', 'observation_mode',
    'workspace_start_protocol', 'workspace_entry_seconds', 'workspace_reset_attempts',
    'workspace_curriculum', 'ordered_ability_curriculum', 'range_motion_curriculum',
    'replay_seed_fallback', 'eval_seed', 'eval_seed_pool_size', 'eval_episodes',
    'eval_confirmation_episodes', 'curriculum_stage_steps', 'curriculum_update_steps',
    'curriculum_required_evals', 'curriculum_aligned_pinch_rate',
    'curriculum_secured_rate', 'curriculum_success_rate',
    'curriculum_stage1_static_replay', 'curriculum_stage2_static_replay',
    'curriculum_stage2_component_replay',
)
ALIASES = {'geometric_safety_enabled': 'geometric_safety',
           'contact_read_cache_enabled': 'contact_read_cache'}
POINTCLOUD = dict(point_count='points', width='width', height='height',
    camera_update_steps='update_steps', sensor_delay_steps='delay_steps',
    voxel_size_m='voxel_size', render_mode='render_mode')
TRAIN_CHOICES = {'--training-scenarios', '--training-distribution', '--workspace-scene-family'}
EVAL_CHOICES = {'--eval-scenarios', '--eval-distribution'}


def _explicit(supplied, name):
    option = name.replace('_', '-')
    return '--' + option in supplied or '--no-' + option in supplied


def _scenes(names, weights=None):
    if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
        raise ValueError('Saved scenario names must be a nonempty list of names')
    if weights is None:
        return ','.join(names)
    probabilities = np.asarray(weights, dtype=float)
    if (probabilities.shape != (len(names),) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0) or probabilities.sum() <= 0):
        raise ValueError('Invalid saved training scenario weights')
    return ','.join(f'{name}:{float(weight)!r}' for name, weight in zip(names, probabilities))


def pointcloud_parameters(args):
    values = dict(getattr(args, '_resume_environment_config', {}).get('pointcloud') or {})
    values.update({key: getattr(args, 'pointcloud_' + suffix) for key, suffix in POINTCLOUD.items()})
    return values


def configure_resume_environment(args, argv):
    if args.resume is None:
        return
    saved = checkpoint_configuration(args.resume)
    args._resume_environment_config = saved
    supplied = {item.split('=', 1)[0] for item in argv if item.startswith('--')}
    for key in (*FIELDS, *ALIASES):
        name = ALIASES.get(key, key)
        if key not in saved or _explicit(supplied, name):
            continue
        value = saved[key]
        if isinstance(getattr(args, name), bool) and not isinstance(value, bool):
            raise ValueError(f'Saved {key} must be a boolean')
        setattr(args, name, value)
    if '--no-rollout-ability-curriculum' in supplied and not _explicit(supplied, 'ordered_ability_curriculum'):
        args.ordered_ability_curriculum = False
    for key, suffix in POINTCLOUD.items():
        name = 'pointcloud_' + suffix
        if key in (saved.get('pointcloud') or {}) and not _explicit(supplied, name):
            setattr(args, name, saved['pointcloud'][key])

    if not supplied.intersection(TRAIN_CHOICES):
        args.workspace_scene_family = saved.get('workspace_scene_family')
        if 'training_distribution' in saved:
            args.training_distribution = saved['training_distribution']
        names = saved.get('training_scenario_names')
        if names is not None:
            encoded = _scenes(names, saved.get('training_scenario_weights'))
            if args.workspace_scene_family is None:
                args.training_scenarios = encoded
            else:
                from .workspace import WORKSPACE_SCENE_FAMILIES
                if tuple(names) != tuple(WORKSPACE_SCENE_FAMILIES[args.workspace_scene_family]):
                    raise ValueError('Saved scene family disagrees with training scenario names')
                args._resume_family_weights = saved.get('training_scenario_weights')
    # A new training selector also selects its default evaluation population,
    # as it does for a fresh run. A separately supplied eval selector wins.
    if not supplied.intersection(TRAIN_CHOICES | EVAL_CHOICES):
        if 'eval_distribution' in saved:
            args.eval_distribution = saved['eval_distribution']
        if saved.get('eval_scenario_names') is not None:
            args.eval_scenarios = _scenes(saved['eval_scenario_names'])

    for name in ('replay_bank_dir', 'eval_replay_bank_dir'):
        if not _explicit(supplied, name) and saved.get(name):
            setattr(args, name, Path(saved[name]))
        path = getattr(args, name)
        frequency = args.eval_freq if args.eval_freq is not None else saved.get('eval_freq', 100_000)
        needed = name == 'replay_bank_dir' or frequency > 0
        if path is not None and needed and not path.is_dir():
            raise ValueError(f'{name} unavailable: {path}; supply --{name.replace("_", "-")} with the original bank')

    workspace = saved.get('target_workspace')
    if workspace and not _explicit(supplied, 'target_workspace'):
        path = Path(workspace['path'])
        digest = workspace.get('sha256')
        if digest and (not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest):
            from ..env.workspace_geometry import BUILTIN_WORKSPACE_DIR
            matches = [p for p in BUILTIN_WORKSPACE_DIR.glob('*.npz')
                       if hashlib.sha256(p.read_bytes()).hexdigest() == digest]
            if not matches:
                raise ValueError('Saved target workspace unavailable; supply --target-workspace with the original NPZ')
            path = matches[0]
        if not path.is_file():
            raise ValueError('Saved target workspace unavailable; supply --target-workspace with the original NPZ')
        args.target_workspace = path
        if not _explicit(supplied, 'workspace_mask_key'):
            args.workspace_mask_key = workspace.get('mask_key', 'interior')


def finish_resume_environment(args):
    if args.resume is None:
        return None
    if getattr(args, '_resume_family_weights', None) is not None:
        args.training_scenario_weights = args._resume_family_weights
    saved = args._resume_environment_config
    effective = {key: getattr(args, ALIASES.get(key, key)) for key in (*FIELDS, *ALIASES)}
    for name in ('workspace_scene_family', 'training_distribution', 'training_scenario_names',
                 'training_scenario_weights', 'eval_distribution', 'eval_scenario_names'):
        effective[name] = getattr(args, name)
    for name in ('replay_bank_dir', 'eval_replay_bank_dir'):
        path = getattr(args, name)
        effective[name] = str(path.resolve()) if path else None
    from .workspace import WorkspaceMask
    effective['target_workspace'] = (WorkspaceMask(args.target_workspace, args.workspace_mask_key).manifest()
                                     if args.target_workspace else None)
    from dataclasses import asdict
    from .pointcloud import PointCloudObservationConfig
    effective['pointcloud'] = (json.loads(json.dumps(asdict(PointCloudObservationConfig(**pointcloud_parameters(args)))))
                              if args.observation_mode == 'pointcloud' else None)
    return dict(version='resume_environment_v1',
        missing_fields=sorted(set(effective) - set(saved)), effective=effective,
        changes={key: dict(saved=saved[key], effective=value)
                 for key, value in effective.items() if key in saved and saved[key] != value})
