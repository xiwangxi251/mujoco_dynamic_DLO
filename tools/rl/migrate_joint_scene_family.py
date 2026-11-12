"""Migrate a joint PPO checkpoint's scene sampling state to a registered family."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from panda_cable_grasp.scenarios.registry import SCENARIO_FAMILIES


def migrate_checkpoint(state, scene_family, additional_steps=0):
    source_family = state.get('scene_family') or 'cable_x075_fixed080_collision_v1'
    old_names = tuple(state.get('scene_names', state['recent']))
    source_names = SCENARIO_FAMILIES[source_family]
    if len(old_names) != len(set(old_names)) or set(old_names) != set(source_names):
        raise ValueError('Checkpoint scene names do not match the source family')
    mapping = dict(zip(source_names, SCENARIO_FAMILIES[scene_family], strict=True))
    new_names = tuple(mapping[name] for name in old_names)
    old_weights = np.asarray(state['weights'], dtype=float)
    if (old_weights.shape != (len(old_names),)
            or not np.isfinite(old_weights).all() or np.any(old_weights < 0)
            or not np.isclose(old_weights.sum(), 1.)):
        raise ValueError('Invalid checkpoint scene weights')
    if set(state['rates']) != set(old_names) or set(state['recent']) != set(old_names):
        raise ValueError('Checkpoint sampling statistics have inconsistent scene names')
    if additional_steps < 0:
        raise ValueError('Additional steps must be nonnegative')

    previous_weights = dict(zip(old_names, old_weights))
    added = [name for name in new_names if name not in previous_weights]
    retained = [name for name in new_names if name in previous_weights]
    remaining = max(0., 1. - sum(previous_weights[name] for name in retained))
    new_weights = np.array([
        previous_weights[name] if name in previous_weights else remaining / len(added)
        for name in new_names
    ])
    if not np.isclose(new_weights.sum(), 1.):
        raise ValueError('Migrated scene weights do not sum to one')
    migrated = dict(state)
    migrated.update(
        scene_family=scene_family, scene_names=list(new_names), weights=new_weights,
        rates={name: state['rates'].get(name, .5) for name in new_names},
        recent={name: list(state['recent'].get(name, [])) for name in new_names},
        config=dict(state['config']),
        scene_family_migration=dict(
            source_family=source_family, target_family=scene_family,
            retained=retained, added=added,
            removed=[name for name in old_names if name not in new_names],
        ),
    )
    if additional_steps:
        migrated['config']['steps'] = int(state['steps']) + additional_steps
    return migrated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--scene-family', required=True, choices=tuple(SCENARIO_FAMILIES))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--additional-steps', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output checkpoint already exists')
    import torch
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    migrated = migrate_checkpoint(state, args.scene_family, args.additional_steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp')
    torch.save(migrated, temporary)
    temporary.replace(args.output)
    print(json.dumps(dict(output=str(args.output), scene_names=migrated['scene_names'],
                          weights=migrated['weights'].tolist(),
                          completed_steps=migrated['steps'], total_steps=migrated['config']['steps'])))


if __name__ == '__main__':
    main()
