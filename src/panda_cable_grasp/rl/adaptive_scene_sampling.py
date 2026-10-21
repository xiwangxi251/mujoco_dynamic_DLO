"""Success-based terminal scene sampling, ported from static-position recovery."""
from copy import deepcopy
import math


POLICY = dict(version='adaptive_scene_success_v1',
    update_every_timesteps=500_000, recent_success_episodes=100,
    success_ema_alpha=.25, min_scene_probability=.08,
    max_scene_probability=.30, difficulty_exponent=1.5,
    max_weight_delta=.03,
    allocation='minima first; remaining probability proportional to (1-smoothed_success)^exponent',
    batch_scope='hold one scene mix for each complete PPO rollout')


def adaptive_scene_weight_target(scene_names, smoothed_success_rates, policy=POLICY):
    """Allocate the non-floor probability to scenes in proportion to difficulty."""
    names = tuple(scene_names)
    floor = float(policy['min_scene_probability'])
    ceiling = float(policy['max_scene_probability'])
    exponent = float(policy['difficulty_exponent'])
    if not names or len(names)*floor > 1.0 or len(names)*ceiling < 1.0:
        raise ValueError('Scene probability bounds cannot form a distribution')
    scores = {n: max(0.0, 1.0-min(1.0, max(0.0, float(smoothed_success_rates[n]))))**exponent
              for n in names}
    weights = {n: floor for n in names}
    remaining = 1.0-floor*len(names)
    active = list(names)
    while active and remaining > 1e-12:
        score_total = sum(scores[n] for n in active)
        shares = ({n: remaining/len(active) for n in active} if score_total <= 1e-12 else
                  {n: remaining*scores[n]/score_total for n in active})
        capped = [n for n in active if weights[n]+shares[n] > ceiling+1e-12]
        if not capped:
            for n in active:
                weights[n] += shares[n]
            break
        for n in capped:
            remaining -= ceiling-weights[n]
            weights[n] = ceiling
            active.remove(n)
    return weights


def cap_scene_weight_changes(current, target, maximum_delta):
    """Move toward the target along a line that preserves the probability sum."""
    names = tuple(current)
    if set(names) != set(target):
        raise ValueError('Current and target scene mixes must contain the same scenes')
    largest = max((abs(float(target[n])-float(current[n])) for n in names), default=0.0)
    fraction = min(1.0, float(maximum_delta)/largest) if largest > 0 else 1.0
    return {n: float(current[n])+fraction*(float(target[n])-float(current[n])) for n in names}


def sampling_state(scene_names, initial_mix, start_timesteps, saved=None, policy=POLICY):
    """Restore exact sampler timing/weights, rejecting corrupt saved state."""
    scenes = tuple(scene_names)
    start_timesteps = int(start_timesteps)
    if saved is None:
        saved = dict(version=policy['version'], phase_start_timesteps=start_timesteps,
            next_update_timesteps=start_timesteps+int(policy['update_every_timesteps']), update_count=0,
            weights=dict(initial_mix), smoothed_success_rates={n: .5 for n in scenes},
            recent_success_rates={n: .5 for n in scenes}, last_sample_counts={n: 0 for n in scenes},
            last_update_timesteps=None)
    state = deepcopy(saved)
    if state.get('version') != policy['version']:
        raise ValueError('Incompatible terminal sampling version')
    weights = state.get('weights', {})
    if (set(weights) != set(scenes)
            or any(not math.isfinite(float(weights[n]))
                   or not policy['min_scene_probability']-1e-9 <= float(weights[n]) <= policy['max_scene_probability']+1e-9
                   for n in scenes)
            or abs(sum(float(v) for v in weights.values())-1.0) > 1e-6):
        raise ValueError('Invalid terminal sampling weights')
    for field in ('smoothed_success_rates', 'recent_success_rates'):
        values = state.get(field, {})
        if set(values) != set(scenes) or any(not math.isfinite(float(values[n]))
                                            or not 0 <= float(values[n]) <= 1 for n in scenes):
            raise ValueError('Invalid terminal sampling success rates')
    if (int(state.get('phase_start_timesteps', -1)) < 0
            or int(state.get('next_update_timesteps', -1)) <= int(state['phase_start_timesteps'])
            or int(state.get('update_count', -1)) < 0):
        raise ValueError('Invalid terminal sampling schedule')
    return state
