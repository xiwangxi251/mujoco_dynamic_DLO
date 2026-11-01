"""Enhanced7 ordinary-reward adaptation to an immutable material target."""
from collections import deque
from copy import deepcopy
import json
from pathlib import Path
import time
import zipfile

import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .target_node import TargetNodeTask
from .ordered_curriculum import structure_for_family
from .adaptive_scene_sampling import POLICY, adaptive_scene_weight_target, cap_scene_weight_changes
from ..scenarios.registry import get_scenario, MotionType

PROFILE = 'session_target_e7_v1'
VERSION = 'target_e7_short_adaptation_v1'
PROTOCOL = dict(version=VERSION, success='ordinary lift geometry AND confirmed target +/-2 for 0.8s',
    target_sampling='static initial XY sector uniform; dynamic all material uniform',
    hidden_reset_steps=0, minimum_static_steps=200_000, minimum_dynamic_steps=500_000,
    static_gate=dict(episodes=100, success=.4, loaded=.5, secured=.4),
    dynamic_gate=dict(episodes=50, success=.3, loaded=.4, secured=.3),
    terminal_sampling=POLICY, independent_evaluation=False)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    temporary.replace(path)


class Enhanced7Target(TargetNodeTask):
    def __init__(self, wrapper, seed):
        super().__init__(wrapper, seed)
        if wrapper._action_workspace is None:
            raise ValueError('E7 target adaptation requires the ordinary action workspace')

    def inside_xy(self):
        workspace = self.wrapper._action_workspace
        xy = self.base.data.xpos[self.base.cable_ids, :2] - workspace.center
        radius, angle = np.linalg.norm(xy, axis=1), np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
        cells = workspace.cells
        # Material nodes lie near the table; TCP Z bounds are not node bounds.
        return np.any((radius[:, None] >= cells[:, 0]-1e-10)
            & (radius[:, None] <= cells[:, 1]+1e-10)
            & (angle[:, None] >= cells[:, 2]-1e-10)
            & (angle[:, None] <= cells[:, 3]+1e-10), axis=1)

    def reset(self, seed, options):
        inside = self.inside_xy()
        static = get_scenario(self.base.config.scenario_name).motion_type is MotionType.STATIC
        self.candidates = np.flatnonzero(inside) if static else np.arange(len(inside))
        if not len(self.candidates):
            raise ValueError('No initial static XY target; no seed replacement or pre-simulation allowed')
        fixed = (options or {}).get('goal_node_index', self.fixed_index)
        if fixed is not None and (isinstance(fixed, bool) or not isinstance(fixed, (int, np.integer))
                                  or fixed not in self.candidates):
            raise ValueError('Explicit target is outside the declared material population')
        if seed is not None:
            self.rng = np.random.default_rng(int(seed) ^ 0x607A19)
        index = int(self.rng.choice(self.candidates)) if fixed is None else int(fixed)
        super().reset(seed, dict(options or {}, goal_node_index=index))
        self.ever_inside = bool(inside[index])
        self.first_entry = 0. if self.ever_inside else None
        self.target_ever_pinched = False
        self.any_qualified_hold = 0.
        self.any_qualified_success = False

    def material_holding(self):
        state = self.base.grasp_state
        return bool(state is not None and self.base.grasp_confirmed
            and np.linalg.norm(self.base.data.xpos[state.body_id]
                               - self.wrapper._grasp_center_position()) <= self.base.config.max_pad_distance)

    def reward_holding(self):
        return self.material_holding() and self.matches()

    def qualify(self, physical_qualification):
        super().qualify(physical_qualification)
        dt = float(self.base.model.opt.timestep)
        holding = self.material_holding()
        self.any_qualified_hold = self.any_qualified_hold + dt if physical_qualification and holding else 0.
        self.any_qualified_success |= self.any_qualified_hold + 1e-12 >= self.base.config.success_hold_seconds
        self.target_ever_pinched |= bool(holding and self.matches())
        return bool(physical_qualification and holding and self.matches())

    def finish_reward(self, components, status):
        pinched = bool(status['pinch_confirmed'])
        wrong = pinched and not self.matches()
        self.wrong_count += int(wrong and not self.previous_wrong)
        self.previous_wrong = wrong
        self.previous_match = pinched and self.matches()
        self.previous_secured = bool(status['secured_grasp']) and self.matches()
        self.was_pinched = pinched
        # No new wrong-target event reward or penalty.
        components['reward_wrong_target_grasp'] = 0.

    def info(self):
        inside = bool(self.inside_xy()[self.index])
        if inside and not self.ever_inside:
            self.first_entry = float(self.base.data.time)
        self.ever_inside |= inside
        return dict(super().info(), target_sampling_protocol=PROTOCOL['target_sampling'],
            target_candidate_indices=self.candidates.tolist(), target_candidate_count=len(self.candidates),
            target_goal_ever_inside=self.ever_inside, target_goal_first_entry_seconds=self.first_entry,
            target_ever_pinched=self.target_ever_pinched, any_qualified_success=self.any_qualified_success,
            workspace_prefix_seconds=0., workspace_reset_attempts=1, workspace_reset_rejections=0,
            target_reward_accounting_version='ordinary_e7_target_qualified_v1')


def curriculum_layout(family, phase, weights=None):
    groups, _ = structure_for_family(family)
    scenes = tuple(n for group in groups for n in group)
    static = tuple(n for n in scenes if get_scenario(n).motion_type is MotionType.STATIC)
    if phase == 0:
        mix = {static[0]: .8, static[1]: .2}
    elif phase == 1:
        mix = {n: .2 if n in static else .6/(len(scenes)-len(static)) for n in scenes}
    else:
        mix = dict(weights) if weights else {n: .3 if n in (groups[1][0], groups[3][0]) else .08 for n in scenes}
    difficulty = {n: 0. if n in static else 1. for n in mix}
    return mix, difficulty


def saved_state(checkpoint):
    if checkpoint is None:
        return None
    with zipfile.ZipFile(checkpoint) as archive:
        state = json.loads(archive.read('data')).get('target_adaptation_state')
    if not state or state.get('version') != VERSION:
        raise ValueError('E7 target resume requires compatible short-curriculum state')
    return state


def configure_initial(env, checkpoint, family):
    state = saved_state(checkpoint)
    mix, difficulty = curriculum_layout(family, state['phase'] if state else 0,
                                       state.get('weights') if state else None)
    env.set_rollout_curriculum(state['phase'] if state else 0, tuple(mix), tuple(mix.values()), difficulty)


class TargetAdaptationCurriculum(BaseCallback):
    def __init__(self, output, family):
        super().__init__()
        self.output, self.family = Path(output), family

    def _apply(self):
        mix, difficulty = curriculum_layout(self.family, self.phase, self.weights)
        self.weights = mix
        self.training_env.env_method('set_rollout_curriculum', self.phase, tuple(mix), tuple(mix.values()), difficulty)
        self.model.ordinary_evaluation_phase = self.phase
        self.model.ordinary_evaluation_scenarios = tuple(mix)
        self.model.ordinary_evaluation_difficulty = 0. if self.phase == 0 else 1.

    def _on_training_start(self):
        state = getattr(self.model, 'target_adaptation_state', None)
        if state and (state.get('version') != VERSION or state['family'] != self.family):
            raise ValueError('Incompatible target curriculum state')
        state = state or {}
        self.phase = int(state.get('phase', 0))
        self.phase_started = int(state.get('phase_started', self.num_timesteps))
        self.weights = state.get('weights')
        self.rates = state.get('rates', {})
        self.next_update = int(state.get('next_update', self.num_timesteps + 500_000))
        self.queues = {n: deque(rows, maxlen=100) for n, rows in state.get('queues', {}).items()}
        self.accumulators = [{} for _ in range(self.training_env.num_envs)]
        self.output.mkdir(parents=True, exist_ok=True)
        self.file = (self.output/'target_episodes.jsonl').open('a', encoding='utf-8')
        self._apply()
        self._save()

    def _save(self):
        state = dict(version=VERSION, family=self.family, phase=self.phase,
            phase_started=self.phase_started, weights=self.weights, rates=self.rates,
            next_update=self.next_update, queues={n: list(q) for n, q in self.queues.items()})
        self.model.target_adaptation_state = deepcopy(state)
        atomic_json(self.output/'target_curriculum_status.json', dict(state,
            timesteps=self.num_timesteps, updated_at=time.time(), protocol=PROTOCOL))

    def _on_step(self):
        workers = self.locals.get('worker_indices', range(len(self.locals['infos'])))
        for i, done, info in zip(workers, self.locals['dones'], self.locals['infos'], strict=True):
            i = int(i)
            acc = self.accumulators[i]
            for key, value in info.items():
                if key.startswith('reward_') and isinstance(value, (float, int)):
                    acc[key] = acc.get(key, 0.) + float(value)
            if not done:
                continue
            name = info['scenario_name']
            row = dict(success=int(bool(info['success'])), loaded=int(bool(info['loaded_lift'])),
                       secured=int(bool(info['ever_grasped'])))
            if int(info.get('rollout_episode_phase', -1)) == self.phase:
                self.queues.setdefault(name, deque(maxlen=100)).append(row)
            fields = ('scenario_name', 'goal_node_index', 'goal_node_error', 'success', 'loaded_lift',
                'ever_grasped', 'target_ever_pinched', 'any_node_success', 'any_qualified_success',
                'wrong_target_grasp_count', 'target_candidate_count', 'target_goal_ever_inside',
                'target_goal_first_entry_seconds', 'rollout_episode_phase')
            record = dict(timesteps=self.num_timesteps, worker_index=i, seed=info.get('episode_seed'),
                **{k: info.get(k) for k in fields}, reward_sums=acc, episode=info.get('episode'))
            self.file.write(json.dumps(record, default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist())+'\n')
            self.accumulators[i] = {}
        self.file.flush()
        # Persist in the model each step so sample checkpoints have matching course state.
        self.model.target_adaptation_state = dict(version=VERSION, family=self.family, phase=self.phase,
            phase_started=self.phase_started, weights=deepcopy(self.weights), rates=deepcopy(self.rates),
            next_update=self.next_update, queues={n: list(q) for n, q in self.queues.items()})
        return True

    def _on_rollout_end(self):
        if self.phase < 2:
            gate = PROTOCOL['static_gate' if self.phase == 0 else 'dynamic_gate']
            minimum = PROTOCOL['minimum_static_steps' if self.phase == 0 else 'minimum_dynamic_steps']
            passed = self.num_timesteps-self.phase_started >= minimum
            for name in self.weights:
                rows = list(self.queues.get(name, []))[-gate['episodes']:]
                passed &= len(rows) == gate['episodes'] and all(
                    sum(r[key] for r in rows)/len(rows) >= gate[key] for key in ('success', 'loaded', 'secured'))
            if passed:
                self.phase += 1
                self.phase_started = self.num_timesteps
                self.weights, self.queues = None, {}
                self.next_update = self.num_timesteps + POLICY['update_every_timesteps']
                self._apply()
                with (self.output/'target_course_transitions.jsonl').open('a') as stream:
                    stream.write(json.dumps(dict(timesteps=self.num_timesteps, phase=self.phase))+'\n')
        elif self.num_timesteps >= self.next_update:
            before = dict(self.weights)
            counts = {}
            for name in self.weights:
                rows = list(self.queues.get(name, []))[-100:]
                counts[name] = len(rows)
                previous = self.rates.get(name, .5)
                self.rates[name] = .25*sum(r['success'] for r in rows)/len(rows)+.75*previous if rows else previous
            desired = adaptive_scene_weight_target(tuple(self.weights), self.rates)
            self.weights = cap_scene_weight_changes(self.weights, desired, POLICY['max_weight_delta'])
            self.next_update = self.num_timesteps + POLICY['update_every_timesteps']
            self._apply()
            with (self.output/'rollout_mix_updates.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(timesteps=self.num_timesteps, before=before, after=self.weights,
                    success_rates=self.rates, sample_counts=counts))+'\n')
        self._save()

    def _on_training_end(self):
        self._save()
        self.file.close()
