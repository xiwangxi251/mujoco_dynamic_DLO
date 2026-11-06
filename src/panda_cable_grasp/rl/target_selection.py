"""Opt-in target selection experiment; physical success and dynamics unchanged."""
from collections import deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time
import zipfile

import gymnasium as gym
import mujoco
import numpy as np
from stable_baselines3.common.callbacks import BaseCallback

from .target_e7 import Enhanced7Target, atomic_json, curriculum_layout
from .adaptive_scene_sampling import POLICY, adaptive_scene_weight_target, cap_scene_weight_changes

VERSION = 'target_selection_course_v2'
PROTOCOL = dict(version=VERSION, success='unchanged target +/-2 and original geometry for 0.8s',
    phases=['static_selection', 'static_lift', 'seven_scene_lift', 'adaptive_scenes'],
    minimum_samples=[100_000, 200_000, 500_000], window=100,
    gates=[dict(reach=.7, capture=.6, first_correct=.6),
           dict(success=.4, loaded=.5, secured=.4, first_correct=.6),
           dict(success=.3, loaded=.4, secured=.3, first_correct=.5)],
    paired_training='three targets sampled uniformly without replacement per identical bank seed and scene',
    target_population='static initial XY sector; dynamic all material; episode identity fixed',
    reward=dict(wrong_event=-1., wrong_event_episode_cap=4., wrong_hold_per_second=-.1,
        wrong_hold_episode_cap=1., voluntary_wrong_release_once=.5,
        first_target_capture_once=2., capture_seconds=.1,
        phase0_reach_alignment_scale=2., phase0_lift_hold_scale=.25,
        wrong_holding_reach_alignment=0.),
    evaluation='paired fixed states and targets; report first capture and full task separately',
    terminal_sampling=POLICY)

WIDE_VERSION = 'target_selection_wide_v1'
WIDE_PROTOCOL = deepcopy(PROTOCOL)
WIDE_PROTOCOL.update(version=WIDE_VERSION, reward=dict(
    position_quality='max(-1, 3*(1-max(abs(actual-goal)-2,0)/20))',
    settlement='first confirmed holding quality plus positive best-quality improvements; episode net <=3',
    wrong_event=0., wrong_hold_per_second=0., voluntary_wrong_release_once=0.,
    first_target_capture_once=2., capture_seconds=.1, phase0_reach_alignment_scale=2.,
    phase0_lift_hold_scale=.25, wrong_holding_reach_alignment=0.))

PREGRASP_VERSION = 'target_selection_pregrasp_wide_v1'
PREGRASP_PROTOCOL = deepcopy(WIDE_PROTOCOL)
PREGRASP_PROTOCOL['version'] = PREGRASP_VERSION
PREGRASP_PROTOCOL['reward']['pregrasp_selection'] = dict(
    projection='nearest segment on entire current cable; fractional material index',
    quality='same wide grasp_quality curve; unit gain',
    settlement='positive historical-best quality increments from reset baseline; total <=4',
    eligibility='within existing capture_ready_distance, before first confirmed grasp only',
    reset='episode reset only; distance exit and release never reset ledger',
    existing_reach_alignment='unchanged; no extra Euclidean distance reward')


SIGNED_VERSION = 'target_selection_restored_wide_v1'
SELECTION_GAMMA = .995
SIGNED_PROTOCOL = deepcopy(PREGRASP_PROTOCOL)
SIGNED_PROTOCOL['version'] = SIGNED_VERSION
SIGNED_PROTOCOL['reward'].update(
    position_quality='max(-1, 3*(1-max(error-2,0)/20))',
    settlement='first confirmed quality then signed changes in latest quality; release preserves ledger; net [-1,3]',
    pregrasp_selection=dict(
        projection='nearest current cable segment, fractional material index; no new observation',
        potential='max(0,old_wide_q(error))*max(0,1-cable_distance/capture_ready_distance)',
        baseline='actual reset potential; far from cable is zero regardless of projected material index',
        settlement='F=0.995*Phi_next-Phi_previous, both signs; potential zero at first confirmed grasp or actual episode end',
        gamma=SELECTION_GAMMA, range=[0.,3.],
        terminal='original success or original timeout; no new termination and no rollout-boundary settlement',
        existing_reach_alignment='unchanged; no new Euclidean distance reward'))


def selection_version(wide=False, pregrasp=False, signed=False):
    return SIGNED_VERSION if signed else PREGRASP_VERSION if pregrasp else WIDE_VERSION if wide else VERSION


def selection_protocol(wide=False, pregrasp=False, signed=False):
    return SIGNED_PROTOCOL if signed else PREGRASP_PROTOCOL if pregrasp else WIDE_PROTOCOL if wide else PROTOCOL


def grasp_quality(error):
    return max(-1., 3.*(1.-max(float(error)-2.,0.)/20.))


def signed_grasp_quality(error):
    """Use the original wide curve; signed refers only to delta settlement."""
    return grasp_quality(error)


class SignedGraspQuality:
    """Latest valid grasp quality; worsening repays credit, release cannot farm it."""
    def __init__(self):
        self.current = self.best = None
        self.total = 0.

    def update(self, error):
        if error is None:
            return 0.
        quality = signed_grasp_quality(error)
        reward = quality-(self.current if self.current is not None else 0.)
        self.current = quality
        self.best = quality if self.best is None else max(self.best, quality)
        self.total += reward
        return reward


def selection_potential(error, distance, radius):
    return max(0., grasp_quality(error))*max(0., 1.-float(distance)/float(radius))


class DiscountedSelectionPotential:
    """Signed transition shaping with exact discounted terminal accounting."""
    def __init__(self, initial):
        self.baseline = self.current = self.best = float(initial)
        self.total = self.discounted_total = 0.
        self.closed = False
        self.steps = 0

    def update(self, potential, grasped=False, terminal=False):
        self.closed |= bool(grasped or terminal)
        following = 0. if self.closed else float(potential)
        reward = SELECTION_GAMMA*following-self.current
        self.discounted_total += SELECTION_GAMMA**self.steps*reward
        self.steps += 1
        self.total += reward
        self.current = following
        self.best = max(self.best, following)
        return reward


class BestGraspQuality:
    def __init__(self):
        self.best = None
        self.total = 0.

    def update(self, error):
        if error is None:
            return 0.
        quality = grasp_quality(error)
        reward = quality if self.best is None else max(0.,quality-self.best)
        self.best = quality if self.best is None else max(self.best,quality)
        self.total += reward
        return reward


def nearest_material(point, positions):
    """Read current geometry only, without modifying target, observation or actions."""
    positions = np.asarray(positions, dtype=float)
    starts, vectors = positions[:-1], np.diff(positions, axis=0)
    alpha = np.clip(np.sum((point-starts)*vectors, axis=1)
                    / np.maximum(np.sum(vectors*vectors, axis=1), 1e-12), 0., 1.)
    distances = np.linalg.norm(starts+alpha[:, None]*vectors-point, axis=1)
    chosen = int(np.argmin(distances))
    return chosen+float(alpha[chosen]), float(distances[chosen])


class PregraspQuality:
    """Bounded selection progress, permanently closed by the first real grasp."""
    def __init__(self, initial_error):
        self.baseline = self.best = grasp_quality(initial_error)
        self.total = 0.
        self.closed = False

    def update(self, error, eligible, grasped):
        self.closed |= bool(grasped)
        if self.closed or not eligible:
            return 0.
        quality = grasp_quality(error)
        reward = max(0., quality-self.best)
        self.best = max(self.best, quality)
        self.total += reward
        return reward


class SelectionTarget(Enhanced7Target):
    def __init__(self, wrapper, seed):
        self.pending_selection_phase = 0
        super().__init__(wrapper, seed)

    def reset(self, seed, options):
        super().reset(seed, options)
        self.selection_phase = self.pending_selection_phase
        self.capture_hold = self.capture_high_water = 0.
        self.first_capture_paid = self.wrong_release_paid = False
        self.wrong_event_debit = self.wrong_hold_debit = 0.
        self.was_wrong_holding = False
        self.reached = False
        self.quality_credit = BestGraspQuality()
        self.wide_reward = bool(getattr(self.wrapper.rl_config, "target_selection_wide_reward", False))
        self.pregrasp_reward = bool(getattr(self.wrapper.rl_config, "target_selection_pregrasp_reward", False))
        self.signed_reward = bool(getattr(self.wrapper.rl_config, "target_selection_signed_reward", False))
        if self.signed_reward:
            self.quality_credit = SignedGraspQuality()
        if self.pregrasp_reward:
            self._pregrasp_geometry()
            self.pregrasp_credit = (DiscountedSelectionPotential(self._selection_potential())
                if self.signed_reward else PregraspQuality(self.pregrasp_error))

    def _pregrasp_geometry(self):
        self.pregrasp_material_index, self.pregrasp_distance = nearest_material(
            self.wrapper._grasp_center_position(), self.base.data.xpos[self.base.cable_ids])
        self.pregrasp_error = abs(self.pregrasp_material_index-self.index)

    def _selection_potential(self):
        return selection_potential(self.pregrasp_error, self.pregrasp_distance,
                                   self.wrapper.rl_config.capture_ready_distance)

    def settle_selection_potential(self, terminal=False):
        return self.pregrasp_credit.update(self._selection_potential(),
            grasped=self.first_grasp_index is not None or bool(self.base.grasp_confirmed),
            terminal=terminal)

    def qualify(self, physical_qualification):
        result = super().qualify(physical_qualification)
        self.capture_hold = (self.capture_hold + float(self.base.model.opt.timestep)
            if self.reward_holding() else 0.)
        self.capture_high_water = max(self.capture_high_water, self.capture_hold)
        return result

    def finish_reward(self, components, status):
        super().finish_reward(components, status)
        if getattr(self, 'pregrasp_reward', False):
            self._pregrasp_geometry()
            components['reward_pregrasp_selection_progress'] = (0. if getattr(self, 'signed_reward', False)
                else self.pregrasp_credit.update(self.pregrasp_error,
                    self.pregrasp_distance <= self.wrapper.rl_config.capture_ready_distance,
                    self.first_grasp_index is not None or bool(self.base.grasp_confirmed)))
        wrong = self.material_holding() and not self.matches()
        # The parent updates its potentials every step. Zeroing the wrong-hold
        # delta cannot defer a positive proximity credit until release.
        if wrong:
            components['reward_reach_progress'] = 0.
            components['reward_alignment_progress'] = 0.
        elif self.selection_phase == 0:
            for key in ('reward_reach_progress', 'reward_alignment_progress'):
                components[key] *= 2.
        if self.selection_phase == 0:
            for key in ('reward_lift_progress', 'reward_cable_lift_progress', 'reward_strict_hold'):
                components[key] *= .25
        if getattr(self, 'wide_reward', False):
            error = abs(self.actual_index()-self.index) if self.material_holding() else None
            quality_reward = self.quality_credit.update(error)
            components.update(reward_wrong_target_grasp=0., reward_wrong_target_hold=0.,
                reward_wrong_target_release=0., reward_grasp_position_quality=quality_reward)
        else:
            event = min(1., max(0., 4.-self.wrong_event_debit)) if wrong and not self.was_wrong_holding else 0.
            self.wrong_event_debit += event
            step_dt = float(self.base.config.frame_skip) * float(self.base.model.opt.timestep)
            hold = min(.1*step_dt, max(0., 1.-self.wrong_hold_debit)) if wrong else 0.
            self.wrong_hold_debit += hold
            release = bool(self.was_wrong_holding and not wrong and not self.material_holding()
                and not self.wrapper._gripper_closed and not self.wrong_release_paid)
            self.wrong_release_paid |= release
            components.update(reward_wrong_target_grasp=-event, reward_wrong_target_hold=-hold,
                reward_wrong_target_release=.5*release)
        captured = self.capture_high_water + 1e-12 >= .1 and not self.first_capture_paid
        self.first_capture_paid |= captured
        components['reward_first_target_capture'] = 2.*captured
        self.was_wrong_holding = wrong
        _, distance, tangent, _, _ = self.nearest(self.wrapper._grasp_center_position())
        alignment, _ = self.wrapper._alignment_terms(distance, tangent)
        self.reached |= distance <= .04 and alignment >= .9

    def info(self):
        extra = (dict(pregrasp_material_index=self.pregrasp_material_index,
            pregrasp_material_error=self.pregrasp_error, pregrasp_distance=self.pregrasp_distance,
            pregrasp_quality_baseline=self.pregrasp_credit.baseline,
            pregrasp_quality_best=self.pregrasp_credit.best, pregrasp_quality_total=self.pregrasp_credit.total,
            pregrasp_reward_closed=self.pregrasp_credit.closed) if getattr(self, 'pregrasp_reward', False) else {})
        if getattr(self, 'signed_reward', False):
            extra.update(pregrasp_potential=self.pregrasp_credit.current,
                pregrasp_discounted_total=self.pregrasp_credit.discounted_total,
                pregrasp_transition_count=self.pregrasp_credit.steps,
                grasp_position_quality_current=self.quality_credit.current)
        return dict(super().info(), **extra,
            target_selection_version=selection_version(self.wide_reward, getattr(self, 'pregrasp_reward', False), getattr(self, 'signed_reward', False)),
            grasp_position_quality_best=self.quality_credit.best, grasp_position_quality_total=self.quality_credit.total,
            target_selection_phase=self.selection_phase, target_reached=self.reached,
            target_capture_success=self.capture_high_water + 1e-12 >= .1,
            target_capture_hold_high_water=self.capture_high_water,
            target_first_capture_correct=bool(self.first_grasp_correct),
            wrong_target_event_debit=self.wrong_event_debit, wrong_target_hold_debit=self.wrong_hold_debit)


def selection_layout(family, phase, weights=None):
    return curriculum_layout(family, 0 if phase < 2 else phase-1, weights)


def load_selection_state(checkpoint, wide=False, pregrasp=False, signed=False):
    if checkpoint is None:
        return None
    with zipfile.ZipFile(checkpoint) as archive:
        state = json.loads(archive.read('data')).get('target_selection_state')
    if not state or state.get('version') != selection_version(wide, pregrasp, signed):
        raise ValueError('Selection course resume requires its own compatible checkpoint')
    return state


def configure_selection(env, checkpoint, family):
    state = load_selection_state(checkpoint, env.rl_config.target_selection_wide_reward,
                                 env.rl_config.target_selection_pregrasp_reward,
                                 env.rl_config.target_selection_signed_reward)
    phase = state['phase'] if state else 0
    mix, difficulty = selection_layout(family, phase, state.get('weights') if state else None)
    env.set_rollout_curriculum(phase, tuple(mix), tuple(mix.values()), difficulty)
    env.goal.pending_selection_phase = phase


class PairedTargetResets(gym.Wrapper):
    """Same seed produces identical initial physics; targets never follow policy actions."""
    def __init__(self, env, seeds, seed):
        super().__init__(env)
        self.bank_seeds = np.asarray(seeds, dtype=int)
        self.pair_rng = np.random.default_rng(int(seed) ^ 0x51EC7)
        self.remaining = []
        self.pair_phase = None
        self.pair_configuration = None
        self.pair_id = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *, seed=None, options=None):
        # Explicit evaluation reset always honors its requested seed/target.
        if (options or {}).get('goal_node_index') is not None:
            return self.env.reset(seed=seed, options=options)
        phase = self.env.goal.pending_selection_phase
        configuration = (
            phase, tuple(self.env._active_scenario_names),
            tuple(self.env._active_scenario_probabilities),
            tuple(sorted(getattr(self.env, '_rollout_difficulties', {}).items())),
        )
        if seed is not None:
            self.pair_rng = np.random.default_rng(int(seed) ^ 0x51EC7)
            self.remaining = []
        if configuration != self.pair_configuration:
            self.remaining = []
        new = not self.remaining
        if new:
            self.anchor_seed = int(self.pair_rng.choice(self.bank_seeds))
            obs, info = self.env.reset(seed=self.anchor_seed, options=options)
            candidates = self.env.goal.candidates
            # All material candidates have equal probability in every triplet slot.
            targets = self.pair_rng.choice(candidates, min(3, len(candidates)), replace=False)
            self.remaining = [int(t) for t in targets]
            self.pair_phase = phase
            self.pair_configuration = configuration
            self.pair_id += 1
            self.reference_state = self._state_hash()
            self.reference_scene = self.env.base_env.config.scenario_name
        target = self.remaining.pop(0)
        # Rebuild all reward potentials from the explicit target at t=0.
        # Both resets contain zero physics steps and never inspect policy actions.
        obs, info = self.env.reset(seed=self.anchor_seed,
            options=dict(options or {}, goal_node_index=target))
        if self.reference_state != self._state_hash() or self.reference_scene != self.env.base_env.config.scenario_name:
            raise RuntimeError('Paired reset changed initial physics or scene; do not silently resample')
        info.update(target_pair_id=self.pair_id, target_pair_seed=self.anchor_seed,
                    target_pair_initial_state_sha256=self.reference_state)
        return obs, info

    def _state_hash(self):
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.env.model, spec))
        mujoco.mj_getState(self.env.model, self.env.data, state, spec)
        return hashlib.sha256(state.tobytes()).hexdigest()


class SelectionCurriculum(BaseCallback):
    def __init__(self, output, family, wide=False, pregrasp=False, signed=False):
        super().__init__()
        self.version = selection_version(wide, pregrasp, signed)
        self.protocol = selection_protocol(wide, pregrasp, signed)
        self.accumulators = {}
        self.output, self.family = Path(output), family

    def _apply(self):
        self.weights, difficulty = selection_layout(self.family, self.phase, self.weights)
        self.training_env.env_method('set_rollout_curriculum', self.phase, tuple(self.weights),
                                     tuple(self.weights.values()), difficulty)
        self.training_env.env_method('set_target_selection_phase', self.phase)

    def _on_training_start(self):
        state = getattr(self.model, 'target_selection_state', None) or {}
        if state and (state.get('version') != self.version or state.get('family') != self.family):
            raise ValueError('Incompatible target selection course state')
        self.phase = int(state.get('phase', 0))
        self.phase_started = int(state.get('phase_started', self.num_timesteps))
        self.weights, self.rates = state.get('weights'), state.get('rates', {})
        self.next_update = int(state.get('next_update', self.num_timesteps+500_000))
        self.queues = {n: deque(q, maxlen=100) for n, q in state.get('queues', {}).items()}
        self.output.mkdir(parents=True, exist_ok=True)
        self.file = (self.output/'target_selection_episodes.jsonl').open('a', encoding='utf8')
        self._apply()
        self._save()

    def _save(self, write=True):
        state = dict(version=self.version, family=self.family, phase=self.phase,
            phase_started=self.phase_started, weights=self.weights, rates=self.rates,
            next_update=self.next_update, queues={n:list(q) for n,q in self.queues.items()})
        self.model.target_selection_state = deepcopy(state)
        if write:
            atomic_json(self.output/'target_selection_status.json', dict(state, protocol=self.protocol,
                timesteps=self.num_timesteps, updated_at=time.time()))

    def _on_step(self):
        # Async arrivals are a subset in readiness order, not workers 0..N.
        workers = self.locals.get('worker_indices', range(len(self.locals['infos'])))
        for worker, done, info in zip(workers, self.locals['dones'], self.locals['infos'], strict=True):
            worker = int(worker)
            acc = self.accumulators.setdefault(worker, {})
            for key, value in info.items():
                if key.startswith('reward_') and isinstance(value, (float, int, np.floating)):
                    acc[key] = acc.get(key, 0.) + float(value)
            if not done:
                continue
            row = dict(success=int(bool(info['success'])), loaded=int(bool(info['loaded_lift'])),
                secured=int(bool(info['ever_grasped'])), reach=int(bool(info['target_reached'])),
                capture=int(bool(info['target_capture_success'])),
                first_correct=int(bool(info['target_first_capture_correct'])))
            if info['target_selection_phase'] == self.phase:
                self.queues.setdefault(info['scenario_name'], deque(maxlen=100)).append(row)
            self.file.write(json.dumps(dict(timesteps=self.num_timesteps, worker_index=worker, phase=info['target_selection_phase'],
                seed=info.get('episode_seed'), scene=info['scenario_name'], target=info['goal_node_index'],
                wrong_debit=info['wrong_target_event_debit']+info['wrong_target_hold_debit'],
                reward_sums=acc, quality_best=info.get('grasp_position_quality_best'), **row))+'\n')
            self.accumulators[worker] = {}
        self.file.flush()
        self._save(write=False)
        return True

    def _on_rollout_end(self):
        if self.phase < 3:
            gate = PROTOCOL['gates'][self.phase]
            passed = self.num_timesteps-self.phase_started >= PROTOCOL['minimum_samples'][self.phase]
            for name in self.weights:
                rows = list(self.queues.get(name, []))
                passed &= len(rows) == 100 and all(sum(r[k] for r in rows)/100 >= v for k,v in gate.items())
            if passed:
                self.phase += 1
                self.phase_started = self.num_timesteps
                self.weights, self.queues, self.rates = None, {}, {}
                self.next_update = self.num_timesteps+500_000
                self._apply()
                with (self.output/'target_selection_transitions.jsonl').open('a') as file:
                    file.write(json.dumps(dict(timesteps=self.num_timesteps, phase=self.phase))+'\n')
        elif self.num_timesteps >= self.next_update:
            for n in self.weights:
                rows = list(self.queues.get(n, []))
                if rows:
                    self.rates[n] = .25*sum(r['success'] for r in rows)/len(rows)+.75*self.rates.get(n,.5)
            desired = adaptive_scene_weight_target(tuple(self.weights), self.rates)
            self.weights = cap_scene_weight_changes(self.weights, desired, POLICY['max_weight_delta'])
            self.next_update += 500_000
            self._apply()
        self._save()

    def _on_training_end(self):
        self._save()
        self.file.close()
