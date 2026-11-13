"""Joint node selection and binary preparation/execution control."""
import traceback

import numpy as np
import torch

from joint_selector_env import Episode, LOW_GAMMA, MACRO, SWITCH_COST
from train_joint_selector import Transition

CONTROL_SECONDS = .02
CAPTURE_STEPS = 100
HIGH_GAMMA = .995
PREPARATION_COSTS = (
    'reward_time', 'reward_action_magnitude', 'reward_action_rate',
    'reward_table_filter', 'reward_table_contact', 'reward_singularity_safety',
    'reward_geometric_safety_violation',
)


class TimingEpisode(Episode):
    def reset(self, weights, forced_scene=None):
        self.phase = 'prepare'
        self.active_attempt = None
        super().reset(weights, forced_scene)
        self.env.set_preparation_height_band(None)
        while self.env._ready_action_wait():
            self.obs, _, done, truncated, _ = self.env.step(np.zeros(5))
            if done or truncated:
                raise RuntimeError('Episode ended before the arm was ready')
            self.steps += 1

        env = self.env
        base = env.base_env
        control_seconds = base.config.frame_skip * env.model.opt.timestep
        if not np.isclose(control_seconds, CONTROL_SECONDS):
            raise ValueError('Expected 20 ms controls')
        if env.rl_config.target_node_tolerance != 2:
            raise ValueError('Expected the joint policy target tolerance of two nodes')
        table = base.table_geom_id
        table_top = float(env.data.geom_xpos[table, 2] + env.model.geom_size[table, 2])
        height = float(env._grasp_center_position()[2])
        if height <= table_top:
            raise ValueError('Preparation starts at or below the tabletop')
        self.height_band = ((table_top + height) / 2, height)
        self.open_aperture = .9 * base.finger_aperture
        self.attempts = []
        base.task_success_filter = self.qualify_attempt
        env.set_preparation_height_band(self.height_band)
        self.prepare_phi = self.potential()
        self.max_height_reference_violation = 0.
        self.max_height_actual_violation = 0.
        return self.decision_state()

    def high_observation(self):
        return self.decision_state()

    def decision_state(self):
        # Only workspace membership and our own execution state mask actions.
        keep = np.zeros(self.n + 1, dtype=bool)
        keep[0] = True
        if self.phase == 'execute':
            return self.low_observation(), np.r_[keep, keep]
        inside = self.env.goal.inside_xy()
        candidates = inside & (np.arange(self.n) != self.env.goal.index)
        prepare = np.r_[True, candidates]
        execute = np.r_[inside[self.env.goal.index], candidates]
        return self.low_observation(), np.r_[prepare, execute]

    def low_observation(self):
        return np.r_[self.obs, float(self.phase == 'execute')].astype(np.float32)

    def qualify_attempt(self, physical_qualification):
        """Contact labels score timely continuous holding without changing modes."""
        qualified = self.observe_lift(physical_qualification)
        attempt = self.active_attempt
        if attempt is None:
            return False
        held = self.env.goal.material_holding() and self.env.goal.matches()
        if held and attempt['capture_step'] is None:
            attempt['capture_step'] = self.steps + 1
            attempt['capture_time'] = float(self.env.data.time)
        if attempt['capture_step'] is not None and not held:
            attempt['target_lost'] = True
        timely = (attempt['capture_time'] is not None and
                  attempt['capture_time'] - attempt['start_time'] <=
                  CAPTURE_STEPS * CONTROL_SECONDS + 1e-9)
        return bool(qualified and held and timely and not attempt['target_lost'])

    def potential(self):
        env = self.env
        base = env.base_env
        node = env.goal.index
        offset = env.data.xpos[base.cable_ids[node]] - env._grasp_center_position()
        rotation = env.data.xmat[base.hand_id].reshape(3, 3)
        alignment = env._planar_perpendicular_alignment(
            rotation, env.goal.tangent(node), base.gripper_closing_axis_local)
        return float(np.exp(-np.linalg.norm(offset[:2]) / .10) * (1. + .25 * alignment))

    def step_policy(self, collect_low, deterministic):
        obs = self.low_observation()
        with torch.no_grad():
            action, value, logp = self.low(torch.from_numpy(obs[None]), deterministic=deterministic)
        raw = action.numpy()[0]
        requested = np.clip(raw, -1., 1.)
        if self.phase == 'prepare':
            requested[4] = 1.
        self.obs, reward, strict, truncated, info = self.env.step(requested)
        self.steps += 1
        done = bool(strict or truncated)
        if self.phase == 'prepare':
            reward = sum(info[name] for name in PREPARATION_COSTS)
            next_phi = 0. if done else self.potential()
            reward += LOW_GAMMA * next_phi - self.prepare_phi
            self.prepare_phi = next_phi
            lower, upper = self.height_band
            reference = self.env._last_ik_target_position[2]
            actual = self.env._grasp_center_position()[2]
            self.max_height_reference_violation = max(self.max_height_reference_violation,
                lower - reference, reference - upper)
            self.max_height_actual_violation = max(self.max_height_actual_violation,
                lower - actual, actual - upper)
        self.low_return += reward
        transition = Transition(obs, raw, value.item(), logp.item(), reward, done) if collect_low else None
        return transition, bool(strict), done, info

    def finish_attempt(self, outcome):
        self.active_attempt.update(end_step=self.steps, end_time=float(self.env.data.time),
                                   outcome=outcome)
        self.active_attempt = None

    def recover(self, transitions, collect_low):
        """Open and return using measured jaw aperture and actual hand height."""
        env = self.env
        lower, upper = self.height_band
        midpoint = (lower + upper) / 2
        self.phase = 'recover'
        while True:
            obs = self.low_observation()
            value = 0.
            if collect_low:
                with torch.no_grad():
                    value = self.low.predict_values(torch.from_numpy(obs[None])).item()
            height = env._grasp_center_position()[2]
            opened = env.base_env.finger_aperture >= self.open_aperture
            inside = lower <= height <= upper
            dz = ((midpoint - height) / env.rl_config.translation_delta_scale
                  if opened and not inside else 0.)
            env.set_preparation_height_band(self.height_band if opened else None)
            action = np.array([0., 0., np.clip(dz, -1., 1.), 0., 1.])
            self.obs, _, strict, truncated, info = env.step(action)
            self.steps += 1
            done = bool(strict or truncated)
            reward = sum(info[key] for key in PREPARATION_COSTS)
            height = env._grasp_center_position()[2]
            restored = (env.base_env.finger_aperture >= self.open_aperture and
                        lower <= height <= upper)
            if restored and not done:
                env.set_preparation_height_band(self.height_band)
                self.phase = 'prepare'
                self.prepare_phi = self.potential()
                reward += LOW_GAMMA * self.prepare_phi
            self.low_return += reward
            if collect_low:
                # Rules contribute returns and critic targets, without an actor loss.
                transitions.append(Transition(obs, action, value, 0., reward, done,
                                              policy_active=False))
            if done or restored:
                return done, info

    def advance_decision(self, action, collect_low, deterministic=False):
        _, mask = self.decision_state()
        if not (0 <= action < len(mask) and mask[action]):
            raise ValueError('Invalid node/timing action')
        first_step = self.steps
        execute, node_action = divmod(action, self.n + 1)
        switch_reward = -SWITCH_COST if node_action and self.choices else 0.
        if node_action:
            self.switches += int(self.choices > 0)
            self.change_target(node_action - 1)
        self.choices += 1
        transitions = []
        done = strict = False
        info = {}
        upper_reward = switch_reward
        first_phi = 0.

        if self.phase == 'execute' and not execute:
            attempt = self.active_attempt
            self.finish_attempt('upper_return_to_prepare')
            done, info = self.recover(transitions, collect_low)
            attempt['recovery_end_step'] = self.steps
        else:
            ticks = MACRO
            if execute and self.phase == 'prepare':
                self.phase = 'execute'
                self.env.set_preparation_height_band(None)
                self.active_attempt = dict(target=int(self.env.goal.index),
                    start_step=self.steps, start_time=float(self.env.data.time),
                    capture_step=None, capture_time=None, target_lost=False,
                    continuation_decisions=0)
                self.attempts.append(self.active_attempt)
                first_phi = self.prepare_phi
                self.prepare_phi = 0.
                ticks = CAPTURE_STEPS
            elif execute:
                self.active_attempt['continuation_decisions'] += 1

            for _ in range(ticks):
                transition, strict, done, info = self.step_policy(collect_low, deterministic)
                if transition is not None:
                    transition.reward -= first_phi
                    transitions.append(transition)
                self.low_return -= first_phi
                first_phi = 0.
                if done:
                    if self.active_attempt is not None:
                        outcome = 'success' if strict else (
                            info.get('termination_reason') or 'episode_end')
                        self.finish_attempt(outcome)
                    if strict:
                        upper_reward += HIGH_GAMMA ** ((self.steps - first_step - 1) / MACRO)
                    break

        self.upper_return += upper_reward
        metrics = None
        if done:
            metrics = dict(scene=self.scene, seed=self.seed, steps=self.steps,
                           switches=self.switches, success=bool(self.attempts and
                           self.attempts[-1].get('outcome') == 'success'),
                           pure_lift_success=bool(self.lifted), attempts=self.attempts,
                           upper_return=self.upper_return, lower_return=self.low_return,
                           height_band=self.height_band,
                           max_height_reference_violation=self.max_height_reference_violation,
                           max_height_actual_violation=self.max_height_actual_violation,
                           termination_reason=info.get('termination_reason'))
        return self.steps - first_step, upper_reward, done, metrics, transitions


def worker(pipe, low, worker_id, seed, weights):
    torch.set_num_threads(1)
    torch.manual_seed(seed + 1009 * worker_id)
    episode = None
    try:
        episode = TimingEpisode(low, worker_id, seed)
        pipe.send(('ok', (episode.reset(weights), episode.low_observation())))
        while True:
            request = pipe.recv()
            if request is None:
                return
            action, collect_low, weights = request
            result = episode.advance_decision(action, collect_low)
            decision = episode.reset(weights) if result[2] else episode.decision_state()
            pipe.send(('ok', (result, decision, episode.low_observation())))
    except (EOFError, BrokenPipeError):
        return
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        if episode is not None:
            episode.env.close()
        pipe.close()
