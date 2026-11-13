"""Binary start decisions for the existing target selector and grasp PPO."""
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
            raise ValueError('Expected 20 ms controls for the 2-second capture limit')
        if env.rl_config.target_node_tolerance != 2:
            raise ValueError('Expected the joint policy target tolerance of two nodes')
        table = base.table_geom_id
        table_top = float(env.data.geom_xpos[table, 2] + env.model.geom_size[table, 2])
        height = float(env._grasp_center_position()[2])
        if height <= table_top:
            raise ValueError('Preparation starts at or below the tabletop')
        self.height_band = ((table_top + height) / 2, height)
        self.table_top = table_top
        self.initial_height = height - table_top
        self.open_aperture = .9 * base.finger_aperture
        self.attempts = []
        self.active_attempt = None
        self.phase = 'prepare'
        base.task_success_filter = self.qualify_attempt
        self.env.set_preparation_height_band(self.height_band)
        self.prepare_phi = self.potential()
        self.max_height_reference_violation = 0.
        self.max_height_actual_violation = 0.
        return self.decision_state()

    def decision_state(self):
        obs, nodes = super().high_observation()
        starts = nodes.copy()
        starts[0] = self.inside[self.env.goal.index]
        return np.r_[obs, self.height_observation()].astype(np.float32), np.r_[nodes, starts]

    def height_observation(self):
        height = self.env._grasp_center_position()[2] - self.table_top
        return [height / self.initial_height, self.initial_height / .5]

    def low_observation(self, phase, elapsed=0):
        mode = {'prepare': 0., 'capture': 1., 'lift': 2.}[phase]
        return np.r_[self.obs, mode, min(1., elapsed / CAPTURE_STEPS),
                     self.height_observation(), self.env.data.time / 15.].astype(np.float32)

    def qualify_attempt(self, physical_qualification):
        """Attribute success to one continuous target hold within an attempt."""
        qualified = self.observe_lift(physical_qualification)
        attempt = self.active_attempt
        if attempt is None or self.target_lost:
            return False
        held = self.env.goal.material_holding() and self.env.goal.matches()
        if self.phase == 'capture' and held:
            attempt['capture_step'] = self.steps + 1
            attempt['capture_time'] = float(self.env.data.time)
            self.phase = 'lift'
        elif self.phase == 'lift' and not held:
            self.target_lost = True
        return bool(qualified and held and not self.target_lost)

    def potential(self):
        env = self.env
        base = env.base_env
        node = env.goal.index
        offset = env.data.xpos[base.cable_ids[node]] - env._grasp_center_position()
        rotation = env.data.xmat[base.hand_id].reshape(3, 3)
        alignment = env._planar_perpendicular_alignment(
            rotation, env.goal.tangent(node), base.gripper_closing_axis_local)
        return float(np.exp(-np.linalg.norm(offset[:2]) / .10) * (1. + .25 * alignment))

    def step_policy(self, phase, elapsed, collect_low, deterministic):
        obs = self.low_observation(phase, elapsed)
        with torch.no_grad():
            action, value, logp = self.low(torch.from_numpy(obs[None]), deterministic=deterministic)
        raw = action.numpy()[0]
        requested = np.clip(raw, -1., 1.)
        if phase == 'prepare':
            requested[4] = 1.
        self.obs, reward, strict, truncated, info = self.env.step(requested)
        self.steps += 1
        done = bool(strict or truncated)
        if phase == 'prepare':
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

    def recover(self, transitions):
        """Open, release, then return the actual hand to its original height band."""
        env = self.env
        lower, upper = self.height_band
        midpoint = (lower + upper) / 2
        self.phase = 'recover'
        while True:
            height = env._grasp_center_position()[2]
            opened = (not env._gripper_closed and not env.goal.material_holding()
                      and env.base_env.finger_aperture >= self.open_aperture)
            if opened and lower <= height <= upper:
                env.set_preparation_height_band(self.height_band)
                self.phase = 'prepare'
                self.prepare_phi = self.potential()
                if transitions:
                    last = transitions[-1]
                    last.reward += LOW_GAMMA ** last.duration * self.prepare_phi
                self.low_return += self.prepare_phi
                return False, None
            dz = (midpoint - height) / env.rl_config.translation_delta_scale if opened else 0.
            # While opening, retain the current height reference. Start the
            # return only once the fingers have opened and released the cable.
            env.set_preparation_height_band(self.height_band if opened else None)
            action = np.array([0., 0., np.clip(dz, -1., 1.), 0., 1.])
            self.obs, _, strict, truncated, info = env.step(action)
            self.steps += 1
            done = bool(strict or truncated)
            recovery_reward = sum(info[key] for key in PREPARATION_COSTS)
            self.low_return += recovery_reward
            if transitions:
                last = transitions[-1]
                last.reward += LOW_GAMMA ** last.duration * recovery_reward
                last.duration += 1
                last.done = done
            if done:
                return True, info

    def advance_decision(self, action, collect_low, deterministic=False):
        _, mask = self.decision_state()
        if not (0 <= action < len(mask) and mask[action]):
            raise ValueError('Invalid node/timing action')
        first_step = self.steps
        start, node_action = divmod(action, self.n + 1)
        if node_action:
            self.switches += int(self.choices > 0)
            self.change_target(node_action - 1)
        switch_reward = -SWITCH_COST if node_action and self.choices else 0.
        self.choices += 1
        transitions = []
        strict = done = False
        info = {}
        upper_reward = switch_reward

        if not start:
            for _ in range(MACRO):
                transition, strict, done, info = self.step_policy('prepare', 0, collect_low, deterministic)
                if transition is not None:
                    transitions.append(transition)
                if done:
                    break
        else:
            env = self.env
            self.phase = 'capture'
            env.set_preparation_height_band(None)
            attempt = dict(target=int(env.goal.index), start_step=self.steps,
                           start_time=float(env.data.time), capture_step=None, capture_time=None)
            self.attempts.append(attempt)
            self.active_attempt = attempt
            self.target_lost = False
            first_phi = self.prepare_phi
            while True:
                elapsed = self.steps - first_step
                transition, strict, done, info = self.step_policy(
                    self.phase, elapsed, collect_low, deterministic)
                if transition is not None:
                    # Settle the preparation potential at the handoff without
                    # rewriting an earlier rollout that may already be trained.
                    transition.reward -= first_phi
                    transitions.append(transition)
                self.low_return -= first_phi
                first_phi = 0.
                if strict and attempt['capture_step'] is not None:
                    outcome = 'success'
                    upper_reward += HIGH_GAMMA ** ((self.steps - first_step - 1) / MACRO)
                elif done:
                    outcome = info.get('termination_reason') or 'episode_end'
                elif self.target_lost:
                    outcome = 'lost_target_grasp'
                elif self.phase == 'capture' and self.steps - first_step >= CAPTURE_STEPS:
                    outcome = 'capture_timeout'
                else:
                    continue
                attempt.update(end_step=self.steps, end_time=float(env.data.time), outcome=outcome)
                break
            self.active_attempt = None
            if not done:
                done, recovery_info = self.recover(transitions)
                attempt['recovery_end_step'] = self.steps
                if recovery_info is not None:
                    info = recovery_info

        self.upper_return += upper_reward
        metrics = None
        if done:
            metrics = dict(scene=self.scene, seed=self.seed, steps=self.steps,
                           switches=self.switches, success=bool(self.attempts and
                           self.attempts[-1]['outcome'] == 'success'),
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
        pipe.send(('ok', (episode.reset(weights), episode.low_observation('prepare'))))
        while True:
            request = pipe.recv()
            if request is None:
                return
            action, collect_low, weights = request
            result = episode.advance_decision(action, collect_low)
            decision = episode.reset(weights) if result[2] else episode.decision_state()
            pipe.send(('ok', (result, decision, episode.low_observation('prepare'))))
    except (EOFError, BrokenPipeError):
        return
    except BaseException:
        pipe.send(('error', traceback.format_exc()))
    finally:
        if episode is not None:
            episode.env.close()
        pipe.close()
