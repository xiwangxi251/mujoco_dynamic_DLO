"""Geometry/timing policy with the same task-space decoder as PPO."""
from __future__ import annotations

import numpy as np

from .rule_executor import GraspExecutor
from .rule_geometry import select_target
from .rule_timing import RuleTiming
from ..env.control import IKSolveError

MODES = ('mid_immediate', 'geom_immediate', 'geom_timing')


def _unchanged_success(qualification):
    """Enable per-strand contact tracking without altering task success."""
    return qualification


class RuleV2Policy:
    def __init__(self, env, mode='geom_timing'):
        if mode not in MODES:
            raise ValueError(f'unknown rule mode: {mode}')
        if env._action_workspace is None:
            raise ValueError('rule_v2 requires the PPO action workspace')
        self.env = env
        self.base = env.base_env
        if getattr(self.base, 'task_success_filter', None) is not None:
            raise ValueError('rule_v2 requires the unmodified public success criterion')
        # The base environment updates independent strand contacts at each
        # physics substep when a task filter is installed. The identity filter
        # retains the public success predicate exactly while making the actual
        # confirmed strands available to the controller and recorder.
        self.base.task_success_filter = _unchanged_success
        self.mode = mode
        self.reset()

    def reset(self):
        self.executor = GraspExecutor(self.env)
        self.timing = RuleTiming()
        self.target_index = len(self.base.cable_ids) // 2
        self.selected_target_body_id = int(self.base.cable_ids[self.target_index])
        self.phase = 'READY'
        self.result = 'running'
        self.ik_command = None
        self.changes = 0
        self.attempts = 0
        self.first_descent_time = None
        self._selected = False
        self.raw_action = np.zeros(5, dtype=np.float32)
        self.decision = 'ready'

    @property
    def finished(self):
        return False

    def action(self):
        base, env = self.base, self.env
        now = float(base.data.time)
        positions = base.data.xpos[base.cable_ids]
        self.timing.observe(now, positions)
        if not base.policy_ready:
            self.phase = 'READY'
            self.decision = 'ready'
            self.ik_command = None
            return base.ready_ctrl.copy()
        previous_phase = self.executor.phase
        if previous_phase == 'TRACK' and self.mode != 'mid_immediate':
            index = select_target(positions, env._grasp_center_position(),
                                  base.data.body(base.robot_spec.base_body_name).xpos[:2],
                                  env._action_workspace, self.target_index,
                                  initial=not self._selected)
            self._selected = True
            if index != self.target_index:
                self.target_index = index
                self.changes += 1
        self.selected_target_body_id = int(base.cable_ids[self.target_index])
        xy = positions[self.target_index, :2] - env._action_workspace.center
        radius, angle = np.linalg.norm(xy), np.degrees(np.arctan2(xy[1], xy[0]))
        c = env._action_workspace.cells
        inside = bool(np.any((radius >= c[:, 0] - 1e-10) & (radius <= c[:, 1] + 1e-10)
                             & (angle >= c[:, 2] - 1e-10) & (angle <= c[:, 3] + 1e-10)))
        reason = None
        if previous_phase == 'TRACK':
            if self.mode == 'geom_timing':
                reason, _ = self.timing.evaluate(now, self.target_index, inside)
            else:
                reason = 'immediate'
        if reason is not None:
            self.attempts += 1
            if self.first_descent_time is None:
                self.first_descent_time = now
        self.decision = reason or ('wait' if previous_phase == 'TRACK' else 'execute')
        self.phase = previous_phase
        self.raw_action = self.executor.action(self.target_index, reason is not None)
        if previous_phase == 'RECOVER' and self.executor.phase == 'TRACK':
            self.timing.reset_wait()
        base._execution_recovery_request = None
        try:
            action = env._convert_action(self.raw_action)
        except IKSolveError as error:
            action = env._recover_ik_failure(error, self.raw_action)
        self.ik_command = env._ik_execution_command
        env._ik_execution_command = None
        return action

    def policy_info(self):
        return dict(rule_mode=self.mode, rule_target_changes=self.changes,
                    rule_attempts=self.attempts, first_descent_time=self.first_descent_time,
                    rule_slips=self.executor.slips, policy_success_source='environment')
