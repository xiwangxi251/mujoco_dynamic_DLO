"""Timestamp-based clearance and tangent-speed gate for rule policies."""
from collections import deque
import math

import numpy as np

CLEARANCE_MIN = 0.04307924
ANGULAR_SPEED_MAX = 3.02971838
WAIT_LIMIT_SECONDS = 2.0
CHECK_SECONDS = 0.1


class RuleTiming:
    """Evaluate the historical gate using actual elapsed simulation time.

    History is kept by timestamp, not by 50 Hz sample count. Decisions are
    withheld until a measurement window exists, except for the hard timeout.
    """
    def __init__(self):
        self.history = deque()
        self.wait_start = None
        self.next_check = None

    def observe(self, now, positions):
        now = float(now)
        if self.history and now <= self.history[-1][0]:
            raise ValueError('observation times must increase')
        self.history.append((now, np.asarray(positions, dtype=float).copy()))
        while len(self.history) > 2 and self.history[1][0] <= now - CHECK_SECONDS:
            self.history.popleft()

    def reset_wait(self):
        self.wait_start = None
        self.next_check = None

    def evaluate(self, now, target, inside):
        now = float(now)
        if self.wait_start is None and inside:
            self.wait_start = now
            self.next_check = now
        if self.wait_start is None:
            return None, None
        if (self.next_check is not None and now + 1e-9 < self.next_check
                and now - self.wait_start < WAIT_LIMIT_SECONDS - 1e-9):
            return None, None
        self.next_check = now + CHECK_SECONDS
        if len(self.history) < 2:
            return ('rule_deadline' if now - self.wait_start >= WAIT_LIMIT_SECONDS - 1e-9 else None), None
        then, previous = self.history[0]
        latest, current = self.history[-1]
        dt = latest - then
        if dt < CHECK_SECONDS - 1e-9:
            return ('rule_deadline' if now - self.wait_start >= WAIT_LIMIT_SECONDS - 1e-9 else None), None
        if current.shape != previous.shape or not 0 <= target < len(current):
            raise ValueError('inconsistent cable positions or target')
        remote = np.abs(np.arange(len(current)) - target) > 4
        distances = np.linalg.norm(current[:, :2] - current[target, :2], axis=1)
        clearance = min(float(distances[remote].min()), .25) if remote.any() else .25
        left, right = max(0, target - 1), min(len(current) - 1, target + 1)
        tangent = current[right, :2] - current[left, :2]
        old = previous[right, :2] - previous[left, :2]
        delta = math.atan2(tangent[1], tangent[0]) - math.atan2(old[1], old[0])
        omega = abs(.5 * math.atan2(math.sin(2 * delta), math.cos(2 * delta)) / dt)
        telemetry = dict(clearance_m=clearance, angular_speed_rad_s=omega,
                         inside_workspace=bool(inside), window_seconds=dt)
        if clearance >= CLEARANCE_MIN and omega <= ANGULAR_SPEED_MAX:
            return 'rule', telemetry
        if now - self.wait_start >= WAIT_LIMIT_SECONDS - 1e-9:
            return 'rule_deadline', telemetry
        return None, telemetry
