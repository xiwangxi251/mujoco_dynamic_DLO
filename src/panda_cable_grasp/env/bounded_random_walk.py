"""Seeded, fixed-rate smooth random motion and tabletop boundary feedback."""

from dataclasses import asdict, dataclass
import math

import numpy as np

from .sector_placement import STATIC_SECTOR

SAMPLE_SECONDS = .02
STREAM_ID = 0xB00D


@dataclass(frozen=True)
class RandomWalkParameters:
    sigma_v: float = .25
    tau_v: float = .22
    tau_lp_v: float = .04
    v_max: float = .72
    sigma_omega: float = 1.85
    tau_omega: float = .24
    tau_lp_omega: float = .05
    omega_max: float = 3.0


PARAMETERS = RandomWalkParameters()


class BoundedRandomWalkDrive:
    def __init__(self, seed, *, parameters=PARAMETERS):
        self.seed = int(seed)
        self.parameters = parameters
        self._rng = np.random.default_rng([self.seed, STREAM_ID])
        self._decay = np.exp(-SAMPLE_SECONDS / np.array(
            [parameters.tau_v, parameters.tau_v, parameters.tau_omega]))
        self._lowpass = np.exp(-SAMPLE_SECONDS / np.array(
            [parameters.tau_lp_v, parameters.tau_lp_v, parameters.tau_lp_omega]))
        sigma = np.array([parameters.sigma_v, parameters.sigma_v, parameters.sigma_omega])
        self._state = sigma * self._rng.normal(size=3)
        self._smoothed = self._state.copy()
        self._noise = np.sqrt(1. - self._decay**2) * sigma
        # Initialize the filter in its steady regime before the episode clock starts.
        for _ in range(250):
            self._advance()
        self._previous = self._limited()
        self._advance()
        self._next = self._limited()
        self._tick = 0

    def metadata(self):
        return {
            **asdict(self.parameters), "sample_seconds": SAMPLE_SECONDS,
            "seed": self.seed, "rng_stream_id": STREAM_ID,
        }

    def _advance(self):
        self._state = self._decay * self._state + self._noise * self._rng.normal(size=3)
        self._smoothed = self._lowpass * self._smoothed + (1. - self._lowpass) * self._state

    def _limited(self):
        result = self._smoothed.copy()
        speed = np.linalg.norm(result[:2])
        result[:2] *= min(1., self.parameters.v_max / max(speed, 1e-12))
        result[2] = np.clip(result[2], -self.parameters.omega_max, self.parameters.omega_max)
        return result

    def at_time(self, time_s):
        """Interpolate one 50 Hz tape, independently of the physics step size."""
        tick_time = max(0., time_s) / SAMPLE_SECONDS
        tick = int(tick_time + 1e-9)
        if tick < self._tick:
            raise ValueError("Random walk time moved backwards")
        while self._tick < tick:
            self._previous = self._next
            self._advance()
            self._next = self._limited()
            self._tick += 1
        derivative = self._next - self._previous
        velocity = self._previous + max(0., tick_time - tick) * derivative
        return velocity[:2], float(velocity[2]), float(derivative[2] / SAMPLE_SECONDS)


def sector_boundaries(center):
    """Return signed clearances, inward unit vectors, and soft margins."""
    relative = center - np.asarray(STATIC_SECTOR.center)
    radius = float(np.linalg.norm(relative))
    radial = relative / radius if radius > 1e-12 else np.array([1., 0.])
    lower, upper = np.radians([STATIC_SECTOR.angle_min_deg, STATIC_SECTOR.angle_max_deg])
    lower_normal = np.array([-np.sin(lower), np.cos(lower)])
    upper_normal = np.array([np.sin(upper), -np.cos(upper)])
    angular_margin = max(radius, .28) * math.sin(math.radians(10.))
    return (
        (radius - STATIC_SECTOR.inner_radius, radial, .05),
        (STATIC_SECTOR.outer_radius - radius, -radial, .05),
        (float(relative @ lower_normal), lower_normal, angular_margin),
        (float(relative @ upper_normal), upper_normal, angular_margin),
    )


def inward_velocity(velocity, boundaries, *, recovery_gain=2., recovery_limit=.25):
    result = np.asarray(velocity).copy()
    for clearance, normal, margin in boundaries:
        proximity = float(np.clip(1. - clearance / margin, 0., 1.))
        smooth = proximity**2 * (3. - 2. * proximity)
        outward = max(0., -float(result @ normal))
        recovery = min(recovery_limit, recovery_gain * max(0., margin - clearance))
        result += smooth * (outward + recovery) * normal
    return result


def table_boundaries(points, lower, upper, margin=.10):
    for axis in range(2):
        normal = np.eye(2)[axis]
        yield float(points[:, axis].min() - lower[axis]), normal, margin
        yield float(upper[axis] - points[:, axis].max()), -normal, margin
