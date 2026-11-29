"""Internal bending torque commands for the two-wave and random drives."""

import numpy as np


REGULARITY = "internal_bend_two_wave_period2_v1"
PLACEMENT = "sector_center_yaw_v1"
WAVENUMBERS = (1, 2)
FREQUENCIES_HZ = (0.25, 0.375)
DIRECTIONS = (1, -1)
TORQUE_NM_PER_WAVE = 0.0187
_SPATIAL_OMEGA = 2 * np.pi * np.asarray(WAVENUMBERS)
_SIGNED_OMEGA = np.asarray(DIRECTIONS) * 2 * np.pi * FREQUENCIES_HZ


def joint_torques(joint_material_s, time_s, phases_rad):
    spatial = np.multiply.outer(_SPATIAL_OMEGA, joint_material_s)
    angles = spatial - (_SIGNED_OMEGA * time_s)[:, None] + np.asarray(phases_rad)[:, None]
    return np.sin(angles).sum(axis=0) * TORQUE_NM_PER_WAVE


def body_torques_z(joint_material_s, time_s, phases_rad):
    """Legacy torque couples about the world Z axis."""
    joint = joint_torques(joint_material_s, time_s, phases_rad)
    body = np.zeros(joint.size + 1)
    body[:-1] -= joint
    body[1:] += joint
    return body


class RandomBendTorque:
    sample_period_s = .02
    correlation_time_s = .60
    sigma_nm = (.015, .012, .007)
    limit_nm = 2. * TORQUE_NM_PER_WAVE

    def __init__(self, joint_material_s, rng):
        s = joint_material_s
        self.basis = np.stack((np.ones_like(s), np.cos(np.pi * s), np.sin(2 * np.pi * s)))
        self.rng = rng
        self.coefficients = np.zeros(3) if rng is None else self.sigma_nm * rng.normal(size=3)
        self.decay = np.exp(-self.sample_period_s / self.correlation_time_s)
        self.noise_scale = np.sqrt(1. - self.decay**2) * np.asarray(self.sigma_nm)
        self.tick = 0

    def at_time(self, time_s):
        tick = int((time_s + 1e-10) / self.sample_period_s)
        while self.rng is not None and self.tick < tick:
            self.coefficients = self.decay * self.coefficients + self.noise_scale * self.rng.normal(size=3)
            self.tick += 1
        return np.clip(self.coefficients @ self.basis, -self.limit_nm, self.limit_nm)
