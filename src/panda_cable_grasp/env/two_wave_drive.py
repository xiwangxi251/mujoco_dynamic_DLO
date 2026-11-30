"""Internal bending torque commands for cable motion scenes."""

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


class SingleBendWave:
    """Local-Z bending wave with a phase-matched initial shape."""

    frequency_hz = .53
    torque_amplitude_nm = .018
    initial_bend_amplitude_rad = .128
    torque_phase_lead_rad = 1.228
    target_amplitude_rad = float(np.deg2rad(12.))
    target_period_s = .02
    angle_stiffness_nm_per_rad = .50
    angle_damping_nm_s_per_rad = .022
    angle_torque_limit_nm = .17
    settle_seconds = .08
    center_stiffness_n_per_m = 19.
    center_damping_ns_per_m = 5.
    center_force_limit_n = 1.8
    center_release_height_m = .051

    def __init__(self, joint_count: int, phase_rad: float, *, angle_tracking: bool = False,
                 match_initial_target: bool = False):
        self.angle_tracking = angle_tracking
        if match_initial_target:
            self.frequency_hz = .49
            self.initial_bend_amplitude_rad = self.target_amplitude_rad
        self.phase_rad = phase_rad
        self.joint_phase_rad = phase_rad + 2 * np.pi * np.arange(joint_count) / joint_count

    def initial_bends(self) -> np.ndarray:
        return self.initial_bend_amplitude_rad * np.sin(self.joint_phase_rad)

    def target_bends(self, time_s: float) -> np.ndarray:
        tick_time = int((time_s + 1e-9) / self.target_period_s) * self.target_period_s
        phase = 2 * np.pi * self.frequency_hz * tick_time
        return self.target_amplitude_rad * np.sin(phase + self.joint_phase_rad)

    def torques(self, time_s: float) -> np.ndarray:
        phase = 2 * np.pi * self.frequency_hz * time_s + self.torque_phase_lead_rad
        return self.torque_amplitude_nm * np.sin(self.joint_phase_rad + phase)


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
