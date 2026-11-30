"""Internal bending torque commands for cable motion scenes."""

import numpy as np


WAVENUMBERS = (1, 2)
FREQUENCIES_HZ = (0.25, 0.375)
DIRECTIONS = (1, -1)
TORQUE_NM_PER_WAVE = 0.0187
_SPATIAL_OMEGA = 2 * np.pi * np.asarray(WAVENUMBERS)


def joint_torques(joint_material_s, time_s, phases_rad, *, torque_nm=TORQUE_NM_PER_WAVE, frequencies_hz=FREQUENCIES_HZ):
    spatial = np.multiply.outer(_SPATIAL_OMEGA, joint_material_s)
    angles = spatial - (np.asarray(DIRECTIONS) * 2 * np.pi * np.asarray(frequencies_hz) * time_s)[:, None] + np.asarray(phases_rad)[:, None]
    return np.sin(angles).sum(axis=0) * torque_nm


class SingleBendWave:
    """Local-Z bending wave with a phase-matched initial shape."""

    frequency_hz = .49
    target_amplitude_rad = float(np.deg2rad(12.))
    target_period_s = .02
    angle_stiffness_nm_per_rad = .50
    angle_damping_nm_s_per_rad = .022
    angle_torque_limit_nm = .17
    settle_seconds = .08
    center_damping_ns_per_m = 5.
    center_force_limit_n = 1.8
    center_release_height_m = .051

    def __init__(self, joint_count: int, phase_rad: float):
        self.phase_rad = phase_rad
        self.joint_phase_rad = phase_rad + 2 * np.pi * np.arange(joint_count) / joint_count

    def initial_bends(self) -> np.ndarray:
        return self.target_bends(0.)

    def target_bends(self, time_s: float) -> np.ndarray:
        tick_time = int((time_s + 1e-9) / self.target_period_s) * self.target_period_s
        phase = 2 * np.pi * self.frequency_hz * tick_time
        return self.target_amplitude_rad * np.sin(phase + self.joint_phase_rad)
