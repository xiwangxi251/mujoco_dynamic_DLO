"""Internal world-Z torque couples for the 100% period-2 drive."""

import numpy as np


REGULARITY = "internal_bend_two_wave_period2_v1"
PLACEMENT = "sector_center_yaw_v1"
WAVENUMBERS = (1, 2)
FREQUENCIES_HZ = (0.25, 0.375)
DIRECTIONS = (1, -1)
TORQUE_NM_PER_WAVE = 0.0187
_SPATIAL_OMEGA = 2 * np.pi * np.asarray(WAVENUMBERS)
_SIGNED_OMEGA = np.asarray(DIRECTIONS) * 2 * np.pi * FREQUENCIES_HZ


def body_torques_z(joint_material_s, time_s, phases_rad):
    """Apply each joint torque to the child and its negative to the parent."""
    spatial = np.multiply.outer(_SPATIAL_OMEGA, joint_material_s)
    angles = spatial - (_SIGNED_OMEGA * time_s)[:, None] + np.asarray(phases_rad)[:, None]
    joint = np.sin(angles).sum(axis=0) * TORQUE_NM_PER_WAVE
    body = np.zeros(joint.size + 1)
    body[:-1] -= joint
    body[1:] += joint
    return body
