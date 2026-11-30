"""Geometry primitives for the benchmark rule policy.

The material-distance clearance and cost follow the selector experiment in
``tools/rl/joint_selector_env.py``. They do not mutate the environment.
"""
import numpy as np


def clearance(xyz):
    """Distance from each node to cable segments >= 0.10 m away in arc length."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 2:
        raise ValueError("expected at least two 3D cable nodes")
    vectors = np.diff(xyz, axis=0)
    length = np.linalg.norm(vectors, axis=1)
    axis = vectors / np.maximum(length[:, None], 1e-12)
    arc = np.r_[0., np.cumsum(length)]
    diff = xyz[:, None, :] - xyz[None, :-1, :]
    projection = np.einsum('nki,ki->nk', diff, axis)
    prefix = np.minimum(length, arc[:, None] - .10 - arc[:-1])
    suffix = np.maximum(0., arc[:, None] + .10 - arc[:-1])
    lo = np.clip(projection, 0., np.maximum(0., prefix))
    hi = np.clip(projection, np.minimum(length, suffix), length)
    d1 = np.linalg.norm(diff - lo[..., None] * axis, axis=-1)
    d2 = np.linalg.norm(diff - hi[..., None] * axis, axis=-1)
    d1[prefix < 0.] = np.inf
    d2[suffix > length] = np.inf
    return np.minimum(d1, d2).min(axis=1)


def select_target(xyz, tcp, robot_xy, workspace, current, *, initial=False, margin=.015):
    """Select an in-sector node with the original geometric cost and hysteresis.

    Return the current index when no node is in the workspace. The XY mask is
    intentionally independent of TCP height, as in the reference selector.
    """
    xyz = np.asarray(xyz, dtype=float)
    n = len(xyz)
    index = np.arange(n)
    if not 0 <= current < n:
        raise ValueError('current target outside cable')
    xy = xyz[:, :2] - workspace.center
    radius = np.linalg.norm(xy, axis=1)
    angle = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    cells = workspace.cells
    inside = np.any((radius[:, None] >= cells[:, 0] - 1e-10)
                    & (radius[:, None] <= cells[:, 1] + 1e-10)
                    & (angle[:, None] >= cells[:, 2] - 1e-10)
                    & (angle[:, None] <= cells[:, 3] + 1e-10), axis=1)
    candidates = np.flatnonzero(inside)
    if not len(candidates):
        return int(current)
    before = xyz - xyz[np.maximum(0, index - 1)]
    after = xyz[np.minimum(n - 1, index + 1)] - xyz
    tangent = before + after
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
    a, b = np.linalg.norm(before, axis=1), np.linalg.norm(after, axis=1)
    bend = np.arccos(np.clip(np.sum(before * after, axis=1) / np.maximum(a * b, 1e-12), -1., 1.))
    curve = np.clip(bend / np.maximum((a + b) * .5 * 25., 1e-12), 0., 1.)
    radial = xyz[:, :2] - np.asarray(robot_xy)
    cosine = np.abs(np.sum(tangent[:, :2] * radial, axis=1)) / np.maximum(
        np.linalg.norm(tangent[:, :2], axis=1) * np.linalg.norm(radial, axis=1), 1e-12)
    angle_cost = np.arccos(np.clip(cosine, 0., 1.)) / (np.pi / 2)
    r0, r1, a0, a1, _, _ = cells[0]
    center_angle = np.deg2rad((a0 + a1) / 2)
    center = workspace.center + (r0 + r1) / 2 * np.array([np.cos(center_angle), np.sin(center_angle)])
    cost = (np.linalg.norm(xyz - tcp, axis=1)
            + .05 * np.clip(1 - np.minimum(clearance(xyz), .25) / .07, 0, 1)
            + .02 * curve + .02 * angle_cost + .10 * np.linalg.norm(xyz[:, :2] - center, axis=1))
    best = int(candidates[np.argmin(cost[candidates])])
    return best if initial or not inside[current] or cost[current] - cost[best] > margin else int(current)
