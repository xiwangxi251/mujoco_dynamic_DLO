"""Whole-cable boundary reward during contact and its trailing time window."""
import mujoco
import numpy as np


def signed_sector_distance(xy, center, cell):
    inner, outer, low, high = cell[:4]
    low, high = np.deg2rad([low, high])
    delta = np.asarray(xy) - center
    radius = np.linalg.norm(delta)
    angle = np.arctan2(delta[1], delta[0])
    phi = np.clip(angle, low, high)
    direction = np.array([np.cos(phi), np.sin(phi)])
    candidates = [inner * direction, outer * direction]
    for theta in (low, high):
        unit = np.array([np.cos(theta), np.sin(theta)])
        candidates.append(np.clip(delta @ unit, inner, outer) * unit)
    distance = min(np.linalg.norm(delta - point) for point in candidates)
    inside = inner <= radius <= outer and low <= angle <= high
    return float(distance if inside else -distance)


class ContactBoundaryReward:
    def __init__(self, base, workspace, config):
        if workspace is None or len(workspace.cells) != 1:
            raise ValueError('Contact boundary reward requires one annular workspace sector')
        self.base = base
        self.workspace = workspace
        self.coefficient = config.contact_boundary_reward_per_m
        self.memory = config.contact_boundary_memory_seconds
        self.scenes = set(config.contact_boundary_scene_names)
        self.kinematics = mujoco.MjData(base.model)
        self.force = np.zeros(6)
        self.enabled = False

    def margin(self):
        base = self.base
        self.kinematics.qpos[:] = base.data.qpos
        mujoco.mj_kinematics(base.model, self.kinematics)
        center = np.average(self.kinematics.xipos[base.cable_ids, :2],
                            weights=base.model.body_mass[base.cable_ids], axis=0)
        return signed_sector_distance(center, self.workspace.center, self.workspace.cells[0])

    def reset(self):
        self.enabled = self.base.config.scenario_name in self.scenes
        self.last_contact = float('-inf')
        self.contact = False
        self.previous_margin = self.margin() if self.enabled else 0.

    def begin_step(self):
        self.contact = False

    def observe_physics(self):
        if not self.enabled or self.contact:
            return
        base = self.base
        for contact_id in range(base.data.ncon):
            contact = base.data.contact[contact_id]
            g1, g2 = int(contact.geom1), int(contact.geom2)
            gripper_cable = (
                g1 in base.gripper_contact_geom_ids
                and int(base.model.geom_bodyid[g2]) in base.cable_set
            ) or (
                g2 in base.gripper_contact_geom_ids
                and int(base.model.geom_bodyid[g1]) in base.cable_set
            )
            if gripper_cable and contact.efc_address >= 0:
                mujoco.mj_contactForce(base.model, base.data, contact_id, self.force)
                if self.force[0] > 0.:
                    self.contact = True
                    return

    def update(self):
        if not self.enabled:
            return 0., dict(boundary_contact=False, boundary_window_active=False)
        now = float(self.base.data.time)
        if self.contact:
            self.last_contact = now
        active = now - self.last_contact <= self.memory + 1e-9
        margin = self.margin()
        reward = self.coefficient * (margin - self.previous_margin) if active else 0.
        self.previous_margin = margin
        return float(reward), dict(
            boundary_contact=self.contact, boundary_window_active=active,
            boundary_margin_m=margin,
            boundary_window_remaining_s=max(0., self.memory - (now - self.last_contact)),
        )
