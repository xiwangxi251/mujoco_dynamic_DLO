"""Hide gripper geometry while building an observation render scene."""

from contextlib import contextmanager

import mujoco
import numpy as np


GRIPPER_RENDER_GROUP = 4
NERO_GRIPPER_MESHES = frozenset(
    {"gripper_flange", "gripper_base", "gripper_link1", "gripper_link2"}
)
PANDA_GRIPPER_BODIES = frozenset({"hand", "left_finger", "right_finger"})


def gripper_geom_ids(model: mujoco.MjModel) -> list[int]:
    ids = []
    for geom_id in range(model.ngeom):
        body_name = model.body(int(model.geom_bodyid[geom_id])).name
        if body_name in PANDA_GRIPPER_BODIES:
            ids.append(geom_id)
            continue
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_name = model.mesh(int(model.geom_dataid[geom_id])).name
        if mesh_name in NERO_GRIPPER_MESHES:
            ids.append(geom_id)
    return ids


class GripperVisibilityToggle:
    """Temporarily move gripper geometry to a disabled render group."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.geom_ids = np.asarray(gripper_geom_ids(model), dtype=np.int64)
        if not self.geom_ids.size:
            raise RuntimeError("No gripper geometry found in this model")
        self._model = model

    @contextmanager
    def hidden(self):
        groups = self._model.geom_group
        previous = groups[self.geom_ids].copy()
        groups[self.geom_ids] = GRIPPER_RENDER_GROUP
        try:
            yield
        finally:
            groups[self.geom_ids] = previous
