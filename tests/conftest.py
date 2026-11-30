"""Local fixture for the starting shapes used by the core registry."""

import json

import numpy as np
import pytest

from panda_cable_grasp.scenarios.registry import SHAPE_BANK_NAME


@pytest.fixture(autouse=True, scope="session")
def core_shape_bank(tmp_path_factory):
    output = tmp_path_factory.mktemp("benchmark-assets")
    folder = output / "motion_banks"
    folder.mkdir()
    seeds = np.unique(np.r_[np.arange(512), np.arange(20260804, 20261104)])
    x = .35 + .02 * np.arange(40)
    curve = np.column_stack((x, .05 * np.sin(9. * x)))
    np.savez(
        folder / f"{SHAPE_BANK_NAME}.npz",
        format_version=1,
        meta_json=json.dumps({"cable_discretization": "spacing_020_v1"}),
        seeds=seeds,
        positions_xy=np.broadcast_to(curve, (len(seeds), 3, 40, 2)),
        valid_steps=np.full(len(seeds), 3),
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("PANDA_CABLE_OUTPUT_ROOT", str(output))
        yield folder
