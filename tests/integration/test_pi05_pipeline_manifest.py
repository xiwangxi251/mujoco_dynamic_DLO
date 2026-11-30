"""The saved pi0.5 contract must describe the adapter used by its episodes."""

from dataclasses import asdict
import json
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from panda_cable_grasp.cli import run_pi05
from panda_cable_grasp.env.control_pipeline import CONTROL_PIPELINES, validate_snapshot


@pytest.mark.parametrize("robot", ["nero", "panda"])
@pytest.mark.parametrize("pipeline", CONTROL_PIPELINES)
def test_manifest_matches_episode_adapter_contract(tmp_path, monkeypatch, robot, pipeline):
    """Exercise manifest export and a real short episode without a policy server.

    Camera/video I/O is stubbed: this tests configuration provenance, not a
    learned policy or its success rate. Environment and adapter are real.
    """
    snapshots = []
    adapter_type = run_pi05.DynamicVLATaskSpaceAdapter

    def capture_adapter(env, config):
        adapter = adapter_type(env, config)
        snapshots.append(env.control_pipeline_configuration())
        return adapter

    class Policy:
        def __init__(self, **kwargs):
            pass

        def get_server_metadata(self):
            return {"test_policy": True}

        def infer(self, observation):
            return {"actions": np.array([[.5, 0., .3, np.pi, 0., 0., 1.]])}

    class Recorder:
        def __init__(self, *args, **kwargs):
            pass

        def capture_initial(self):
            pass

        def record_step(self, *args, **kwargs):
            pass

        def finish(self, metadata):
            return SimpleNamespace(relative_to=lambda root: {})

        def close(self):
            pass

    package = ModuleType("openpi_client")
    client = ModuleType("openpi_client.websocket_client_policy")
    client.WebsocketClientPolicy = Policy
    monkeypatch.setitem(sys.modules, "openpi_client", package)
    monkeypatch.setitem(sys.modules, client.__name__, client)
    monkeypatch.setattr(run_pi05, "DynamicVLATaskSpaceAdapter", capture_adapter)
    monkeypatch.setattr(run_pi05, "EpisodeRecorder", Recorder)
    monkeypatch.setattr(run_pi05, "_observation", lambda env, instruction: {})
    with patch("sys.argv", [
        "run_pi05", "--checkpoint", "test-only", "--robot", robot,
        "--control-pipeline", pipeline, "--scenarios", "cable_two_wave_deformation_v1",
        "--trials", "1", "--episode-seconds", ".04", "--max-steps", "1",
        "--output", str(tmp_path), "--run-name", "manifest-test",
    ]):
        args = run_pi05.parse_args()
    run_dir = run_pi05.run(args)
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    contract = manifest["control_pipeline_configs"]["cable_two_wave_deformation_v1"]

    assert len(snapshots) == 2  # Model export and the real episode constructor.
    assert contract == snapshots[0] == snapshots[1]
    assert contract["layers"]["strategy_input"] == "dynamicvla_pose"
    expected_adapter = json.loads(json.dumps(asdict(run_pi05.DynamicVLAAdapterConfig())))
    assert contract["layers"]["adapter"] == expected_adapter
    assert validate_snapshot(contract) == contract
    assert (run_dir / "models" / "cable_two_wave_deformation_v1.mjb").is_file()
