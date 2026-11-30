"""Contract checks for accepted demonstrations and benchmark defaults."""
import json

from panda_cable_grasp.dataset.index import accepted_trajectories
from panda_cable_grasp.diffusion_policy.config import DiffusionPolicyConfig
from panda_cable_grasp.rl.pointcloud import PointCloudObservationConfig


def test_collection_index_excludes_failed_attempts(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({
        "schema": "benchmark_v2_demo_v1",
        "episodes": [
            {"success": False, "seed": 1, "directory": "episodes/failed"},
            {"success": True, "seed": 2, "directory": "episodes/succeeded"},
        ],
    }), encoding="utf-8")
    assert accepted_trajectories(tmp_path) == [
        (tmp_path / "episodes/succeeded/episode_2.npz").resolve()
    ]


def test_fairness_defaults():
    pointcloud = PointCloudObservationConfig()
    assert (pointcloud.camera_update_steps, pointcloud.sensor_delay_steps) == (1, 0)
    visual = DiffusionPolicyConfig()
    assert (visual.image_width, visual.image_height) == (160, 120)
    assert (visual.crop_width, visual.crop_height) == (160, 120)


def test_ppo_episode_print_uses_recorded_time(capsys):
    from panda_cable_grasp.rl.evaluate import print_episode

    info = dict(success=False, target_distance=0.2, grasped_body_id=None,
                pinch_confirmed=False, secured_grasp=False, ever_grasped=False,
                finger_aperture=0.08, grasp_lift_delta=0.0,
                strict_success_hold=0.0, lifted_fraction=0.0, max_z=0.0)
    print_episode(1, 0.0, 25, info, 1.0)
    assert "steps=25 sim_time=1.000s" in capsys.readouterr().out
