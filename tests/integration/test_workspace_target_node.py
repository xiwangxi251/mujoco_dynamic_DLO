"""Workspace eligibility, material identity and curriculum integration regressions."""
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig, GraspState
from panda_cable_grasp.rl.environment import RLConfig, make_rl_env
from panda_cable_grasp.rl.train import parse_args, make_configured_env, StrictSuccessEvalCallback
from panda_cable_grasp.rl.evaluate import parse_args as eval_args, _episode_row, EpisodeDiagnostics
from panda_cable_grasp.rl.workspace import (
    WorkspaceMask, NoWorkspaceTarget, WorkspaceCurriculumCallback,
    WORKSPACE_STAGES, WORKSPACE_SCENE_FAMILIES, prepare_workspace_entry, workspace_stages,
)


@pytest.fixture
def mask_path(tmp_path):
    path = tmp_path / 'workspace.npz'
    np.savez(path, xs=np.arange(0., 1.51, .1), ys=np.arange(-1., 1.01, .1),
             interior=np.ones((21, 16), bool))
    return path


def make(mask_path, **kwargs):
    return make_rl_env(robot='nero', action_mode='task_space_vertical_down',
                       scenario_names=['cable_static_v1'], episode_seconds=.04,
                       target_workspace=mask_path, workspace_entry_seconds=0.,
                       rl_config=RLConfig(target_node_task=True, lift_only_mode_enabled=True), **kwargs)


def test_mask_uses_xy_grid_and_height_band(mask_path):
    mask = WorkspaceMask(mask_path)
    np.testing.assert_array_equal(mask.contains([[.75, 0, .01], [2, 0, .01],
                                               [.75, 0, .11], [.75, 0, -.006]]),
                                  [True, False, False, False])
    assert len(mask.manifest()['sha256']) == 64


def test_legacy_rectangle_includes_exact_corners_and_rejects_outside():
    from panda_cable_grasp.env.workspace_geometry import LEGACY_RECTANGLE_WORKSPACE
    mask=WorkspaceMask(LEGACY_RECTANGLE_WORKSPACE)
    corners=[[x,y,z] for x in (.60,.84) for y in (-.22,.30) for z in (-.005,.10)]
    assert np.all(mask.contains(corners))
    assert not np.any(mask.contains([[.60-1e-6,0,.01],[.84+1e-6,0,.01],
                                     [.70,-.22-1e-6,.01],[.70,.30+1e-6,.01],
                                     [.70,0,-.005-1e-6],[.70,0,.10+1e-6]]))
    assert np.all(mask.mask) and mask.mask.shape==(13,6)


def test_default_sector_includes_curved_boundaries_and_excludes_hole_and_bbox_corners():
    from panda_cable_grasp.rl.workspace import DEFAULT_TARGET_WORKSPACE
    mask=WorkspaceMask(DEFAULT_TARGET_WORKSPACE)
    def point(radius,angle,z=.014):
        a=np.radians(angle)
        return [.35+radius*np.cos(a),radius*np.sin(a),z]
    assert np.all(mask.contains([point(r,a,z) for r in (.28,.56) for a in (-30.,0.,70.) for z in (-.005,.10)]))
    outside=[point(.28-1e-6,0),point(.56+1e-6,0),point(.4,-30.-1e-6),
             point(.4,70.+1e-6),point(.4,0,-.005-1e-6),point(.4,0,.10+1e-6),
             [.35,0,.014],[.9,.5,.014],[.5,-.25,.014]]
    assert not np.any(mask.contains(outside))
    assert np.all(mask.contains([point(.4,35),point(.56,0)]))
    assert mask.manifest()['membership']=='analytic'


@pytest.mark.parametrize('axes,shape', [([0, .1, .3], (2, 3)), ([0, 0], (2, 2)),
                                      ([0, .1], (3, 2))])
def test_invalid_grid_is_rejected(tmp_path, axes, shape):
    path = tmp_path / 'bad.npz'
    np.savez(path, xs=axes, ys=[0, .1], interior=np.ones(shape))
    with pytest.raises(ValueError):
        WorkspaceMask(path)


def attach(callback):
    vec = Mock()
    callback.model = SimpleNamespace(get_env=lambda: vec, logger=Mock())
    return vec


def test_curriculum_two_of_three_and_saved_history(tmp_path):
    names = WORKSPACE_SCENE_FAMILIES['cable_motion_v1']
    path = tmp_path / 'state.json'
    callback = WorkspaceCurriculumCallback(names, path)
    attach(callback)
    passed = dict(first_grasp_correct_rate=.60, success_rate=.40)
    failed = dict(first_grasp_correct_rate=.59, success_rate=.90)
    callback.observe_evaluation(passed)
    callback.observe_evaluation(failed)
    assert callback.stage_index == 0
    resumed = WorkspaceCurriculumCallback(names, path, resume=True)
    attach(resumed)
    resumed.observe_evaluation(passed)
    assert resumed.stage_index == 1 and resumed.history == []
    assert json.loads(path.read_text())['last_evaluation']['stage'] == 0
    assert WorkspaceCurriculumCallback(names, path).stage_index == 0
    for stage, (_, weights, difficulty) in enumerate(workspace_stages(names)):
        resumed.restore_phase(stage)
        assert abs(sum(weights)-1.) < 1e-12
        vec = Mock()
        resumed.configure_evaluation_env(vec)
        vec.env_method.assert_any_call('set_training_scenario_distribution', tuple(names), weights)
        vec.env_method.assert_any_call('set_motion_difficulty', difficulty)


def test_e7_rejects_conditioned_target_resets(mask_path):
    with pytest.raises(ValueError, match="E7 target task forbids"):
        make(mask_path)
