import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from panda_cable_grasp.env.sector_placement import STATIC_SECTOR
from panda_cable_grasp.rl.action_workspace import (
    ActionWorkspace, DEFAULT_ACTION_WORKSPACE, REGULAR_ACTION_WORKSPACE,
    LEGACY_ACTION_WORKSPACE, load_action_workspace,
)


def polar(radius, angle, height):
    theta = np.radians(angle)
    return np.r_[np.asarray(STATIC_SECTOR.center)+radius*np.array([np.cos(theta), np.sin(theta)]), height]


@pytest.mark.parametrize('height', [.005, .0275, .05, .075, .1, .125, .15, .175, .2])
def test_every_height_matches_the_actual_scene_sector(height):
    workspace = ActionWorkspace(DEFAULT_ACTION_WORKSPACE)
    assert workspace.metadata['version'] == 'task_annular_sector_v1'
    rng = np.random.default_rng(21)
    xy = rng.uniform([.1, -.5], [1.1, .7], size=(300, 2))
    boundaries = np.array([polar(r, a, height)[:2]
        for r in (.28, .56) for a in (-30., 0., 70.)])
    xy = np.vstack((xy, boundaries))
    expected = STATIC_SECTOR.contains_xy(xy)
    assert [workspace.contains([*p, height]) for p in xy] == expected.tolist()
    assert workspace.contains(polar(.55, 65, height))
    assert workspace.contains(polar(.3, -25, height))
    assert not workspace.contains(polar(.24, 0, height))
    assert not workspace.contains(polar(.4, 75, height))


def test_height_bounds_and_curved_hole_remain_enforced():
    workspace = ActionWorkspace(DEFAULT_ACTION_WORKSPACE)
    for z in (.0049, .2001):
        assert not workspace.contains(polar(.4, 20, z))
    # Both endpoints are admitted, but the connecting chord crosses the hole.
    start, end = polar(.30, -25, .1), polar(.30, 65, .1)
    assert workspace.contains(start) and workspace.contains(end)
    assert not workspace.contains((start+end)/2)
    request = end-start
    executed = workspace.constrain(start, request)
    assert np.linalg.norm(executed) < np.linalg.norm(request)
    assert all(workspace.contains(start+t*executed) for t in np.linspace(0, 1, 101))


@pytest.mark.parametrize('original', [DEFAULT_ACTION_WORKSPACE, REGULAR_ACTION_WORKSPACE, LEGACY_ACTION_WORKSPACE])
def test_saved_map_relocation_keeps_content_identity(original):
    digest = hashlib.sha256(original.read_bytes()).hexdigest()
    restored = load_action_workspace('/unavailable_host/original.json', digest)
    assert restored.path == original
    assert restored.sha256 == digest


def test_fresh_default_and_resumed_old_default_remain_separate(tmp_path):
    from panda_cable_grasp.rl.train import configure_action_workspace_default
    def args(**overrides):
        values = dict(action_workspace=None, disable_action_workspace=False, resume=None,
            rl_config_file=None, target_node_task=False, robot='nero',
            action_mode='task_space_vertical_down', controller_profile='enhanced6_bounded_dls_v1')
        return SimpleNamespace(**(values | overrides))
    fresh = args()
    configure_action_workspace_default(fresh)
    assert fresh.action_workspace == DEFAULT_ACTION_WORKSPACE
    checkpoint = tmp_path/'model.zip'
    for old in (REGULAR_ACTION_WORKSPACE, LEGACY_ACTION_WORKSPACE):
        config = dict(action_workspace=dict(path='/unavailable_host/old.json',
            sha256=hashlib.sha256(old.read_bytes()).hexdigest()))
        (tmp_path/'training_config.json').write_text(json.dumps(config))
        resumed = args(resume=checkpoint)
        configure_action_workspace_default(resumed)
        assert resumed.action_workspace == old
    (tmp_path/'training_config.json').write_text('{}')
    resumed = args(resume=checkpoint)
    configure_action_workspace_default(resumed)
    assert resumed.action_workspace is None
    for override in (dict(disable_action_workspace=True), dict(target_node_task=True),
                     dict(rl_config_file=tmp_path/'explicit.json')):
        configured = args(**override)
        configure_action_workspace_default(configured)
        assert configured.action_workspace is None
    explicit = args(action_workspace=REGULAR_ACTION_WORKSPACE)
    configure_action_workspace_default(explicit)
    assert explicit.action_workspace == REGULAR_ACTION_WORKSPACE
