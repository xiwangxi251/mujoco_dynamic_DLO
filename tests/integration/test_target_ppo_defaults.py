import json
import numpy as np
import pytest
from unittest.mock import patch
from panda_cable_grasp.rl.train import parse_args, make_configured_env, rl_config_from_args
from panda_cable_grasp.rl.environment import RLConfig
from panda_cable_grasp.rl.evaluate import parse_args as evaluation_args
from panda_cable_grasp.rl.workspace import WORKSPACE_SCENE_FAMILIES


def test_target_training_enables_validated_stack_and_six_core_scenes_by_default():
    with patch('sys.argv', ['train', '--target-node-task']):
        args = parse_args()
    assert args.robot == 'nero'
    assert args.action_mode == 'task_space_vertical_down'
    assert args.controller_profile == 'enhanced7_continuous_v1'
    assert args.table_execution_guard
    assert args.disable_table_finger_collision_filter
    assert args.target_reward_profile == 'session_target_e7_v1'
    assert args.ordinary_reward_profile == "session_height_v1"
    assert args.target_workspace is None
    assert args.action_workspace.is_file()
    assert args.workspace_scene_family == 'cable_motion_v1'
    assert tuple(args.training_scenario_names) == tuple(args.eval_scenario_names) == WORKSPACE_SCENE_FAMILIES['cable_motion_v1']
    assert len(args.training_scenario_names) == 6


def test_non_target_training_shares_execution_defaults_without_changing_task():
    with patch('sys.argv', ['train']):
        args = parse_args()
    assert (args.robot, args.action_mode, args.controller_profile) == (
        'nero', 'task_space_vertical_down', 'enhanced7_continuous_v1')
    assert args.table_execution_guard
    assert args.disable_table_finger_collision_filter
    assert args.execution_defaults_source == 'fresh_default:nero'
    assert not args.target_node_task
    assert args.target_workspace is None
    assert args.workspace_scene_family is None
    assert args.eval_freq == args.eval_workers == 0
    assert args.target_reward_profile is None
    assert args.ordinary_reward_profile == 'session_height_v1'
    assert RLConfig().ordinary_reward_profile == 'session_height_v1'
    assert not RLConfig().lift_only_mode_enabled
    assert RLConfig(target_node_task=True, lift_only_mode_enabled=True).ordinary_reward_profile == "session_height_v1"


@pytest.mark.parametrize('robot', ['nero', 'panda'])
def test_fresh_default_selects_lift_geometry_in_the_actual_environment(robot):
    from panda_cable_grasp.env.environment import PUBLIC_SUCCESS_LIFT_GEOMETRY_VERSION

    with patch('sys.argv', ['train', '--robot', robot]):
        args = parse_args()
    env = make_configured_env(args, seed=17, scenario_names=('cable_static_v1',))
    try:
        env.reset(seed=17)
        assert env.base_env.config.public_success_version == PUBLIC_SUCCESS_LIFT_GEOMETRY_VERSION
        assert env.rl_config.lift_only_mode_enabled
        assert not env.rl_config.ik_acceleration_constraints_enabled
    finally:
        env.close()


@pytest.mark.parametrize('saved', [False, True, 'missing'])
def test_lift_only_reference_retains_saved_or_historical_mode(tmp_path, saved):
    reference = tmp_path/'reference.json'
    values = {} if saved == 'missing' else {'lift_only_mode_enabled': saved}
    reference.write_text(json.dumps({'rl_config': values}))
    with patch('sys.argv', ['train', '--rl-config-file', str(reference)]):
        args = parse_args()
    assert rl_config_from_args(args).lift_only_mode_enabled is (saved is True)
    with patch('sys.argv', ['train', '--rl-config-file', str(reference), '--lift-only-mode']):
        args = parse_args()
    assert rl_config_from_args(args).lift_only_mode_enabled


def test_panda_override_selects_shared_enhanced_execution():
    with patch('sys.argv', ['train', '--robot', 'panda']):
        args = parse_args()
    assert args.robot == 'panda' and args.controller_profile == 'enhanced7_continuous_v1'
    assert args.table_execution_guard


def test_non_target_defaults_reach_physical_execution(tmp_path):
    with patch('sys.argv', ['train', '--training-scenarios', 'cable_static_v1',
                           '--curriculum-stage-steps', '0', '--output', str(tmp_path/'run')]):
        args = parse_args()
    env = make_configured_env(args, seed=81, scenario_names=args.training_scenario_names)
    try:
        assert env.rl_config.ordinary_reward_profile == 'session_height_v1'
        assert env.rl_config.arm_acceleration_limits_enabled is False
        assert env.rl_config.translation_delta_scale == .036
        assert env.rl_config.yaw_delta_scale == .160
        assert env.rl_config.yaw_control_mode == 'instantaneous'
        assert env.base_env.config.arm_acceleration_limit_enabled is False
        observation, _ = env.reset(seed=81)
        assert observation.shape == (99,) and env.action_space.shape == (5,)
        env.data.time = env.base_env.arm_motion_start_time
        with patch.object(env, '_probe_table_finger_distance', side_effect=AssertionError('old filter called')):
            observation, reward, _, _, info = env.step(np.zeros(5))
        assert np.isfinite(observation).all() and np.isfinite(reward)
        assert info['table_execution_guard_enabled']
        assert info['table_execution_guard']['guard_steps'] == env.base_env.config.frame_skip
        assert not info['table_finger_collision_avoidance_enabled']
    finally:
        env.close()


def test_explicit_scenario_does_not_get_replaced_by_default_family():
    with patch('sys.argv', ['train', '--target-node-task', '--training-scenarios', 'cable_static_v1',
                           '--curriculum-stage-steps', '0']):
        args = parse_args()
    assert args.workspace_scene_family is None
    assert args.training_scenario_names == ['cable_static_v1']


def test_saved_workspace_relocation_preserves_both_sector_and_legacy_rectangle(tmp_path):
    from panda_cable_grasp.env.workspace_geometry import DEFAULT_TARGET_WORKSPACE, LEGACY_RECTANGLE_WORKSPACE
    from panda_cable_grasp.rl.workspace import WorkspaceMask
    for original in (DEFAULT_TARGET_WORKSPACE, LEGACY_RECTANGLE_WORKSPACE):
        workspace=WorkspaceMask(original).manifest()
        workspace['path']='/unavailable_server/original_workspace.npz'
        (tmp_path/'training_config.json').write_text(json.dumps(dict(target_node_task=True,
            robot='nero',target_workspace=workspace,workspace_curriculum=False,
            controller_profile='enhanced7_continuous_v1',table_execution_guard_enabled=True)))
        with patch('sys.argv',['eval','--model',str(tmp_path/'checkpoint.zip')]):
            args=evaluation_args()
        assert args.target_workspace==original
        assert WorkspaceMask(args.target_workspace).sha256==workspace['sha256']
