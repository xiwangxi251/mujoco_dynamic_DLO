import unittest
from types import SimpleNamespace
import hashlib
from collections import deque
from pathlib import Path
import tempfile
import numpy as np

from panda_cable_grasp.rl.environment import RLConfig
from panda_cable_grasp.rl.target_e7 import Enhanced7Target, TargetAdaptationCurriculum, curriculum_layout, PROFILE
from panda_cable_grasp.rl.environment import make_rl_env
from panda_cable_grasp.rl.action_workspace import DEFAULT_ACTION_WORKSPACE


class TargetE7Tests(unittest.TestCase):
    def test_profile_is_explicit_and_ordinary_default_unchanged(self):
        ordinary = RLConfig(ordinary_reward_profile='session_height_v1', lift_only_mode_enabled=True)
        self.assertEqual(ordinary.reward_slip, 0.)
        target = RLConfig(target_node_task=True, target_reward_profile=PROFILE,
                          ordinary_reward_profile='session_height_v1', lift_only_mode_enabled=True)
        self.assertEqual(target.reward_slip, ordinary.reward_slip)
        with self.assertRaises(ValueError):
            RLConfig(target_node_task=True, ordinary_reward_profile='session_height_v1')

    def test_xy_population_does_not_apply_tcp_height_or_body_id(self):
        goal = Enhanced7Target.__new__(Enhanced7Target)
        goal.base = SimpleNamespace(cable_ids=[4, 7, 9], data=SimpleNamespace(xpos=np.zeros((10, 3))))
        goal.base.data.xpos[[4, 7, 9]] = [[.7, 0, -.01], [.7, 0, .6], [.1, 0, .01]]
        goal.wrapper = SimpleNamespace(_action_workspace=SimpleNamespace(
            center=np.array([.35, 0]), cells=np.array([[.28, .56, -30, 70, .005, .2]])))
        self.assertEqual(goal.inside_xy().tolist(), [True, True, False])

    def test_success_requires_material_retention_and_identity(self):
        goal = Enhanced7Target.__new__(Enhanced7Target)
        goal.base = SimpleNamespace(model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)),
            config=SimpleNamespace(success_hold_seconds=.8), grasp_confirmed=False)
        goal.first_grasp_index = None
        goal.any_hold, goal.any_success = 0., False
        goal.any_qualified_hold, goal.any_qualified_success = 0., False
        goal.target_ever_pinched = False
        goal.material_holding = lambda: False
        goal.matches = lambda: True
        for _ in range(401): self.assertFalse(goal.qualify(True))
        self.assertTrue(goal.any_success)
        self.assertFalse(goal.any_qualified_success)
        goal.material_holding = lambda: True
        goal.matches = lambda: False
        for _ in range(401): self.assertFalse(goal.qualify(True))
        self.assertTrue(goal.any_qualified_success)
        goal.matches = lambda: True
        self.assertTrue(goal.qualify(True))

    def test_three_phase_mixes_and_difficulties(self):
        family = 'cable_x075_fixed080_collision_v1'
        for phase, count in [(0, 2), (1, 7), (2, 7)]:
            mix, difficulty = curriculum_layout(family, phase)
            self.assertEqual(len(mix), count)
            self.assertAlmostEqual(sum(mix.values()), 1.)
            if phase == 2:
                self.assertTrue(all(.08 <= p <= .30 for p in mix.values()))
            self.assertTrue(all(v in (0., 1.) for v in difficulty.values()))

    def test_wrong_target_adds_no_event_penalty(self):
        goal = Enhanced7Target.__new__(Enhanced7Target)
        goal.matches = lambda: False
        goal.wrong_count, goal.previous_wrong = 0, False
        components = {}
        goal.finish_reward(components, dict(pinch_confirmed=True, secured_grasp=True))
        self.assertEqual(components['reward_wrong_target_grasp'], 0.)
        self.assertFalse(goal.previous_match)
        self.assertFalse(goal.previous_secured)
        self.assertEqual(goal.wrong_count, 1)

    def test_real_reward_wrong_node_cannot_earn_lift_progress(self):
        cfg = RLConfig(target_node_task=True, target_reward_profile=PROFILE,
            ordinary_reward_profile='session_height_v1', lift_only_mode_enabled=True,
            action_workspace_path=str(DEFAULT_ACTION_WORKSPACE),
            action_workspace_sha256=hashlib.sha256(DEFAULT_ACTION_WORKSPACE.read_bytes()).hexdigest())
        env = make_rl_env(robot='nero', action_mode='task_space_vertical_down',
            control_pipeline='enhanced7_continuous_v1', scenario_names=['id_static'], rl_config=cfg)
        try:
            _, info = env.reset(seed=81)
            env.goal.matches = lambda: False
            env.goal.reward_holding = lambda: False
            env.data.xpos[env.base_env.cable_ids, 2] += .10
            info.update(success_lifted_fraction=.1, success_highest_node_z=.15)
            status=env._empty_grasp_status()
            _, components=env._reward(np.zeros(5), False, info, status)
            self.assertEqual(components['reward_lift_progress'], 0.)
            self.assertEqual(components['reward_cable_lift_progress'], 0.)
            env.goal.matches = lambda: True
            env.goal.reward_holding = lambda: True
            env.data.xpos[env.base_env.cable_ids, 2] += .02
            info.update(success_lifted_fraction=.2, success_highest_node_z=.17)
            _, components=env._reward(np.zeros(5), False, info, status)
            self.assertGreater(components['reward_lift_progress'], 0.)
            self.assertGreater(components['reward_cable_lift_progress'], 0.)
            env.goal.matches = lambda: False
            env.goal.reward_holding = lambda: False
            _, components=env._reward(np.zeros(5), False, info, status)
            self.assertLess(components['reward_lift_progress'], 0.)
        finally:
            env.close()

    def test_course_transitions_adapts_on_target_success_and_restores(self):
        class FakeVector:
            num_envs=1
            def env_method(self, *args): self.applied=args
        vector=FakeVector()
        model=SimpleNamespace(get_env=lambda:vector)
        family='cable_x075_fixed080_collision_v1'
        with tempfile.TemporaryDirectory() as directory:
            callback=TargetAdaptationCurriculum(Path(directory),family)
            callback.model=model
            callback.num_timesteps=0
            callback._on_training_start()
            for name in callback.weights:
                callback.queues[name]=deque([dict(success=1,loaded=1,secured=1)]*100,maxlen=100)
            callback.num_timesteps=199_999
            callback._on_rollout_end()
            self.assertEqual(callback.phase,0)
            callback.num_timesteps=200_000
            callback._on_rollout_end()
            self.assertEqual(callback.phase,1)
            for name in callback.weights:
                callback.queues[name]=deque([dict(success=1,loaded=1,secured=1)]*50,maxlen=100)
            callback.num_timesteps=700_000
            callback._on_rollout_end()
            self.assertEqual(callback.phase,2)
            before=callback.weights.copy()
            for i,name in enumerate(callback.weights):
                callback.queues[name]=deque([dict(success=int(i!=0),loaded=1,secured=1)]*100,maxlen=100)
            callback.num_timesteps=1_200_000
            callback._on_rollout_end()
            self.assertTrue(all(abs(callback.weights[n]-before[n])<=.03000001 for n in before))
            self.assertAlmostEqual(sum(callback.weights.values()),1.)
            callback._on_training_end()
            restored=TargetAdaptationCurriculum(Path(directory),family)
            restored.model=model
            restored.num_timesteps=callback.num_timesteps
            restored._on_training_start()
            self.assertEqual(restored.phase,2)
            self.assertEqual(restored.weights,callback.weights)
            self.assertEqual(restored.rates,callback.rates)
            self.assertEqual(restored.next_update,callback.next_update)
            self.assertEqual(len(restored.queues[next(iter(before))]),100)
            restored._on_training_end()


if __name__ == '__main__': unittest.main()
