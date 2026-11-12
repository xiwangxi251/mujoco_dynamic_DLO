import hashlib
import tempfile
import unittest
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from panda_cable_grasp.rl.environment import RLConfig, make_rl_env
from panda_cable_grasp.rl.action_workspace import DEFAULT_ACTION_WORKSPACE
from panda_cable_grasp.rl.target_selection import (
    SelectionTarget, PairedTargetResets, SelectionCurriculum, selection_layout)


class TargetSelectionTests(unittest.TestCase):
    def fake_goal(self):
        goal=SelectionTarget.__new__(SelectionTarget)
        goal.wrapper=SimpleNamespace(_gripper_closed=True,
            _grasp_center_position=lambda:np.zeros(3), _alignment_terms=lambda d,t:(1.,1.))
        goal.base=SimpleNamespace(config=SimpleNamespace(frame_skip=10),
            model=SimpleNamespace(opt=SimpleNamespace(timestep=.002)))
        goal.nearest=lambda p:(p,.01,p,0,0.)
        goal.material_holding=lambda:True
        goal.matches=lambda:False
        goal.wrong_count=0;goal.previous_wrong=False;goal.selection_phase=0
        goal.wrong_event_debit=goal.wrong_hold_debit=0.
        goal.was_wrong_holding=goal.wrong_release_paid=goal.first_capture_paid=False
        goal.capture_high_water=0.;goal.reached=False
        return goal

    def test_wrong_grasp_caps_no_approach_credit_and_release_no_farming(self):
        goal=self.fake_goal(); total=0.
        for _ in range(20):
            for _ in range(100):
                parts=dict(reward_reach_progress=1.,reward_alignment_progress=1.,
                    reward_lift_progress=0.,reward_cable_lift_progress=0.,reward_strict_hold=0.)
                goal.finish_reward(parts,dict(pinch_confirmed=True,secured_grasp=False))
                self.assertEqual(parts['reward_reach_progress'],0.)
                total+=sum(parts.values())
            goal.material_holding=lambda:False;goal.wrapper._gripper_closed=False
            parts=dict.fromkeys(parts,0.)
            goal.finish_reward(parts,dict(pinch_confirmed=False,secured_grasp=False))
            total+=sum(parts.values())
            goal.material_holding=lambda:True;goal.wrapper._gripper_closed=True
        self.assertAlmostEqual(goal.wrong_event_debit,4.)
        self.assertAlmostEqual(goal.wrong_hold_debit,1.)
        self.assertAlmostEqual(total,-4.5)

    def test_capture_paid_once_and_early_lift_scales_without_success_change(self):
        goal=self.fake_goal();goal.matches=lambda:True;goal.capture_high_water=.1
        for i in range(2):
            parts=dict(reward_reach_progress=1.,reward_alignment_progress=1.,
                reward_lift_progress=4.,reward_cable_lift_progress=4.,reward_strict_hold=4.,reward_success=25.)
            goal.finish_reward(parts,dict(pinch_confirmed=True,secured_grasp=True))
            self.assertEqual(parts['reward_first_target_capture'],2. if i==0 else 0.)
            self.assertEqual(parts['reward_lift_progress'],1.)
            self.assertEqual(parts['reward_success'],25.)

    def test_real_paired_resets_preserve_physics_change_only_goal_observation(self):
        cfg=RLConfig(target_node_task=True,target_reward_profile='session_target_e7_v1',
            ordinary_reward_profile='session_height_v1',lift_only_mode_enabled=True,
            target_selection_course=True,action_workspace_path=str(DEFAULT_ACTION_WORKSPACE),
            action_workspace_sha256=hashlib.sha256(DEFAULT_ACTION_WORKSPACE.read_bytes()).hexdigest())
        base=make_rl_env(robot='nero',action_mode='task_space_vertical_down',
            control_pipeline='enhanced7_continuous_v1',scenario_names=['id_static'],rl_config=cfg)
        env=PairedTargetResets(base,[81,82],123)
        try:
            observations=[];targets=[];states=[]
            for i in range(3):
                obs,info=env.reset(seed=123 if i==0 else None)
                observations.append(obs);targets.append(env.goal.index);states.append(env._state_hash())
                self.assertEqual(env.data.time,0.)
                for _ in range(2):env.step(np.zeros(5))
            self.assertEqual(len(set(states)),1)
            self.assertEqual(len(set(targets)),3)
            for obs in observations[1:]:np.testing.assert_array_equal(obs[:99],observations[0][:99])
            self.assertFalse(np.array_equal(observations[0][99:],observations[1][99:]))
            env.set_target_selection_phase(1)
            self.assertEqual(env.goal.selection_phase,0)
            env.reset()
            self.assertEqual(env.goal.selection_phase,1)
        finally:env.close()

    def test_same_phase_scene_or_strength_change_starts_new_pair(self):
        cfg=RLConfig(target_node_task=True,target_reward_profile='session_target_e7_v1',
            ordinary_reward_profile='session_height_v1',lift_only_mode_enabled=True,
            target_selection_course=True,action_workspace_path=str(DEFAULT_ACTION_WORKSPACE),
            action_workspace_sha256=hashlib.sha256(DEFAULT_ACTION_WORKSPACE.read_bytes()).hexdigest())
        names=('id_static','id_rigid_l1_nominal')
        base=make_rl_env(robot='nero',action_mode='task_space_vertical_down',
            control_pipeline='enhanced7_continuous_v1',scenario_names=names,rl_config=cfg)
        env=PairedTargetResets(base,[81,82],123)
        try:
            env.set_target_selection_phase(2)
            env.set_rollout_curriculum(2,names,(1.,0.),dict(zip(names,(0.,1.))))
            env.reset(seed=123)
            old_pair=env.pair_id
            env.set_rollout_curriculum(2,names,(0.,1.),dict(zip(names,(0.,1.))))
            env.reset()
            self.assertEqual(env.pair_id,old_pair+1)
            self.assertEqual(env.base_env.config.scenario_name,names[1])
            old_pair=env.pair_id
            env.set_rollout_curriculum(2,names,(0.,1.),dict(zip(names,(0.,1/3))))
            states=[];targets=[]
            for _ in range(3):
                env.reset()
                states.append(env._state_hash());targets.append(env.goal.index)
            self.assertEqual(env.pair_id,old_pair+1)
            self.assertEqual(len(set(states)),1)
            self.assertEqual(len(set(targets)),3)
        finally:env.close()

    def test_gate_rejects_any_node_success_then_restores_queues_and_adaptive_bounds(self):
        class Vector:
            def env_method(self,*args):pass
        model=SimpleNamespace(get_env=lambda:Vector())
        with tempfile.TemporaryDirectory() as out:
            cb=SelectionCurriculum(out,'cable_x075_fixed080_collision_v1');cb.model=model;cb.num_timesteps=0
            cb._on_training_start()
            def fill(first):
                for n in cb.weights:
                    cb.queues[n]=deque([dict(success=1,loaded=1,secured=1,reach=1,capture=1,first_correct=first)]*100,maxlen=100)
            fill(0);cb.num_timesteps=100_000;cb._on_rollout_end();self.assertEqual(cb.phase,0)
            fill(1);cb._on_rollout_end();self.assertEqual(cb.phase,1)
            fill(1);cb.num_timesteps=300_000;cb._on_rollout_end();self.assertEqual(cb.phase,2)
            fill(1);cb.num_timesteps=800_000;cb._on_rollout_end();self.assertEqual(cb.phase,3)
            fill(1);before=cb.weights.copy();cb.num_timesteps=1_300_000;cb._on_rollout_end()
            self.assertTrue(all(.08-1e-9<=v<=.3+1e-9 for v in cb.weights.values()))
            self.assertTrue(all(abs(cb.weights[n]-before[n])<=.03000001 for n in before))
            cb._on_training_end()
            restored=SelectionCurriculum(out,cb.family);restored.model=model;restored.num_timesteps=cb.num_timesteps
            restored._on_training_start();self.assertEqual(restored.phase,3)
            self.assertEqual(restored.weights,cb.weights);self.assertEqual(restored.rates,cb.rates)
            restored._on_training_end()


if __name__=='__main__':unittest.main()
