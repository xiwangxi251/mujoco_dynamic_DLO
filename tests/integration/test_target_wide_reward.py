import unittest
from types import SimpleNamespace
import numpy as np
from panda_cable_grasp.rl.target_selection import BestGraspQuality, grasp_quality, SelectionTarget

class WideRewardTests(unittest.TestCase):
    def test_curve(self):
        for e,q in [(0,3),(2,3),(4,2.7),(8,2.1),(12,1.5),(16,.9),(20,.3),(22,0),(29,-1),(100,-1)]:
            self.assertAlmostEqual(grasp_quality(e),q)

    def test_release_repeat_and_improvement(self):
        c=BestGraspQuality()
        self.assertEqual(c.update(None),0)
        self.assertAlmostEqual(c.update(16),.9)
        for _ in range(100):
            self.assertEqual(c.update(None),0)
            self.assertEqual(c.update(16),0)
            self.assertEqual(c.update(20),0)
        self.assertAlmostEqual(c.update(8),1.2)
        self.assertAlmostEqual(c.update(2),.9)
        self.assertAlmostEqual(c.total,3)

    def test_negative_first_grasp(self):
        c=BestGraspQuality()
        self.assertEqual(c.update(39),-1)
        self.assertEqual(c.update(39),0)
        self.assertAlmostEqual(c.update(16),1.9)
        self.assertAlmostEqual(c.update(0),2.1)
        self.assertAlmostEqual(c.total,3)

    def test_random_sequences_bounded(self):
        rng=np.random.default_rng(7)
        for _ in range(100):
            c=BestGraspQuality()
            for e in rng.integers(0,40,100):c.update(e)
            self.assertLessEqual(c.total,3.00000000001)
            self.assertAlmostEqual(c.total,c.best)

    def test_real_reward_path_replaces_old_debits_and_preserves_success(self):
        g=SelectionTarget.__new__(SelectionTarget)
        g.wrapper=SimpleNamespace(_gripper_closed=True,_grasp_center_position=lambda:np.zeros(3),_alignment_terms=lambda d,t:(1.,1.))
        g.nearest=lambda p:(p,.01,p,0,0.)
        g.material_holding=lambda:True;g.matches=lambda:False;g.actual_index=lambda:30;g.index=10
        g.wide_reward=True;g.quality_credit=BestGraspQuality();g.selection_phase=0
        g.wrong_count=0;g.previous_wrong=False;g.was_wrong_holding=False;g.first_capture_paid=False;g.capture_high_water=0;g.reached=False
        for i in range(3):
            parts=dict(reward_reach_progress=1.,reward_alignment_progress=1.,reward_lift_progress=0.,reward_cable_lift_progress=0.,reward_strict_hold=0.,reward_success=25.)
            g.finish_reward(parts,dict(pinch_confirmed=True,secured_grasp=False))
            self.assertAlmostEqual(parts['reward_grasp_position_quality'],.3 if i==0 else 0)
            self.assertEqual(parts['reward_wrong_target_grasp'],0)
            self.assertEqual(parts['reward_wrong_target_hold'],0)
            self.assertEqual(parts['reward_wrong_target_release'],0)
            self.assertEqual(parts['reward_reach_progress'],0)
            self.assertEqual(parts['reward_success'],25.)

if __name__=='__main__':unittest.main()
