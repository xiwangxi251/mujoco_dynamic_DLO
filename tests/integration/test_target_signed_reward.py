import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import zipfile
import numpy as np
from panda_cable_grasp.rl.target_selection import (
    DiscountedSelectionPotential, SELECTION_GAMMA, SignedGraspQuality,
    SelectionTarget, SIGNED_VERSION, load_selection_state,
    selection_potential, signed_grasp_quality)


class SignedRewardTests(unittest.TestCase):
    def test_original_wide_positive_region_and_negative_tail(self):
        for e,q in [(0,3),(2,3),(3,2.85),(5,2.55),(10,1.8),
                    (20,.3),(22,0),(24,-.3),(28,-.9),(29,-1),(39,-1)]:
            self.assertAlmostEqual(signed_grasp_quality(e),q)

    def test_grasp_quality_worsening_repays_and_release_never_resets(self):
        c=SignedGraspQuality()
        self.assertAlmostEqual(c.update(10),1.8)
        self.assertEqual(c.update(None),0.)
        self.assertEqual(c.update(10),0.)
        self.assertAlmostEqual(c.update(2),1.2)
        self.assertEqual(c.update(None),0.)
        self.assertAlmostEqual(c.update(29),-4.)
        self.assertAlmostEqual(c.total,-1.)
        self.assertEqual(c.best,3.)

    def test_reward_path_uses_wide_curve_and_signed_differences(self):
        g=SelectionTarget.__new__(SelectionTarget)
        g.wrapper=SimpleNamespace(_gripper_closed=True,
            _grasp_center_position=lambda:np.zeros(3),
            _alignment_terms=lambda d,t:(1.,1.))
        g.nearest=lambda p:(p,.01,p,0,0.)
        g.actual=15;g.index=10
        g.actual_index=lambda:g.actual
        g.material_holding=lambda:g.actual is not None
        g.matches=lambda:g.actual is not None and abs(g.actual-g.index)<=2
        g.wide_reward=True;g.signed_reward=True;g.pregrasp_reward=False
        g.quality_credit=SignedGraspQuality();g.selection_phase=0
        g.wrong_count=0;g.previous_wrong=False;g.was_wrong_holding=False
        g.first_capture_paid=False;g.capture_high_water=0;g.reached=False
        for actual,expected in [(15,2.55),(20,-.75),(None,0),(20,0),(15,.75)]:
            g.actual=actual
            parts=dict(reward_reach_progress=1.,reward_alignment_progress=1.,
                reward_lift_progress=0.,reward_cable_lift_progress=0.,
                reward_strict_hold=0.,reward_success=25.)
            g.finish_reward(parts,dict(pinch_confirmed=actual is not None,
                                      secured_grasp=False))
            self.assertAlmostEqual(parts['reward_grasp_position_quality'],expected)
            self.assertEqual(parts['reward_success'],25.)
            if actual is not None:
                self.assertEqual(parts['reward_reach_progress'],0.)
                self.assertEqual(parts['reward_alignment_progress'],0.)
        self.assertAlmostEqual(g.quality_credit.total,2.55)

    def test_old_narrow_curve_checkpoint_cannot_resume_as_restored_wide(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint=Path(directory)/'metadata.zip'
            for version,accepted in [('target_selection_signed_wide_v1',False),
                                     (SIGNED_VERSION,True)]:
                with zipfile.ZipFile(checkpoint,'w') as archive:
                    archive.writestr('data',json.dumps(dict(
                        target_selection_state=dict(version=version,phase=0))))
                if accepted:
                    state=load_selection_state(checkpoint,wide=True,pregrasp=True,signed=True)
                    self.assertEqual(state['version'],'target_selection_restored_wide_v1')
                else:
                    with self.assertRaises(ValueError):
                        load_selection_state(checkpoint,wide=True,pregrasp=True,signed=True)

    def test_random_grasp_ledger_telescopes(self):
        rng=np.random.default_rng(19)
        c=SignedGraspQuality()
        for e in rng.integers(0,40,500):
            c.update(e)
            self.assertAlmostEqual(c.total,signed_grasp_quality(e))
            self.assertTrue(-1.-1e-10<=c.total<=3.+1e-10)

    def test_far_projection_never_produces_false_maximum(self):
        self.assertEqual(selection_potential(0,.2,.04),0.)
        self.assertEqual(selection_potential(0,.04,.04),0.)
        self.assertAlmostEqual(selection_potential(0,.02,.04),1.5)
        self.assertAlmostEqual(selection_potential(10,0.,.04),1.8)

    def test_approach_and_retreat_both_signs(self):
        c=DiscountedSelectionPotential(0.)
        self.assertGreater(c.update(2.),0.)
        self.assertLess(c.update(1.),0.)
        c.update(0.,terminal=True)
        self.assertAlmostEqual(c.discounted_total,0.)

    def test_no_grasp_timeout_settles_all_credit(self):
        c=DiscountedSelectionPotential(0.)
        for _ in range(749):c.update(3.)
        self.assertLess(c.update(3.,terminal=True),0.)
        self.assertAlmostEqual(c.discounted_total,0.,places=10)
        self.assertEqual(c.current,0.)

    def test_capture_closes_without_release_farming(self):
        c=DiscountedSelectionPotential(0.)
        c.update(2.)
        self.assertEqual(c.update(3.,grasped=True),-2.)
        for _ in range(100):self.assertEqual(c.update(3.),0.)
        self.assertAlmostEqual(c.discounted_total,0.)

    def test_arbitrary_paths_and_nonzero_baseline_terminal_identity(self):
        rng=np.random.default_rng(23)
        for initial in (0.,.5,3.):
            c=DiscountedSelectionPotential(initial)
            for value in rng.uniform(0.,3.,749):c.update(value)
            c.update(3.,terminal=True)
            self.assertAlmostEqual(c.discounted_total,-initial,places=10)
            self.assertEqual(c.steps,750)

    def test_rollout_boundaries_do_not_close_an_episode(self):
        c=DiscountedSelectionPotential(0.)
        for _ in range(128):c.update(2.)
        self.assertFalse(c.closed)
        self.assertAlmostEqual(c.discounted_total,SELECTION_GAMMA**128*2.)
        c.update(1.,terminal=True)
        self.assertAlmostEqual(c.discounted_total,0.)


if __name__=='__main__':unittest.main()
