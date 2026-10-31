import unittest
import numpy as np
from panda_cable_grasp.rl.target_selection import (
    DiscountedSelectionPotential, SELECTION_GAMMA, SignedGraspQuality,
    selection_potential, signed_grasp_quality)


class SignedRewardTests(unittest.TestCase):
    def test_correct_positive_wrong_graded_negative(self):
        for e,q in [(0,3),(2,3),(3,-.05),(10,-.4),(20,-.9),(22,-1),(39,-1)]:
            self.assertAlmostEqual(signed_grasp_quality(e),q)

    def test_grasp_quality_worsening_repays_and_release_never_resets(self):
        c=SignedGraspQuality()
        self.assertAlmostEqual(c.update(10),-.4)
        self.assertEqual(c.update(None),0.)
        self.assertEqual(c.update(10),0.)
        self.assertAlmostEqual(c.update(2),3.4)
        self.assertEqual(c.update(None),0.)
        self.assertAlmostEqual(c.update(22),-4.)
        self.assertAlmostEqual(c.total,-1.)
        self.assertEqual(c.best,3.)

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
