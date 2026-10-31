import unittest
import numpy as np
from panda_cable_grasp.rl.target_selection import PregraspQuality, nearest_material


class PregraspRewardTests(unittest.TestCase):
    def test_continuous_material_projection_and_distance(self):
        positions = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.]])
        index, distance = nearest_material(np.array([1.1, .4, 0.]), positions)
        self.assertAlmostEqual(index, 1.4)
        self.assertAlmostEqual(distance, .1)

    def test_fold_uses_whole_cable_not_goal_neighborhood(self):
        positions = np.array([[0., 0., 0.], [1., 0., 0.], [1., .1, 0.], [0., .1, 0.]])
        index, distance = nearest_material(np.array([.2, .11, 0.]), positions)
        self.assertAlmostEqual(index, 2.8)
        self.assertAlmostEqual(distance, .01)

    def test_degenerate_segment_stays_finite(self):
        index, distance = nearest_material(np.array([0., .1, 0.]), np.zeros((3, 3)))
        self.assertTrue(np.isfinite(index) and np.isfinite(distance))

    def test_no_payment_far_away_or_for_staying(self):
        credit = PregraspQuality(20)
        self.assertEqual(credit.update(0, False, False), 0.)
        self.assertAlmostEqual(credit.best, .3)
        self.assertEqual(credit.update(20, True, False), 0.)
        self.assertAlmostEqual(credit.update(10, True, False), 1.5)
        for _ in range(100):
            self.assertEqual(credit.update(20, True, False), 0.)
            self.assertEqual(credit.update(10, False, False), 0.)
            self.assertEqual(credit.update(10, True, False), 0.)
        self.assertAlmostEqual(credit.total, 1.5)

    def test_first_grasp_closes_ledger_even_after_release(self):
        credit = PregraspQuality(25)
        self.assertEqual(credit.update(0, True, True), 0.)
        self.assertTrue(credit.closed)
        self.assertEqual(credit.update(0, True, False), 0.)
        self.assertEqual(credit.total, 0.)

    def test_fractional_errors_and_global_bound(self):
        rng = np.random.default_rng(17)
        for initial in (0., 2., 10., 25., 39.):
            credit = PregraspQuality(initial)
            for error in rng.uniform(0., 39., 500):
                credit.update(error, True, False)
            self.assertLessEqual(credit.total, 4.+1e-10)
            self.assertAlmostEqual(credit.total, credit.best-credit.baseline)


if __name__ == '__main__':
    unittest.main()
