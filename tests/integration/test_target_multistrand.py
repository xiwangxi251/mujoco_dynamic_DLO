"""Contact-driven regression cases for any-confirmed-strand target scoring."""
from types import SimpleNamespace
import unittest
from unittest.mock import PropertyMock, patch

import numpy as np

from panda_cable_grasp.env.environment import CableGraspEnv, EnvConfig
from panda_cable_grasp.rl.target_e7 import Enhanced7Target
from panda_cable_grasp.rl.target_node import TargetNodeTask


class MultiStrandTests(unittest.TestCase):
    def setUp(self):
        self.base = CableGraspEnv.__new__(CableGraspEnv)
        b = self.base
        b.config = EnvConfig()
        b.model = SimpleNamespace(opt=SimpleNamespace(timestep=.002))
        b.data = SimpleNamespace(time=0., xpos=np.zeros((40, 3)))
        b.data.xpos[:, 0] = .2
        b.data.xpos[8, 0], b.data.xpos[28, 0] = .01, .02
        b.cable_ids = list(range(40))
        b.cable_index = {i: i for i in b.cable_ids}
        b._node_object = [0] * 40
        b._object_slices = [slice(0, 40)]
        b._objects = [object()]
        b.left_finger_id, b.right_finger_id = 100, 101
        b.grasp_state = None
        b._material_grasp_states = None
        self.samples = []
        b._pad_contact_samples = lambda: list(self.samples)
        b._finger_body_contact_pairs = lambda: [(body, finger) for body, finger, _ in self.samples]
        center = patch.object(CableGraspEnv, 'pad_center_position', new_callable=PropertyMock,
                              return_value=np.zeros(3))
        center.start()
        self.addCleanup(center.stop)
        self.wrapper = SimpleNamespace(base_env=b, rl_config=SimpleNamespace(
            target_node_tolerance=2, target_reward_profile='session_target_e7_v1'),
            _grasp_center_position=lambda: np.zeros(3))
        self.goal = TargetNodeTask(self.wrapper, 1)
        self.goal.index = 28

    def contact(self, *indices):
        self.samples = [(i, finger, .3) for i in indices for finger in (100, 101)]

    def advance(self, steps=32):
        for _ in range(steps):
            self.base.data.time += .002
            self.base._update_material_grasp_states()

    def test_two_strands_accept_target_even_when_wrong_strand_is_nearer(self):
        self.contact(8, 28)
        self.advance()
        self.assertEqual(self.goal.actual_indices(), (8, 28))
        self.assertEqual(self.base._physical_grasp_candidate(), 8)
        self.assertEqual(self.goal.actual_index(), 28)
        self.assertTrue(self.goal.qualify(True))
        self.assertTrue(self.goal.first_grasp_correct)
        self.assertEqual(self.goal.first_grasp_indices, (8, 28))
        self.goal.index = 30
        self.assertTrue(self.goal.matches())
        self.goal.index = 31
        self.assertFalse(self.goal.matches())

    def test_new_target_strand_requires_its_own_confirmation(self):
        self.contact(8)
        self.advance()
        self.goal.qualify(True)
        self.contact(8, 28)
        self.advance(29)
        self.assertFalse(self.goal.matches())
        self.advance(4)
        self.assertTrue(self.goal.matches())
        self.assertFalse(self.goal.first_grasp_correct)

    def test_one_sided_or_weak_target_contact_does_not_qualify(self):
        self.contact(8)
        self.samples += [(28, 100, 1.), (28, 101, .1)]
        self.advance()
        self.assertEqual(self.goal.actual_indices(), (8,))
        self.assertFalse(self.goal.qualify(True))

    def test_separate_strands_cannot_combine_opposite_finger_forces(self):
        self.samples = [(8, 100, 1.), (28, 101, 1.)]
        self.advance()
        self.assertEqual(self.goal.actual_indices(), ())
        self.assertIsNone(self.goal.actual_index())

    def test_target_geometry_loss_resets_success_while_other_strand_remains(self):
        self.contact(8, 28)
        self.advance()
        held = 0.
        for _ in range(300):
            held = held + .002 if self.goal.qualify(True) else 0.
        self.assertLess(held, .8)
        self.contact(8)
        self.base.data.xpos[28, 0] = .2
        self.advance(1)
        held = held + .002 if self.goal.qualify(True) else 0.
        self.assertEqual(held, 0.)
        self.assertEqual(self.goal.actual_indices(), (8,))

    def test_target_contact_loss_expires_its_own_grace(self):
        self.contact(8, 28)
        self.advance()
        self.contact(8)
        self.advance(180)
        self.assertEqual(self.goal.actual_indices(), (8,))
        self.assertFalse(self.goal.matches())

    def test_e7_complete_success_requires_target_hold_and_lift_geometry(self):
        self.contact(8, 28)
        self.advance()
        goal = Enhanced7Target.__new__(Enhanced7Target)
        TargetNodeTask.__init__(goal, self.wrapper, 1)
        goal.index = 28
        goal.any_qualified_hold = 0.
        goal.any_qualified_success = False
        goal.target_ever_pinched = False
        self.assertTrue(goal.qualify(True))
        self.assertFalse(goal.qualify(False))
        self.base.data.xpos[28, 0] = .2
        self.contact(8)
        self.advance(1)
        self.assertFalse(goal.qualify(True))


if __name__ == '__main__':
    unittest.main()
