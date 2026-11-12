from types import SimpleNamespace
import unittest

from panda_cable_grasp.rl.target_dynamic import DynamicTargetCurriculum, stage_at
from panda_cable_grasp.rl.train import resolve_global_schedule


class DynamicCourseTests(unittest.TestCase):
    def test_boundaries_and_final_stage(self):
        self.assertEqual([stage_at(s) for s in (20_000_000,20_999_999,21_000_000,
            22_000_000,23_000_000,24_000_000,24_500_000,25_000_000)], [0,0,1,2,3,4,5,5])

    def test_static_retention_and_full_target_task_in_every_stage(self):
        calls=[]
        vector=SimpleNamespace(env_method=lambda *args:calls.append(args))
        course=DynamicTargetCurriculum('.', 'cable_x075_fixed080_collision_v1',signed=True)
        course.model=SimpleNamespace(get_env=lambda:vector)
        for stage in range(6):
            course.dynamic_stage=stage
            course._apply()
            self.assertAlmostEqual(sum(course.weights.values()),1.)
            self.assertAlmostEqual(sum(w for s,w in course.weights.items() if 'static' in s),.2)
            self.assertEqual(calls[-1],('set_target_selection_phase',2))
            self.assertEqual(len(course.weights),6 if stage<3 else 7)
        self.assertEqual(set(course.difficulties.values()),{0.,1.})

    def test_extension_requires_explicit_new_course_and_never_shortens_budget(self):
        args=SimpleNamespace(restart_schedules_on_resume=False,schedule_total_timesteps=4_000_000,
            continuation_total_timesteps=25_000_000,resume='model.zip',timesteps=5_000_000,
            target_dynamic_course=True)
        saved=dict(total_timesteps=4_000_000,continuation_total_timesteps=20_000_000)
        self.assertEqual(resolve_global_schedule(args,saved,20_000_000)['continuation_total_timesteps'],25_000_000)
        args.target_dynamic_course=False
        with self.assertRaises(ValueError):resolve_global_schedule(args,saved,20_000_000)


if __name__=='__main__':unittest.main()
