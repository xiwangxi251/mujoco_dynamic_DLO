"""Explicit, checkpointed five-million-step dynamic continuation course."""
from copy import deepcopy
import json
import time

from .target_e7 import atomic_json, curriculum_layout
from .target_selection import SelectionCurriculum

VERSION = 'target_dynamic_multistrand_5m_v1'
START = 20_000_000
STAGES = (
    (0, '单项动态 1/3', 1/3, None),
    (1_000_000, '单项动态 2/3', 2/3, None),
    (2_000_000, '单项动态 全强度', 1., None),
    (3_000_000, '组合动态 1/3', 1., 1/3),
    (4_000_000, '组合动态 2/3', 1., 2/3),
    (4_500_000, '组合动态 全强度', 1., 1.),
)


def stage_at(steps):
    return max(i for i, row in enumerate(STAGES) if steps - START >= row[0])


class DynamicTargetCurriculum(SelectionCurriculum):
    def _apply(self):
        all_scenes, difficulties = curriculum_layout(self.family, 2)
        _, label, component_strength, combined_strength = STAGES[self.dynamic_stage]
        static = [s for s in all_scenes if difficulties[s] == 0.]
        combined = [s for s in all_scenes if 'combined' in s]
        components = [s for s in all_scenes if s not in static + combined]
        assert len(static) == 2 and len(components) == 4 and len(combined) == 1
        self.weights = {s: .1 for s in static}
        self.difficulties = {s: 0. for s in static}
        for s in components:
            self.weights[s] = .2 if combined_strength is None else .15
            self.difficulties[s] = component_strength
        if combined_strength is not None:
            self.weights[combined[0]] = .2
            self.difficulties[combined[0]] = combined_strength
        self.training_env.env_method('set_rollout_curriculum', 2, tuple(self.weights),
                                     tuple(self.weights.values()), self.difficulties)
        self.training_env.env_method('set_target_selection_phase', 2)

    def _on_training_start(self):
        old = getattr(self.model, 'target_dynamic_state', None)
        if old and old['version'] != VERSION:
            raise ValueError('Incompatible dynamic target course')
        if not START <= self.num_timesteps <= START + 5_000_000:
            raise ValueError('Dynamic course requires the 20M-to-25M lineage')
        self.dynamic_stage = stage_at(self.num_timesteps)
        super()._on_training_start()
        self.phase = 2
        if not old:
            self.queues = {}  # New scoring starts a fresh reporting window.
        self._apply()
        self._save()

    def _save(self, write=True):
        super()._save(write)
        state = dict(version=VERSION, start_steps=START, target_steps=START+5_000_000,
                     timesteps=self.num_timesteps, stage=self.dynamic_stage,
                     stage_label=STAGES[self.dynamic_stage][1], weights=self.weights,
                     difficulties=self.difficulties, schedule=STAGES,
                     target_grasp_scoring_version='any_confirmed_strand_v1', updated_at=time.time())
        self.model.target_dynamic_state = deepcopy(state)
        if write:
            atomic_json(self.output/'dynamic_course_status.json', state)

    def _on_rollout_end(self):
        stage = stage_at(self.num_timesteps)
        if stage != self.dynamic_stage:
            self.dynamic_stage = stage
            self.queues, self.rates = {}, {}
            self._apply()
            with (self.output/'dynamic_course_transitions.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(timesteps=self.num_timesteps, stage=stage,
                                             label=STAGES[stage][1]))+'\n')
        self._save()
