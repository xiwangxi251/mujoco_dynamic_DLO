from copy import deepcopy
import json
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from panda_cable_grasp.rl.adaptive_scene_sampling import (
    POLICY, adaptive_scene_weight_target, cap_scene_weight_changes, sampling_state,
)
from panda_cable_grasp.rl.rollout_curriculum import (
    ALL_SCENES, CONSOLIDATION_MIX, FAST_PROTOCOL, RolloutMotionCurriculum,
    checkpoint_phase, checkpoint_terminal_sampling, configure_env, structure_for,
)


def callback(tmp_path, phase=14, saved=None, steps=1_000_000):
    calls = []
    c = RolloutMotionCurriculum(output_dir=tmp_path, initial_phase=phase)
    c.model = SimpleNamespace(rollout_gate_state=saved or {},
        get_env=lambda: SimpleNamespace(env_method=lambda *args: calls.append(args)),
        logger=SimpleNamespace(record=lambda *args: None))
    c.num_timesteps = steps
    c._on_training_start()
    return c, calls


@pytest.mark.parametrize('rate', [0., 1.])
def test_equal_performance_and_all_success_fallback_are_uniform(rate):
    weights = adaptive_scene_weight_target(ALL_SCENES, dict.fromkeys(ALL_SCENES, rate))
    assert list(weights.values()) == pytest.approx([1/7]*7)


def test_only_hard_scene_hits_cap_and_remaining_mass_is_redistributed():
    rates = dict.fromkeys(ALL_SCENES, 1.)
    rates[ALL_SCENES[2]] = 0.
    weights = adaptive_scene_weight_target(ALL_SCENES, rates)
    assert weights[ALL_SCENES[2]] == pytest.approx(.30)
    assert [w for n,w in weights.items() if n != ALL_SCENES[2]] == pytest.approx([.7/6]*6)


def test_extreme_mixes_stay_normalized_bounded_and_change_at_most_three_points():
    rng = np.random.default_rng(15)
    current = dict(CONSOLIDATION_MIX)
    for _ in range(200):
        rates = dict(zip(ALL_SCENES, rng.choice([0., .01, .5, .99, 1.], size=7)))
        target = adaptive_scene_weight_target(ALL_SCENES, rates)
        updated = cap_scene_weight_changes(current, target, .03)
        for weights in (target, updated):
            assert sum(weights.values()) == pytest.approx(1., abs=1e-12)
            assert all(.08-1e-12 <= weight <= .30+1e-12 for weight in weights.values())
        assert max(abs(updated[n]-current[n]) for n in ALL_SCENES) <= .03+1e-12
        current = updated


def test_fast_preserves_first_fourteen_phases_and_enters_adaptation_only_after_passing(tmp_path):
    from panda_cable_grasp.rl.ordered_curriculum import PHASES
    assert structure_for('fast')[1][:-1] == PHASES
    c, calls = callback(tmp_path, phase=13)
    try:
        assert c.terminal_sampling is None
        for scene in c.windows.queues:
            for _ in range(c.windows.required(scene)):
                c.windows.add(scene, dict(success=1, loaded=1, secured=1, attempt=1))
        c._on_rollout_end()
        assert c.phase_index == 14
        assert c.terminal_sampling['weights'] == dict(CONSOLIDATION_MIX)
        assert c.terminal_sampling['next_update_timesteps'] == 1_500_000
        assert set(calls[-1][2]) == set(ALL_SCENES)
    finally:
        c._on_training_end()


def test_feedback_updates_only_on_due_rollout_boundary_and_excludes_old_episodes(tmp_path):
    c, calls = callback(tmp_path)
    try:
        for scene in ALL_SCENES:
            for _ in range(100):
                c.windows.add(scene, dict(success=int(scene != ALL_SCENES[2]), loaded=1, secured=1, attempt=1))
        initial = deepcopy(c.terminal_sampling)
        c.num_timesteps = 1_499_999
        c._on_rollout_end()
        assert c.terminal_sampling == initial and len(calls) == 1
        # A stale phase-13 episode cannot contaminate phase-14 success history.
        c.num_timesteps = 1_500_000
        c.locals = dict(dones=[True], infos=[dict(scenario_name=ALL_SCENES[2],
            rollout_episode_phase=13, rollout_episode_difficulty=1., episode=dict(success=True))])
        c._on_step()
        assert c.terminal_sampling == initial and len(calls) == 1
        c._on_rollout_end()
        state = c.terminal_sampling
        assert state['update_count'] == 1 and state['next_update_timesteps'] == 2_000_000
        assert state['weights'][ALL_SCENES[2]] > initial['weights'][ALL_SCENES[2]]
        assert state['smoothed_success_rates'][ALL_SCENES[2]] == .375
        assert state['smoothed_success_rates'][ALL_SCENES[0]] == .625
        assert set(state['last_sample_counts'].values()) == {100}
        assert c.model.rollout_gate_state['terminal_sampling'] == state
        assert c.model.rollout_gate_state['terminal_sampling'] is not state
        record = json.loads((tmp_path/'rollout_mix_updates.jsonl').read_text())
        assert record['rollout_boundary'] and record['weights'] == state['weights']
        c._on_rollout_end()
        assert state['update_count'] == 1 and len(calls) == 2
    finally:
        c._on_training_end()


def test_missing_samples_keep_previous_rate_and_overdue_updates_do_not_burst(tmp_path):
    c, _ = callback(tmp_path)
    try:
        c.num_timesteps = 2_700_000
        c._on_rollout_end()
        state = c.terminal_sampling
        assert set(state['smoothed_success_rates'].values()) == {.5}
        assert set(state['last_sample_counts'].values()) == {0}
        assert state['update_count'] == 1 and state['next_update_timesteps'] == 3_000_000
        assert max(abs(state['weights'][n]-dict(CONSOLIDATION_MIX)[n]) for n in ALL_SCENES) <= .03+1e-12
    finally:
        c._on_training_end()


def test_checkpoint_restores_timing_and_weights_before_first_worker_reset(tmp_path, monkeypatch):
    from panda_cable_grasp.rl import train, affinity
    state = sampling_state(ALL_SCENES, CONSOLIDATION_MIX, 500_000)
    state['weights'] = dict.fromkeys(ALL_SCENES, 1/7)
    state.update(update_count=3, next_update_timesteps=2_500_000)
    saved = dict(version=FAST_PROTOCOL['version'], phase=14, scene_family='cable_x075_v1',
                 terminal_sampling=state)
    path = tmp_path/'model.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('data', json.dumps(dict(num_timesteps=2_200_000, rollout_gate_state=saved)))
    assert checkpoint_phase(path) == 14
    restored = checkpoint_terminal_sampling(path)
    assert restored == state
    calls = []
    probe = SimpleNamespace(set_rollout_curriculum=lambda *args: calls.append(args))
    monkeypatch.setattr(affinity, 'bind_worker', lambda *args: None)
    monkeypatch.setattr(train, 'make_configured_env', lambda *args, **kwargs: probe)
    args = SimpleNamespace(seed=1, training_scenario_names=ALL_SCENES, training_distribution='l1',
        curriculum_stage_steps=500_000, rollout_ability_curriculum=True, range_motion_curriculum=False,
        rollout_initial_phase=14, workspace_scene_family='cable_x075_v1', rollout_initial_sampling=restored)
    assert train.make_worker(0, args)() is probe
    assert dict(zip(calls[0][1], calls[0][2])) == state['weights']
    c, _ = callback(tmp_path/'continued', saved=json.loads(json.dumps(saved)), steps=2_200_000)
    try:
        assert c.terminal_sampling == state
        c._on_rollout_end()
        assert c.terminal_sampling == state
    finally:
        c._on_training_end()


@pytest.mark.parametrize('field,value', [('weights', {}), ('version', 'unknown'),
    ('smoothed_success_rates', dict.fromkeys(ALL_SCENES, float('nan')))])
def test_corrupt_checkpoint_sampler_is_rejected(field, value):
    state = sampling_state(ALL_SCENES, CONSOLIDATION_MIX, 0)
    state[field] = value
    with pytest.raises(ValueError, match='terminal sampling'):
        sampling_state(ALL_SCENES, CONSOLIDATION_MIX, 0, state)


def test_alternative_scene_family_uses_its_own_names():
    family = 'cable_x075_sector_speed_v3'
    groups, _, mixes = structure_for('fast', family)
    assert set(dict(mixes[-1])) == set(groups[-1])
    calls = []
    state = sampling_state(groups[-1], mixes[-1], 0)
    configure_env(SimpleNamespace(set_rollout_curriculum=lambda *args: calls.append(args)), 14, family, state)
    assert set(calls[0][1]) == set(groups[-1])
    assert set(calls[0][3]) == set(groups[-1])


@pytest.mark.parametrize('profile,phase', [('strict', 0), ('consolidate', 14)])
def test_other_profiles_keep_their_original_sampling(tmp_path, profile, phase):
    calls = []
    groups, _, mixes = structure_for(profile)
    c = RolloutMotionCurriculum(output_dir=tmp_path, gate_profile=profile, initial_phase=phase,
                              stages=groups, training_mixes=mixes)
    c.model = SimpleNamespace(rollout_gate_state={},
        get_env=lambda: SimpleNamespace(env_method=lambda *args: calls.append(args)),
        logger=SimpleNamespace(record=lambda *args: None))
    c.num_timesteps = 1_000_000
    c._on_training_start()
    try:
        initial = calls[0]
        c.num_timesteps = 3_000_000
        c._on_rollout_end()
        assert c.terminal_sampling is None and calls == [initial]
        assert not (tmp_path/'rollout_mix_updates.jsonl').exists()
    finally:
        c._on_training_end()
