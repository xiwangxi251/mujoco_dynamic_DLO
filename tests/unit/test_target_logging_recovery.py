"""Regression checks use synthetic callback arrivals and saved files, no simulation."""
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from panda_cable_grasp.rl.target_e7 import TargetAdaptationCurriculum
from panda_cable_grasp.rl.target_selection import SelectionCurriculum


@pytest.fixture(params=[SelectionCurriculum, TargetAdaptationCurriculum])
def callback(request, tmp_path):
    cb = request.param(tmp_path, 'cable_motion_v1')
    cb.model = SimpleNamespace()
    cb.phase = cb.phase_started = cb.num_timesteps = 0
    cb.weights, cb.rates, cb.queues = {}, {}, {}
    cb.next_update = 500_000
    cb.file = io.StringIO()
    cb.accumulators = {} if isinstance(cb, SelectionCurriculum) else [{} for _ in range(4)]
    return cb


def info(worker, reward):
    return dict(
        scenario_name=f'scene{worker}', episode_seed=worker, goal_node_index=24,
        success=worker == 1, loaded_lift=True, ever_grasped=True,
        rollout_episode_phase=0, target_selection_phase=0,
        target_reached=True, target_capture_success=True,
        target_first_capture_correct=worker == 1,
        wrong_target_event_debit=0., wrong_target_hold_debit=0.,
        reward_grasp_position_quality=reward,
    )


def arrive(cb, workers, rewards, dones, *, asynchronous=True):
    cb.locals = dict(infos=[info(w, r) for w, r in zip(workers, rewards, strict=True)],
                    dones=dones)
    if asynchronous:
        cb.locals['worker_indices'] = workers
    assert cb._on_step()


def rows(cb):
    return [json.loads(line) for line in cb.file.getvalue().splitlines()]


def test_out_of_order_worker_arrivals_keep_episode_rewards_separate(callback):
    arrive(callback, [3, 1], [30., 10.], [False, False])
    arrive(callback, [1], [1.], [True])
    arrive(callback, [3, 0], [3., 100.], [True, False])
    arrive(callback, [1, 0], [5., 7.], [True, True])

    recorded = rows(callback)
    assert [r['worker_index'] for r in recorded] == [1, 3, 1, 0]
    assert [r['reward_sums']['reward_grasp_position_quality'] for r in recorded] == [11., 33., 5., 107.]
    assert [r['success'] for r in recorded] == [1, 0, 1, 0]
    # Curriculum outcomes remain attached to the same actual episodes.
    assert len(callback.queues['scene1']) == 2
    assert all(r['success'] == 1 for r in callback.queues['scene1'])
    assert callback.queues['scene3'][0]['success'] == 0


def test_sync_callbacks_without_worker_indices_keep_full_batch_order(callback):
    arrive(callback, [0, 1], [2., 5.], [False, False], asynchronous=False)
    arrive(callback, [0, 1], [3., 7.], [True, True], asynchronous=False)
    assert [r['reward_sums']['reward_grasp_position_quality'] for r in rows(callback)] == [5., 12.]
