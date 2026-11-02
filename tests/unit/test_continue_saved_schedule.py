from types import SimpleNamespace
import pytest
from panda_cable_grasp.rl.train import resolve_global_schedule, cumulative_linear_schedule

SAVED=dict(version='cumulative_samples_v1',total_timesteps=4000000,learning_rate_initial=.0003,learning_rate_final=.00003,entropy_coef_initial=.01,entropy_coef_final=.001)
def args(**kw):
    return SimpleNamespace(**(dict(restart_schedules_on_resume=False,schedule_total_timesteps=4000000,continuation_total_timesteps=20000000,resume='parent.zip',timesteps=17213568)|kw))

def test_extension_preserves_schedule_and_input():
    saved=SAVED.copy(); resolved=resolve_global_schedule(args(),saved,2786432)
    assert saved==SAVED
    assert resolved==SAVED|dict(continuation_total_timesteps=20000000)

@pytest.mark.parametrize('sample',[2786432,4000000,8000000,20000000])
def test_original_values_and_terminal_floor(sample):
    for initial,final in [(.0003,.00003),(.01,.001)]:
        schedule=cumulative_linear_schedule(initial,final,4000000,20000000)
        assert schedule(1-sample/20000000)==pytest.approx(initial+(final-initial)*min(sample/4000000,1))

@pytest.mark.parametrize('changes',[dict(resume=None),dict(continuation_total_timesteps=3000000),dict(timesteps=17213569),dict(schedule_total_timesteps=20000000),dict(restart_schedules_on_resume=True)])
def test_reject_unsafe_extension(changes):
    with pytest.raises(ValueError):resolve_global_schedule(args(**changes),SAVED,2786432)

def test_explicit_budget_required_and_cannot_change_on_later_resume():
    saved=SAVED|dict(continuation_total_timesteps=20000000)
    assert resolve_global_schedule(args(timesteps=16000000),saved,4000000)==saved
    for total in [0,21000000]:
        with pytest.raises(ValueError):resolve_global_schedule(args(continuation_total_timesteps=total),saved,4000000)
