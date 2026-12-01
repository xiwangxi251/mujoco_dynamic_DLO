import json
from types import SimpleNamespace
import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from panda_cable_grasp.scenarios.registry import CORE_SCENARIO_NAMES
from panda_cable_grasp.rl.rollout_curriculum import (Windows, mix_for, checkpoint_state, configure_env, VERSION, SAMPLING_POLICY, RolloutMotionCurriculum)
from panda_cable_grasp.rl.adaptive_scene_sampling import sampling_state, adaptive_scene_weight_target, cap_scene_weight_changes
from panda_cable_grasp.rl.environment import RLCableGraspEnv


def test_seven_phases_and_normalized_weights():
    for phase in range(7):
        m=dict(mix_for(phase)); assert sum(m.values()) == pytest.approx(1.)
        assert set(m)==set(CORE_SCENARIO_NAMES if phase==6 else CORE_SCENARIO_NAMES[:phase+1])
        if phase in range(1,6): assert m[CORE_SCENARIO_NAMES[phase]]==.8
    m=dict(mix_for(6)); assert sum(m.values())==1.0 and all(.08<=p<=.30 for p in m.values())
    assert SAMPLING_POLICY['update_every_timesteps']==250000

@pytest.mark.parametrize('profile',['fast','strict'])
def test_fail_and_promote_through_all_stages(profile):
    phase=0; limit=6 if profile=='fast' else 5
    while phase<limit:
        w=Windows(phase,profile)
        for n in w.queues:
            for _ in range(w.required(n)): w.add(n,dict(success=0,loaded=0,secured=0,attempt=0))
        assert not w.decide()['promote']
        for window in range(w.config['consecutive_windows']):
            for n in w.queues:
                for _ in range(w.required(n)): w.add(n,dict(success=1,loaded=1,secured=1,attempt=1))
            decision=w.decide()
        assert decision['promote']; phase+=1
    assert phase==limit

def test_adaptive_bounds_and_deltas():
    s=sampling_state(CORE_SCENARIO_NAMES,mix_for(6),0,None,SAMPLING_POLICY)
    rates={n: i/5 for i,n in enumerate(CORE_SCENARIO_NAMES)}
    t=adaptive_scene_weight_target(CORE_SCENARIO_NAMES,rates,SAMPLING_POLICY)
    w=cap_scene_weight_changes(s['weights'],t,.03)
    assert sum(w.values())==pytest.approx(1); assert all(.08<=x<=.30 for x in w.values())
    assert max(abs(w[n]-s['weights'][n]) for n in w)<=.03000001

def test_phase_transition_does_not_mutate_current_episode():
    env=SimpleNamespace(_rollout_episode_phase=1,_rollout_pending_phase=1,set_training_scenario_distribution=lambda n,p:None)
    RLCableGraspEnv.set_rollout_curriculum(env,2,('a',),(1.,))
    assert env._rollout_episode_phase==1 and env._rollout_pending_phase==2
    w=Windows(2,'fast'); old_phase=1
    if old_phase==w.phase: w.add(CORE_SCENARIO_NAMES[2],dict(success=1,loaded=1,secured=1,attempt=1))
    assert not w.queues[CORE_SCENARIO_NAMES[2]]

def test_checkpoint_restores_phase_windows_and_mix(tmp_path):
    env=make_vec_env('CartPole-v1',n_envs=1); model=PPO('MlpPolicy',env,n_steps=8,batch_size=8,device='cpu')
    w=Windows(6,'fast'); w.add(CORE_SCENARIO_NAMES[0],dict(success=1,loaded=1,secured=1,attempt=1))
    state=sampling_state(CORE_SCENARIO_NAMES,mix_for(6),100,None,SAMPLING_POLICY)
    model.rollout_gate_state=dict(version=VERSION,scene_family='cable_motion_v1',profile='fast',phase=6,windows=w.state(),episode_counter=7,terminal_sampling=state)
    path=tmp_path/'model.zip'; model.save(path); restored=checkpoint_state(path,'fast')
    assert restored==model.rollout_gate_state
    called=[]; configure_env(SimpleNamespace(set_rollout_curriculum=lambda *args:called.append(args)),restored)
    assert called[0][0]==6 and list(called[0][2])==list(state['weights'].values())
    with pytest.raises(ValueError): checkpoint_state(path,'strict')
    env.close()

def test_callback_excludes_old_phase_episode():
    import csv,io
    cb=RolloutMotionCurriculum('/unused'); cb.phase=2; cb.windows=Windows(2,'fast'); cb.episode_counter=0
    cb.model=SimpleNamespace(); cb.num_timesteps=12; cb.file=io.StringIO()
    cb.writer=csv.DictWriter(cb.file,fieldnames=['episode','timesteps','scenario_name','phase_at_completion','eligible_for_current_gate','success','loaded_lift','ever_grasped','lift_attempt'])
    cb.locals={'dones':[True], 'infos':[dict(scenario_name=CORE_SCENARIO_NAMES[2],rollout_episode_phase=1,episode=dict(success=True,loaded_lift=True,ever_grasped=True,lift_attempt=True))]}
    assert cb._on_step(); assert len(cb.windows.queues[CORE_SCENARIO_NAMES[2]])==0
    assert cb.model.rollout_gate_state['episode_counter']==1

def test_async_short_smoke(tmp_path):
    import os, subprocess,sys
    bank=os.environ.get('TEST_V2_BANK')
    if not bank: pytest.skip('TEST_V2_BANK is required for real MuJoCo smoke')
    out=tmp_path/'train'
    command=[sys.executable,'-m','panda_cable_grasp.rl.train','--robot','nero','--workers','2','--timesteps','32','--n-steps','8','--batch-size','16','--seed','2026200000','--device','cpu','--training-distribution','id','--rollout-ability-curriculum','--eval-freq','0','--checkpoint-steps','16','--initial-shape-bank-dir',bank,'--output',str(out)]
    done=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
    assert done.returncode==0, done.stdout[-6000:]
    h=json.loads((out/'training_health.json').read_text()); g=json.loads((out/'rollout_gate_status.json').read_text())
    assert h['parameters_finite'] and h['ppo_rounds']==2 and g['phase']==0
    assert (out/'rollout_episodes.csv').is_file()
    assert checkpoint_state(out/'final_model.zip','fast')['phase']==0

def test_actual_callback_promotes_zero_to_terminal(tmp_path):
    calls=[]
    vec=SimpleNamespace(env_method=lambda *args:calls.append(args))
    cb=RolloutMotionCurriculum(tmp_path,'fast'); cb.model=SimpleNamespace(get_env=lambda:vec)
    cb.num_timesteps=0; cb.windows=Windows(0,'fast'); cb.phase=0; cb.episode_counter=0
    for phase in range(6):
        assert cb.phase==phase
        for name in cb.windows.queues:
            for _ in range(cb.windows.required(name)):
                cb.windows.add(name,dict(success=1,loaded=1,secured=1,attempt=1))
        cb.num_timesteps+=100000
        cb._on_rollout_end()
    assert cb.phase==6 and len(calls)==6
    assert cb.model.rollout_gate_state['phase']==6
    assert cb.terminal_sampling['next_update_timesteps']==cb.num_timesteps+250000
    assert sum(cb.terminal_sampling['weights'].values())==1.0

def test_cli_defaults_use_isolated_seed(monkeypatch):
    from panda_cable_grasp.rl.train import parse_args
    import sys
    monkeypatch.setattr(sys,'argv',['train','--training-distribution','id','--rollout-ability-curriculum','--eval-freq','0'])
    args=parse_args()
    assert args.seed==2026200000 and args.curriculum_stage_steps==0
    assert tuple(args.training_scenario_names)==CORE_SCENARIO_NAMES

def test_terminal_callback_updates_adaptive_weights(tmp_path):
    vec=SimpleNamespace(env_method=lambda *args:None)
    cb=RolloutMotionCurriculum(tmp_path,'fast'); cb.model=SimpleNamespace(get_env=lambda:vec)
    cb.phase=6; cb.num_timesteps=250000; cb.episode_counter=0; cb.windows=Windows(6,'fast')
    cb.terminal_sampling=sampling_state(CORE_SCENARIO_NAMES,mix_for(6),0,None,SAMPLING_POLICY)
    for i,n in enumerate(CORE_SCENARIO_NAMES):
        for _ in range(100): cb.windows.add(n,dict(success=int(i>2),loaded=1,secured=1,attempt=1))
    cb._on_rollout_end(); state=cb.terminal_sampling; w=state['weights']
    assert state['update_count']==1 and state['next_update_timesteps']==500000
    assert sum(w.values())==pytest.approx(1) and all(.08<=v<=.30 for v in w.values())
    assert max(abs(w[n]-dict(mix_for(6))[n]) for n in w)<=.03000001
    assert w[CORE_SCENARIO_NAMES[0]]>w[CORE_SCENARIO_NAMES[-1]]
    assert (tmp_path/'rollout_mix_updates.jsonl').is_file()
