"""Bounded local pilot and paired-target diagnostic. No modifications to existing jobs."""
import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import zipfile

SOURCE=Path(__file__).resolve().parents[2]
ROOT=SOURCE.parent.parent
RUN=Path(os.environ.get('TARGET_WIDE_RUN',str(ROOT/'outputs/targetnode_e7_wide_reward_20261031')))
INPUT=RUN/'inputs'
FLAGS=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0

def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def process_birth(pid):
    if os.name=='nt':
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetProcessTimes.argtypes=[wintypes.HANDLE,*([ctypes.POINTER(wintypes.FILETIME)]*4)]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:raise ctypes.WinError(ctypes.get_last_error())
        values=[wintypes.FILETIME() for _ in range(4)]
        try:
            if not kernel.GetProcessTimes(handle,*[ctypes.byref(v) for v in values]):
                raise ctypes.WinError(ctypes.get_last_error())
            return str((values[0].dwHighDateTime<<32)|values[0].dwLowDateTime)
        finally:kernel.CloseHandle(handle)
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(x,indent=2,default=str),encoding='utf8');tmp.replace(p)
def environment():
    return dict(os.environ,PYTHONPATH=str(SOURCE/'src'),PYTHONPYCACHEPREFIX=str(RUN/'cache'),
        MUJOCO_MENAGERIE_PATH=str(ROOT/'mujoco_menagerie'),MUJOCO_GL='glfw',CUDA_VISIBLE_DEVICES='',
        OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')

def make_probe_env(seed,scene):
    import numpy as np
    from panda_cable_grasp.rl.environment import make_rl_env,RLConfig
    cfg=read(INPUT/'training_config.json');rl=cfg['rl_config'].copy()
    if (INPUT/'wide_rl_config.json').exists():
        rl=read(INPUT/'wide_rl_config.json')
    rl['action_workspace_path']=str(SOURCE/'src'/rl['action_workspace_path'].split('/src/',1)[1])
    rl['target_selection_course']=True
    rl['target_selection_wide_reward']=True
    env=make_rl_env(robot='nero',action_mode=cfg['action_mode'],seed=seed,
        scenario_names=[scene],episode_seconds=15.,rl_config=RLConfig(**rl),
        controller_profile=cfg['controller_profile'],control_pipeline_config=cfg['control_pipeline_config'],
        table_execution_guard_enabled=cfg['table_execution_guard_enabled'],
        table_finger_collision_filter_enabled=False,dynamicvla_cameras_enabled=False,
        workspace_start_protocol='policy_from_initial_v2',workspace_entry_seconds=0.,workspace_reset_attempts=1,
        replay_bank_dir=INPUT/'banks',replay_seed_fallback='error')
    env.set_training_scenarios((scene,));env.set_motion_difficulty(0.)
    env.base_env.config.contact_read_cache_enabled=True
    expected=read(INPUT/'worker_physics_identity.json');actual=env.execution_configuration()
    assert expected['compiled_hashes']==actual['compiled_hashes']
    assert expected['robot_execution_layout']==actual['robot_execution_layout']
    return env

def probe_targets(candidates):
    """Prefer interior quantiles, then maximize separation on narrow populations."""
    values=[int(v) for v in candidates]
    targets=[values[round((len(values)-1)*q)] for q in (.2,.5,.8)]
    if len(set(targets))!=3 or min(b-a for a,b in zip(targets,targets[1:]))<=4:
        middle=max(values,key=lambda v:min(v-values[0],values[-1]-v))
        targets=[values[0],middle,values[-1]]
    if len(set(targets))!=3 or min(b-a for a,b in zip(targets,targets[1:]))<=4:
        raise ValueError('Declared population cannot supply three non-overlapping +/-2 targets; do not replace seed')
    return targets

def existing_probe_result(path, seed, scene, target, digest, checkpoint_sha):
    if not path.exists():return None
    saved=read(path);row=saved['result']
    if (row['seed'],row['scene'],row['goal'],row['initial_state_sha256'])!=(seed,scene,target,digest):
        raise ValueError('Existing episode identity differs; never overwrite or resimulate it')
    if saved.get('checkpoint_sha256',checkpoint_sha)!=checkpoint_sha:
        raise ValueError('Existing checkpoint identity differs')
    if row['steps']!=len(saved['trace']) or abs(row['return_sum']-sum(t['reward'] for t in saved['trace']))>1e-8:
        raise ValueError('Existing result is incomplete; preserve it for diagnosis')
    return row

def probe_group(job):
    import numpy as np
    import torch,mujoco
    from stable_baselines3 import PPO
    from panda_cable_grasp.rl.penalty_ramp import apply_progress
    seed,scene,checkpoint,folder=job
    torch.set_num_threads(1)
    model=PPO.load(checkpoint,device='cpu',custom_objects={'learning_rate':1e-4,'lr_schedule':lambda _:1e-4})
    env=make_probe_env(seed,scene)
    if hasattr(model,'penalty_ramp_schedule'):apply_progress(env,model,model.penalty_ramp_schedule)
    rows=[];state_hash=None;ready_response=None
    try:
        env.reset(seed=seed)
        candidates=env.goal.candidates
        targets=probe_targets(candidates)
        checkpoint_sha=sha(checkpoint)
        reused=0
        for target in targets:
            obs,info=env.reset(seed=seed,options={'goal_node_index':target})
            spec=mujoco.mjtState.mjSTATE_INTEGRATION
            state=np.empty(mujoco.mj_stateSize(env.model,spec));mujoco.mj_getState(env.model,env.data,state,spec)
            digest=hashlib.sha256(state.tobytes()).hexdigest()
            assert env.data.time==0 and (state_hash is None or digest==state_hash)
            state_hash=digest
            result_path=Path(folder)/f'seed_{seed}_goal_{target}.json'
            previous=existing_probe_result(result_path,seed,scene,target,digest,checkpoint_sha)
            if previous is not None:
                rows.append(previous);reused+=1
                continue
            initial_action=model.predict(obs,deterministic=True)[0].tolist()
            closest=float('inf');confirmed=[];trace=[];reward_sums={}
            for step in range(750):
                # Action-only counterfactuals share exactly one physical state.
                # No alternative action is executed and assigned goal is restored.
                if step==42 and target==targets[0]:
                    ready_response=[]
                    ready_state=np.empty_like(state);mujoco.mj_getState(env.model,env.data,ready_state,spec)
                    for alternative in targets:
                        env.goal.index=alternative
                        action=model.predict(env._observation(),deterministic=True)[0]
                        ready_response.append(dict(goal=alternative,action=action.tolist()))
                    env.goal.index=target
                    obs=env._observation()
                    state_after=np.empty_like(state);mujoco.mj_getState(env.model,env.data,state_after,spec)
                    np.testing.assert_array_equal(state_after,ready_state)
                action=model.predict(obs,deterministic=True)[0]
                obs,reward,done,truncated,info=env.step(action)
                assert env.goal.index==target
                actual=env.goal.actual_index()
                if env.base_env.grasp_confirmed and actual is not None:confirmed.append(int(actual))
                closest=min(closest,float(info['target_distance']))
                trace.append(dict(t=float(env.data.time),action=action.tolist(),reward=float(reward),
                    actual=actual,confirmed=bool(env.base_env.grasp_confirmed),match=bool(env.goal.matches()),
                    material_holding=bool(env.goal.material_holding()),
                    tcp=env._grasp_center_position().tolist(),goal_xyz=env.data.xpos[env.base_env.cable_ids[target]].tolist(),
                    pregrasp={k:info[k] for k in ('pregrasp_material_index','pregrasp_material_error',
                        'pregrasp_distance','pregrasp_quality_baseline','pregrasp_quality_best',
                        'pregrasp_quality_total','pregrasp_reward_closed','pregrasp_potential',
                        'pregrasp_discounted_total','pregrasp_transition_count',
                        'grasp_position_quality_current') if k in info},
                    reward_parts={k:float(v) for k,v in info.items() if k.startswith('reward_') and isinstance(v,(float,int,np.floating))}))
                for k,v in trace[-1]['reward_parts'].items():reward_sums[k]=reward_sums.get(k,0.)+v
                if done or truncated:break
            if getattr(env.goal, 'signed_reward', False):
                credit=env.goal.pregrasp_credit
                assert credit.closed and credit.steps==len(trace)
                assert abs(credit.discounted_total+credit.baseline)<1e-8
                assert abs(sum(f['reward_parts']['reward_grasp_position_quality'] for f in trace)
                    -(env.goal.quality_credit.current or 0.))<1e-8
            row=dict(seed=seed,scene=scene,goal=target,initial_state_sha256=digest,
                initial_action=initial_action,first_grasp=env.goal.first_grasp_index,
                first_grasp_correct=bool(env.goal.first_grasp_correct),
                target_ever_pinched=bool(info['target_ever_pinched']),
                any_qualified_success=bool(info['any_qualified_success']),success=bool(info['success']),
                actual_grasp_nodes=sorted(set(confirmed)),min_goal_distance=closest,
                steps=step+1,return_sum=sum(f['reward'] for f in trace),reward_sums=reward_sums,
                best_grasp_error=(min(abs(x-target) for x in confirmed) if confirmed else None))
            rows.append(row)
            save(result_path,dict(result=row,trace=trace,checkpoint_sha256=checkpoint_sha,shared_ready_state_actions=ready_response))
        actions=np.array([r['initial_action'] for r in rows])
        ready_actions=np.array([x['action'] for x in ready_response]) if ready_response else None
        group=dict(seed=seed,scene=scene,targets=targets,initial_state_sha256=state_hash,
            checkpoint_sha256=checkpoint_sha,reused_episode_count=reused,
            initial_xyz_max_action_l2=float(max(np.linalg.norm(a-b) for a in actions[:,:3] for b in actions[:,:3])),
            shared_ready_state_actions=ready_response,
            shared_ready_xyz_max_action_l2=(float(max(np.linalg.norm(a-b) for a in ready_actions[:,:3] for b in ready_actions[:,:3])) if ready_response else None),
            shared_ready_limitation=('Earlier completed episodes retained; shared-ready counterfactuals were not durably saved by original coordinator. No episode rerun.' if reused and not ready_response else None),
            rows=rows)
        save(Path(folder)/f'group_{seed}.json',group)
        return group
    finally:env.close()

def probe(checkpoint,output):
    checkpoint=Path(checkpoint);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    jobs=[]
    for i,seed in enumerate(range(20260820,20260825)):
        scene=('dev_static_x075_fixed080_collision_v1' if i%2==0 else 'dev_static_midshape_v1_x075_fixed080_collision_v1')
        jobs.append((seed,scene,str(checkpoint),str(output)))
    completed=len(list(output.glob('seed_*_goal_*.json')))
    save(output/'status.json',dict(status='running',completed=completed,planned=15,started_at=now()))
    groups=[]
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as pool:
        for future in concurrent.futures.as_completed([pool.submit(probe_group,j) for j in jobs]):
            groups.append(future.result())
            save(output/'status.json',dict(status='running',completed=len(list(output.glob('seed_*_goal_*.json'))),planned=15,updated_at=now()))
    rows=[r for g in groups for r in g['rows']]
    report=dict(checkpoint_sha256=sha(checkpoint),checkpoint=str(checkpoint),groups=groups,episodes=len(rows),
        first_grasp_correct=sum(r['first_grasp_correct'] for r in rows),
        target_ever_pinched=sum(r['target_ever_pinched'] for r in rows),
        full_success=sum(r['success'] for r in rows),any_qualified_success=sum(r['any_qualified_success'] for r in rows),
        limitation='Small fixed-bank goal-response diagnostic; not a held-out generalization estimate.',finished_at=now())
    save(output/'report.json',report)
    save(output/'status.json',dict(status='complete',completed=15,planned=15,updated_at=now()))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--probe',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();probe(args.probe,args.output)
