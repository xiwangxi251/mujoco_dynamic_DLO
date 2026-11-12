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
RUN=ROOT/'outputs/targetnode_e7_selection_pilot_20261030'
INPUT=ROOT/'outputs/targetnode_e7_videos5_20261030/inputs'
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
    rl['action_workspace_path']=str(SOURCE/'src'/rl['action_workspace_path'].split('/src/',1)[1])
    rl['target_selection_course']=False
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
            closest=float('inf');confirmed=[];trace=[]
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
                    actual=actual,confirmed=bool(env.base_env.grasp_confirmed),match=bool(env.goal.matches())))
                if done or truncated:break
            row=dict(seed=seed,scene=scene,goal=target,initial_state_sha256=digest,
                initial_action=initial_action,first_grasp=env.goal.first_grasp_index,
                first_grasp_correct=bool(env.goal.first_grasp_correct),
                target_ever_pinched=bool(info['target_ever_pinched']),
                any_qualified_success=bool(info['any_qualified_success']),success=bool(info['success']),
                actual_grasp_nodes=sorted(set(confirmed)),min_goal_distance=closest,
                steps=step+1,return_sum=sum(f['reward'] for f in trace))
            rows.append(row)
            save(result_path,dict(result=row,trace=trace,checkpoint_sha256=checkpoint_sha))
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
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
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

def common(output,timesteps,smoke=False):
    return [sys.executable,'-m','panda_cable_grasp.rl.train','--output',str(output),
        '--robot','nero','--control-pipeline','enhanced7_continuous_v1',
        '--rl-config-file',str(RUN/'inputs/selection_rl_config.json'),'--target-node-task',
        '--target-reward-profile','session_target_e7_v1','--target-selection-course',
        '--ordinary-reward-profile','session_height_v1','--lift-only-mode',
        '--action-workspace',str(SOURCE/'src/panda_cable_grasp/rl/workspaces/workspace3d_sector_b_prism_20261021.json'),
        '--target-u-min','0','--target-u-max','1','--target-node-tolerance','2',
        '--workspace-start-protocol','policy_from_initial_v2','--workspace-entry-seconds','0','--workspace-reset-attempts','1',
        '--no-arm-acceleration-limits','--no-ik-acceleration-constraints','--no-future-geometry',
        '--workspace-scene-family','cable_x075_fixed080_collision_v1',
        '--replay-bank-dir',str(INPUT/'banks'),'--replay-seed-fallback','error',
        '--curriculum-stage-steps','0','--eval-freq','0','--eval-workers','0',
        '--episode-seconds','15','--device','cpu','--seed','20261031',
        '--learning-rate-initial','0.0001','--learning-rate-final','0.00003',
        '--entropy-coef-initial','0.005','--entropy-coef-final','0.001',
        '--schedule-total-timesteps',str(timesteps),'--checkpoint-steps','50000',
        '--warm-start',str(ROOT/'outputs/targetnode_e7_10m_20261030/ordinary_model.zip'),
        '--timesteps',str(timesteps),'--workers','2' if smoke else '4',
        '--torch-threads','1','--worker-affinity','none','--n-steps','1024',
        '--penalty-ramp-reference-workers','48']

def supervise(failure_probe=False, continuation=False):
    RUN.mkdir(parents=True,exist_ok=True)
    name='failure_probe' if failure_probe else 'pipeline'
    parent=read(RUN/'pipeline_status.json') if continuation else None
    original_start=parent['started_at'] if parent else now()
    manifest_path=RUN/('manifest_continuation1.json' if continuation else 'manifest.json')
    status=dict(run_id=RUN.name,status='starting',stage='preparing',supervisor_pid=os.getpid(),
        supervisor_birth=process_birth(os.getpid()),started_at=original_start,heartbeat_at=now(),
        last_progress_at=now(),completed=0,planned=200000,recovery_attempts=0,recovery_limit=0,
        heartbeat_timeout_seconds=120,progress_timeout_seconds=1800,wall_budget_seconds=10800,
        error=None,exit_code=None,source=str(SOURCE),manifest=str(manifest_path))
    if parent:
        save(RUN/'failure_history/original_pipeline_status.json',parent)
        status.update(continuation_started_at=now(),parent_manifest_sha256=parent['manifest_sha256'],
            continuation_action='Complete only six never-executed episodes with separated valid targets; reuse nine immutable results')
    path=RUN/f'{name}_status.json';save(path,status)
    child=None;started=time.monotonic()-(dt.datetime.now(dt.timezone.utc)-dt.datetime.fromisoformat(original_start)).total_seconds()
    try:
        if failure_probe:
            stages=[('intentional_failure',[sys.executable,'-c','raise RuntimeError("intentional supervisor probe")'],None)]
        else:
            if continuation:
                receipt=read(RUN/'continuation_preflight.json')
                if not receipt.get('old_process_groups_absent') or parent['status']!='failed':
                    raise RuntimeError('Independent old-process absence evidence and failed parent required')
                if sha(RUN/'manifest.json')!=parent['manifest_sha256']:
                    raise RuntimeError('Parent manifest identity changed')
                for relative,digest in receipt['preserved_episode_sha256'].items():
                    if sha(RUN/relative)!=digest:raise RuntimeError('Preserved episode identity changed')
                if (RUN/'smoke').exists() or (RUN/'pilot').exists():
                    raise RuntimeError('Continuation only permitted before any training has started')
            with (RUN/('pipeline.continuation1.lock' if continuation else 'pipeline.lock')).open('x') as lock:lock.write(str(os.getpid()))
            assert sha(INPUT/'checkpoint.zip')=='087c838958a577af0d0efacbe25c435b575b7a0dd9a7cde80d59d820cfc069e2'
            assert sha(ROOT/'outputs/targetnode_e7_10m_20261030/ordinary_model.zip')=='83e928152bcdce5ded1e985732d0cbee8be1bc9cfc491ebdc858aa1d8dd90e34'
            values=read(INPUT/'training_config.json')['rl_config']
            values.update(target_selection_course=True,action_workspace_path=str(SOURCE/'src/panda_cable_grasp/rl/workspaces/workspace3d_sector_b_prism_20261021.json'))
            save(RUN/'inputs/selection_rl_config.json',values)
            stages=[('baseline_goal_probe',[sys.executable,str(Path(__file__)),'--probe',str(INPUT/'checkpoint.zip'),'--output',str(RUN/'baseline_goal_probe')],RUN/'baseline_goal_probe/status.json'),
                ('ppo_smoke',common(RUN/'smoke',4096,True),RUN/'smoke/training_health.json'),
                ('pilot_training',common(RUN/'pilot',200000),RUN/'pilot/training_health.json'),
                ('pilot_goal_probe',[sys.executable,str(Path(__file__)),'--probe',str(RUN/'pilot/final_model.zip'),'--output',str(RUN/'pilot_goal_probe')],RUN/'pilot_goal_probe/status.json')]
            commit=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],creationflags=FLAGS,text=True).strip()
            dirty=subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain'],creationflags=FLAGS,text=True)
            if dirty:raise RuntimeError('Freeze a clean task commit before launching')
            manifest=dict(run_id=RUN.name,source=str(SOURCE),source_commit=commit,source_clean=True,
                commands=[dict(stage=n,command=c) for n,c,_ in stages],protocol=__import__('panda_cable_grasp.rl.target_selection',fromlist=['PROTOCOL']).PROTOCOL,
                input_config_sha256=sha(RUN/'inputs/selection_rl_config.json'),pilot_new_samples=200000,
                smoke_samples=4096,wall_budget_seconds=10800,recovery_limit=0,workers=4,
                training_source='ordinary enhanced7 20M; zero new goal columns; fresh optimizer/counter',
                ordinary_model_sha256=sha(ROOT/'outputs/targetnode_e7_10m_20261030/ordinary_model.zip'),
                diagnostic_reference_sha256=sha(INPUT/'checkpoint.zip'),created_at=now())
            manifest.update(parent_manifest_sha256=parent['manifest_sha256'] if parent else None,
                original_started_at=original_start,diagnostic_target_rule='20/50/80 percentiles; when tolerance regions overlap, valid endpoints and max-min middle',
                target_overrides_for_original_missing_groups={'20260822':[2,8,15],'20260824':[25,32,39]},
                preserved_episode_count=9 if continuation else 0)
            save(manifest_path,manifest);status['manifest_sha256']=sha(manifest_path)
        for name,command,progress in stages:
            status.update(stage=name,status='starting',stage_completed=0,last_progress_at=now())
            last_progress=time.monotonic();last_value=-1
            out=RUN/f'{name}.stdout.log';err=RUN/f'{name}.stderr.log'
            with out.open('ab') as stdout,err.open('ab') as stderr:
                child=subprocess.Popen(command,cwd=SOURCE,env=environment(),stdout=stdout,stderr=stderr,creationflags=FLAGS)
                status.update(child_pid=child.pid,child_birth=process_birth(child.pid),command=command)
                while True:
                    status['heartbeat_at']=status['source_updated_at']=now()
                    if progress and progress.exists():
                        data=read(progress);value=data.get('timesteps',data.get('completed',0))
                        status['stage_completed']=value
                        if name in ('pilot_training','ppo_smoke'):status['health']=data
                        if name=='pilot_training':status['completed']=value
                        if value>last_value:
                            last_value=value;last_progress=time.monotonic();status['last_progress_at']=now()
                        if data.get('worker_ready') or value>0:status['status']='running'
                    status['progress_deadline_at']=dt.datetime.fromtimestamp(time.time()+max(0,1800-(time.monotonic()-last_progress)),dt.timezone.utc).isoformat()
                    code=child.poll();save(path,status)
                    if code is not None:
                        if code:raise RuntimeError(f'{name} exited {code}: '+err.read_text(errors='replace')[-5000:])
                        if name in ('ppo_smoke','pilot_training'):
                            folder=RUN/('smoke' if name=='ppo_smoke' else 'pilot')
                            with zipfile.ZipFile(folder/'final_model.zip') as archive:meta=json.loads(archive.read('data'))
                            expected=4096 if name=='ppo_smoke' else 200000
                            if meta['num_timesteps']!=expected or not status['health'].get('normal_training') or not status['health'].get('parameters_finite'):
                                raise RuntimeError('Exact budget or finite normal PPO evidence missing')
                            audit=read(folder/'worker_configuration_audit.json')
                            physics=read(INPUT/'worker_physics_identity.json')
                            for worker in audit:
                                if worker['compiled_hashes']!=physics['compiled_hashes'] or worker['robot_execution_layout']!=physics['robot_execution_layout']:
                                    raise RuntimeError('Pilot worker physics differs from frozen training reference')
                            save(folder/'training_summary.json',dict(timesteps=expected,normal_training=True,parameters_finite=True,sha256=sha(folder/'final_model.zip')))
                        break
                    if time.monotonic()-last_progress>1800 or time.monotonic()-started>10800:
                        raise RuntimeError('Progress or wall deadline exceeded; child preserved for exact-identity handoff')
                    time.sleep(5)
        baseline=read(RUN/'baseline_goal_probe/report.json');pilot=read(RUN/'pilot_goal_probe/report.json')
        report=dict(status='complete',pilot_new_samples=200000,smoke_samples=4096,
            baseline={k:baseline[k] for k in ('episodes','first_grasp_correct','target_ever_pinched','full_success','any_qualified_success')},
            pilot={k:pilot[k] for k in ('episodes','first_grasp_correct','target_ever_pinched','full_success','any_qualified_success')},
            limitation='Different adaptation budgets: old reference has 8.8M samples, pilot has 200k from ordinary20M. Small paired-bank diagnostic, no causal improvement or generalization claim.',finished_at=now())
        save(RUN/'report.json',report)
        status.update(status='complete',stage='ready',completed=200000,report=str(RUN/'report.json'),heartbeat_at=now())
    except BaseException:
        status.update(status='failed',error=traceback.format_exc(),exit_code=child.poll() if child else None,
            child_alive=child is not None and child.poll() is None,heartbeat_at=now())
    save(path,status)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--probe',type=Path);parser.add_argument('--output',type=Path)
    parser.add_argument('--failure-probe',action='store_true')
    parser.add_argument('--continue-unstarted',action='store_true');args=parser.parse_args()
    os.environ.update(environment());sys.path.insert(0,str(SOURCE/'src'))
    if args.probe:probe(args.probe,args.output)
    else:supervise(args.failure_probe,args.continue_unstarted)
