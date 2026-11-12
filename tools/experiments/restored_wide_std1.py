"""Single restored wide-curve, unit-initial-std target run."""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import zipfile

SOURCE=Path(__file__).resolve().parents[2]
ROOT=SOURCE.parent.parent
RUN=ROOT/'outputs/targetnode_e7_restored_wide_std1_20261101'
OLD=ROOT/'outputs/targetnode_e7_10m_20261030/inputs'
DEADLINE='2026-11-01T21:46:35+00:00'
HORIZON=4_000_000
WORKERS=48

def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))

def checkpoint_rl_config(checkpoint):
    """Read the stage config adjacent to its recovery_checkpoints directory."""
    folder = Path(checkpoint).parent
    if folder.name == 'recovery_checkpoints':
        folder = folder.parent
    return read(folder/'training_config.json')['rl_config']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,default=str),encoding='utf8');t.replace(p)
def birth(pid):return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
def environment():
    return dict(os.environ,PYTHONPATH=str(SOURCE/'src'),PYTHONPYCACHEPREFIX=str(RUN/'cache'),
        MUJOCO_MENAGERIE_PATH=str(ROOT/'mujoco_menagerie'),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
        MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TARGET_WIDE_RUN=str(RUN),
        TARGET_WIDE_DEADLINE=DEADLINE)

def verify_model(path,steps=None):
    import torch
    path=Path(path)
    with zipfile.ZipFile(path) as z:
        meta=json.loads(z.read('data'));tensors=[]
        def visit(x):
            if torch.is_tensor(x):tensors.append(x)
            elif isinstance(x,dict):
                for v in x.values():visit(v)
            elif isinstance(x,(tuple,list)):
                for v in x:visit(v)
        for name in ['policy.pth','policy.optimizer.pth']:visit(torch.load(io.BytesIO(z.read(name)),weights_only=True,map_location='cpu'))
    if steps is not None:assert meta['num_timesteps']==steps
    assert all(bool(torch.isfinite(t).all()) for t in tensors)
    return dict(checkpoint=str(path),sha256=sha(path),timesteps=meta['num_timesteps'],updates=meta['_n_updates'],finite_tensors=len(tensors))

def prepare():
    import gymnasium as gym
    import numpy as np
    import torch
    from stable_baselines3 import PPO
    from panda_cable_grasp.rl.environment import RLConfig
    from panda_cable_grasp.rl.target_node import warm_start_policy
    torch.set_num_threads(1)
    (RUN/'inputs').mkdir(parents=True,exist_ok=True)
    base=read(RUN/'inputs/training_config.json')
    config=base['rl_config'].copy()
    config.update(target_selection_course=True,target_selection_wide_reward=True,target_selection_pregrasp_reward=True,target_selection_signed_reward=True,
        action_workspace_path=str(SOURCE/'src/panda_cable_grasp/rl/workspaces/workspace3d_sector_b_prism_20261021.json'))
    save(RUN/'inputs/wide_rl_config.json',config)
    assert sha(OLD/'ordinary_model.zip')=='83e928152bcdce5ded1e985732d0cbee8be1bc9cfc491ebdc858aa1d8dd90e34'
    class ShapeEnv(gym.Env):
        observation_space=gym.spaces.Box(-10,10,(109,),dtype=np.float32)
        action_space=gym.spaces.Box(-1,1,(5,),dtype=np.float32)
        action_mode='task_space_vertical_down'
        rl_config=RLConfig(**config)
        def reset(self,*,seed=None,options=None):return np.zeros(109,dtype=np.float32),{}
    env=ShapeEnv()
    model=PPO('MlpPolicy',env,n_steps=1024,batch_size=512,n_epochs=5,
        policy_kwargs=dict(activation_fn=torch.nn.ReLU,net_arch=dict(pi=[256,256,128],vf=[256,256,128])),seed=20261031)
    identity=warm_start_policy(model,OLD/'ordinary_model.zip')
    model.penalty_ramp_schedule=dict(version='cumulative_samples_v1',reference_workers=48,height_full_samples=480000,safety_full_samples=240000)
    sample=np.random.default_rng(7).normal(size=109).astype(np.float32)
    source=PPO.load(OLD/'ordinary_model.zip',device='cpu',custom_objects=dict(learning_rate=0.,lr_schedule=lambda _:0.,clip_range=.2))
    np.testing.assert_array_equal(model.predict(sample,deterministic=True)[0],source.predict(sample[:99],deterministic=True)[0])
    assert identity['exploration']['initial_action_std']==[1.]*5
    assert bool(torch.all(model.policy.log_std==0.))
    model.save(RUN/'inputs/initial_target_model.zip')
    save(RUN/'inputs/warm_start_identity.json',dict(identity,initial_deterministic_action_exact_match=True,simulation_steps=0))

def training_command(output,target,checkpoint=None,smoke=False):
    steps=0
    if checkpoint:steps=verify_model(checkpoint)['timesteps']
    command=[sys.executable,'-m','panda_cable_grasp.rl.train','--output',str(output),
        '--robot','nero','--control-pipeline','enhanced7_continuous_v1','--rl-config-file',str(RUN/'inputs/wide_rl_config.json'),
        '--target-node-task','--target-reward-profile','session_target_e7_v1','--target-selection-course','--target-selection-wide-reward',
        '--ordinary-reward-profile','session_height_v1','--lift-only-mode','--action-workspace',
        str(SOURCE/'src/panda_cable_grasp/rl/workspaces/workspace3d_sector_b_prism_20261021.json'),
        '--target-u-min','0','--target-u-max','1','--target-node-tolerance','2',
        '--workspace-start-protocol','policy_from_initial_v2','--workspace-entry-seconds','0','--workspace-reset-attempts','1',
        '--no-arm-acceleration-limits','--no-ik-acceleration-constraints','--no-future-geometry',
        '--workspace-scene-family','cable_x075_fixed080_collision_v1','--replay-bank-dir',str(RUN/'inputs/banks'),
        '--replay-seed-fallback','error','--curriculum-stage-steps','0','--eval-freq','0','--eval-workers','0',
        '--episode-seconds','15','--device','cpu','--seed','20261031','--learning-rate-initial','0.0003',
        '--learning-rate-final','0.00003','--entropy-coef-initial','0.01','--entropy-coef-final','0.001',
        '--schedule-total-timesteps',str(4096 if smoke else HORIZON),'--checkpoint-steps','100000',
        '--timesteps',str(target-steps),'--workers',str(4 if smoke else WORKERS),
        '--torch-threads','1','--worker-affinity','none','--n-steps','1024']
    if checkpoint:command+=['--resume',str(checkpoint)]
    else:command+=['--warm-start',str(OLD/'ordinary_model.zip'),'--penalty-ramp-reference-workers','48']
    return command

def summarize_probe(path):
    report=read(path);groups=[]
    for g in sorted(report['groups'],key=lambda x:x['seed']):
        groups.append(dict(seed=g['seed'],targets=g['targets'],first_grasp=[r['first_grasp'] for r in g['rows']],
            first_correct=sum(r['first_grasp_correct'] for r in g['rows']),missing=sum(r['first_grasp'] is None for r in g['rows']),
            first_errors=[None if r['first_grasp'] is None else abs(r['first_grasp']-r['goal']) for r in g['rows']],
            best_errors=[r.get('best_grasp_error') for r in g['rows']],initial_state_sha256=g['initial_state_sha256']))
    return dict(episodes=report['episodes'],first_correct=report['first_grasp_correct'],full_success=report['full_success'],groups=groups)

def supervise(failure_probe=False):
    RUN.mkdir(parents=True,exist_ok=True)
    status_path=RUN/('failure_probe_status.json' if failure_probe else 'pipeline_status.json')
    status=dict(run_id=RUN.name,status='starting',stage='preflight',source=str(SOURCE),supervisor_pid=os.getpid(),
        supervisor_birth=birth(os.getpid()),started_at=now(),heartbeat_at=now(),source_updated_at=now(),
        last_progress_at=now(),completed=0,planned=HORIZON,overall_deadline_at=DEADLINE,
        heartbeat_timeout_seconds=120,progress_timeout_seconds=1800,recovery_attempts=0,recovery_limit=2,
        last_recovery_action=None,last_recovery_at=None,error=None,exit_code=None,diagnostics={},experiment_state='starting')
    save(status_path,status);child=None
    try:
        lock=RUN/('failure_probe.lock' if failure_probe else 'launch.lock')
        with lock.open('x') as f:f.write(str(os.getpid()))
        commit=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
        assert not subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain']).strip()
        status['source_commit']=commit
        manifest=dict(run_id=RUN.name,source=str(SOURCE),source_commit=commit,source_clean=True,
            budget_new_samples=HORIZON,deadline=DEADLINE,workers=WORKERS,recovery_limit=2,
            configuration_sha256=sha(RUN/'inputs/wide_rl_config.json'),ordinary_model_sha256=sha(OLD/'ordinary_model.zip'),
            diagnostics_at_steps=[0,100000,200000,1000000,2000000,4000000],max_new_diagnostic_episodes=90,
            smoke_new_samples=4096,reward_version='target_selection_restored_wide_v1',initial_action_std=[1.]*5,
            exploration_version='reset_unit_std_v1',training_rule='single run to4M irrespective of200k diagnostic; 12h engineering wall bound',
            learning_rate_initial=0.0003,learning_rate_final=0.00003,entropy_initial=0.01,entropy_final=0.001,
            parent_run='targetnode_e7_signed_wide_20261101',baseline_reused=False,
            science='restored original wide grasp curve plus unit initial std; signed difference settlement and discounted pregrasp potential retained; original109D/physics/success/gates; no videos or rule actions',created_at=now())
        if not failure_probe:save(RUN/'launch_manifest.json',manifest)
        status['configuration_sha256']=manifest['configuration_sha256']
        status['manifest_sha256']=sha(RUN/'launch_manifest.json') if not failure_probe else None

        def run_stage(name,command,health_path=None,output=None,target=None,training=False):
            nonlocal child
            attempts=0
            while True:
                status.update(stage=name,status='starting',stage_completed=0,last_progress_at=now(),error=None,exit_code=None)
                last_value=0;last_progress=time.time()
                save(RUN/(name+'_command.json'),dict(command=command,attempt=attempts,created_at=now(),parent_manifest_sha256=status['manifest_sha256']))
                with (RUN/(name+'.stdout.log')).open('ab') as stdout,(RUN/(name+'.stderr.log')).open('ab') as stderr:
                    child=subprocess.Popen(command,cwd=SOURCE,env=environment(),stdout=stdout,stderr=stderr,start_new_session=True)
                    status.update(child_pid=child.pid,child_birth=birth(child.pid),child_pgid=child.pid,command=command)
                    while True:
                        status.update(heartbeat_at=now(),source_updated_at=now())
                        if health_path and Path(health_path).exists():
                            health=read(health_path);value=int(health.get('timesteps',health.get('completed',0)))
                            status['stage_completed']=value
                            if training:
                                status['health']=health
                                if name!='smoke':status['completed']=value
                                if health.get('parameters_finite') is False:raise FloatingPointError('Nonfinite model parameters')
                                if health.get('worker_ready') and health.get('normal_training'):status.update(status='running',experiment_state='training')
                                cp=Path(output)/'latest_complete_checkpoint.json'
                                if cp.exists():status['latest_complete_checkpoint']=read(cp)
                            elif value>0:status.update(status='running',experiment_state='diagnostic')
                            if value>last_value:last_value=value;last_progress=time.time();status['last_progress_at']=now()
                        status['progress_deadline_at']=dt.datetime.fromtimestamp(last_progress+1800,dt.timezone.utc).isoformat()
                        save(status_path,status)
                        code=child.poll()
                        if code is not None:break
                        if time.time()-last_progress>1800:raise TimeoutError('Progress expired; child group retained for exact diagnosis')
                        if dt.datetime.now(dt.timezone.utc)>dt.datetime.fromisoformat(DEADLINE):
                            # Own process group only; callbacks begin graceful exit ten minutes earlier.
                            if birth(child.pid)==status['child_birth']:os.killpg(child.pid,signal.SIGTERM)
                            raise TimeoutError('12h engineering wall deadline reached; own child group stopped, checkpoints retained')
                        time.sleep(10)
                status['exit_code']=code
                if code==0:break
                if failure_probe:raise RuntimeError('Intentional failed child exit '+str(code))
                # Only complete compatible update checkpoints; no duplicate group.
                live=[]
                for p in Path('/proc').iterdir():
                    if p.name.isdigit():
                        try:
                            fields=(p/'stat').read_text().rsplit(')',1)[1].split()
                            if int(fields[2])==status['child_pgid']:live.append(int(p.name))
                        except (OSError,ValueError):pass
                if live:raise RuntimeError('Failed child retains live group '+str(live))
                cp=Path(output)/'latest_complete_checkpoint.json' if output else None
                if not training or not cp or not cp.exists() or attempts>=2 or status['recovery_attempts']>=2:raise RuntimeError(name+' exit '+str(code))
                verified=verify_model(read(cp)['checkpoint'])
                assert verified['sha256']==read(cp)['sha256'] and verified['timesteps']<target
                with zipfile.ZipFile(verified['checkpoint']) as z:
                    m=json.loads(z.read('data'));assert m['target_selection_state']['version']=='target_selection_restored_wide_v1'
                    assert m['training_global_schedule']['total_timesteps']==(4096 if name=='smoke' else HORIZON)
                    assert m['target_warm_start_exploration']['initial_action_std']==[1.]*5
                checkpoint_cfg=checkpoint_rl_config(verified['checkpoint'])
                assert all(checkpoint_cfg.get(k)==v for k,v in read(RUN/'inputs/wide_rl_config.json').items())
                attempts+=1;status['recovery_attempts']+=1
                status.update(last_recovery_action='Resume compatible completed PPO update',last_recovery_at=now())
                output=Path(str(output)+'_resume'+str(attempts))
                command=training_command(output,target,Path(verified['checkpoint']),smoke=name=='smoke')
                health_path=output/'training_health.json'
                save(RUN/(name+'_recovery'+str(attempts)+'.json'),dict(verified=verified,old_group_absent=True,command=command,output=str(output),at=now()))
            return Path(output) if output else None

        if failure_probe:
            run_stage('intentional_failure',[sys.executable,'-c','raise RuntimeError("intentional failed child")'])
            return
        smoke=run_stage('smoke',training_command(RUN/'smoke',4096,smoke=True),RUN/'smoke/training_health.json',RUN/'smoke',4096,True)
        verify_model(smoke/'final_model.zip',4096)
        previous=None
        for step in [0,100000,200000,1000000,2000000,4000000]:
            if step:
                output=RUN/('train_'+str(step))
                output=run_stage('train_'+str(step),training_command(output,step,previous),output/'training_health.json',output,step,True)
                model=output/'final_model.zip';verified=verify_model(model)
                health=read(output/'training_health.json')
                assert health['parameters_finite'] and health['normal_training']
                audit=read(output/'worker_configuration_audit.json');expected=read(RUN/'inputs/worker_physics_identity.json')
                assert all(w['compiled_hashes']==expected['compiled_hashes'] and w['robot_execution_layout']==expected['robot_execution_layout'] for w in audit)
                save(output/'training_summary.json',dict(verified,normal_training=True,worker_physics_match=True))
                if verified['timesteps']!=step:
                    latest=read(output/'latest_complete_checkpoint.json')
                    verified=verify_model(latest['checkpoint']);previous=Path(verified['checkpoint'])
                    status.update(status='budget_stopped',experiment_state='wall_budget_stopped',completed=verified['timesteps'],report=str(output/'training_summary.json'))
                    break
                previous=model
            else:model=RUN/'inputs/initial_target_model.zip'
            folder=RUN/('probe_'+str(step))
            if step==0 and (folder/'report.json').exists():
                reused=read(folder/'report.json')
                assert reused['episodes']==15 and reused['checkpoint_sha256']==sha(model)
                assert len(list(folder.glob('seed_*_goal_*.json')))==15
            else:
                run_stage('probe_'+str(step),[sys.executable,str(SOURCE/'tools/experiments/wide_reward_probe.py'),'--probe',str(model),'--output',str(folder)],folder/'status.json')
            summary=summarize_probe(folder/'report.json');assert summary['episodes']==15
            if status['diagnostics']:
                baseline=status['diagnostics']['0']
                for a,b in zip(baseline['groups'],summary['groups']):
                    assert a['targets']==b['targets'] and a['initial_state_sha256']==b['initial_state_sha256']
            status['diagnostics'][str(step)]=summary;save(RUN/'diagnostic_summary.json',status['diagnostics'])
            save(status_path,status)
        else:
            status.update(status='complete',experiment_state='complete',completed=HORIZON,stage='ready')
        save(RUN/'report.json',dict(status=status['status'],completed=status['completed'],planned=HORIZON,
            diagnostics=status['diagnostics'],source_commit=commit,final_checkpoint=str(previous),finished_at=now()))
        status['report']=str(RUN/'report.json')
    except BaseException:
        status.update(status='failed',experiment_state='failed',error=traceback.format_exc(),
            child_alive=child is not None and child.poll() is None,exit_code=child.poll() if child else None)
    status.update(heartbeat_at=now(),source_updated_at=now());save(status_path,status)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--failure-probe',action='store_true')
    args=parser.parse_args();os.environ.update(environment());sys.path.insert(0,str(SOURCE/'src'))
    if args.prepare:prepare()
    else:supervise(args.failure_probe)
