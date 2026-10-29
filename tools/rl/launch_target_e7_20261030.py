import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path('/home/hxai/mujoco')
RUN = ROOT/'outputs/targetnode_e7_10m_20261030'
SOURCE = ROOT/'worktrees/targetnode-e7-10m-20261030'
PYTHON = ROOT/'envs/ppo-panda-cpu-20261022/bin/python'
MODEL_SHA = '83e928152bcdce5ded1e985732d0cbee8be1bc9cfc491ebdc858aa1d8dd90e34'
BANK_SHA = '5752a3c22b414f09be0b112cca838b84a54a9f686a69682dc9305aa1996979c5'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now(): return dt.datetime.now(dt.timezone.utc).isoformat()
def atomic(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2,default=str)); temporary.replace(path)
def environment():
    return dict(PATH=str(PYTHON.parent)+':/usr/bin:/bin', HOME='/home/hxai', USER='hxai', LANG='C.UTF-8',
        PYTHONPATH=str(SOURCE/'src'), PYTHONPYCACHEPREFIX=str(RUN/'cache'),
        OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
        CUDA_VISIBLE_DEVICES='', MUJOCO_GL='egl', MUJOCO_MENAGERIE_PATH=str(ROOT/'mujoco_menagerie'))
def common():
    return ['--robot','nero','--control-pipeline','enhanced7_continuous_v1',
        '--rl-config-file',str(RUN/'inputs/target_rl_config.json'),
        '--target-node-task','--target-reward-profile','session_target_e7_v1',
        '--ordinary-reward-profile','session_height_v1','--lift-only-mode',
        '--action-workspace',str(SOURCE/'src/panda_cable_grasp/rl/workspaces/workspace3d_sector_b_prism_20261021.json'),
        '--target-u-min','0','--target-u-max','1','--target-node-tolerance','2',
        '--workspace-start-protocol','policy_from_initial_v2','--workspace-entry-seconds','0','--workspace-reset-attempts','1',
        '--no-arm-acceleration-limits','--no-ik-acceleration-constraints','--no-future-geometry',
        '--workspace-scene-family','cable_x075_fixed080_collision_v1',
        '--replay-bank-dir',str(RUN/'inputs/banks'),'--replay-seed-fallback','resample',
        '--curriculum-stage-steps','0','--eval-freq','0','--eval-workers','0',
        '--episode-seconds','15','--device','cpu','--seed','20261030',
        '--learning-rate-initial','0.0001','--learning-rate-final','0.00003',
        '--entropy-coef-initial','0.005','--entropy-coef-final','0.001',
        '--schedule-total-timesteps','10000000','--checkpoint-steps','200000']

def prepare_inputs():
    assert sha(RUN/'inputs/ordinary_model.zip') == MODEL_SHA
    assert sha(RUN/'inputs/banks/replay_src_shape_fixed080_collision_v1.npz') == BANK_SHA
    saved=json.loads((RUN/'inputs/training_config.json').read_text())
    assert saved['robot']=='nero' and saved['controller_profile']=='enhanced7_continuous_v1'
    assert not saved['future_geometry_enabled'] and not saved['target_node_task']
    with zipfile.ZipFile(RUN/'inputs/ordinary_model.zip') as archive:
        assert json.loads(archive.read('data'))['num_timesteps']==20_000_000
    values=saved['rl_config'].copy()
    values.update(target_node_task=True, target_reward_profile='session_target_e7_v1',
        target_u_min=0., target_u_max=1., target_node_tolerance=2,
        action_workspace_path=str(SOURCE/'src/panda_cable_grasp/rl/workspaces/workspace3d_sector_b_prism_20261021.json'))
    values['action_workspace_sha256']=sha(values['action_workspace_path'])
    atomic(RUN/'inputs/target_rl_config.json', values)
    atomic(RUN/'input_identity.json',dict(model_sha256=MODEL_SHA, source_samples=20_000_000,
        bank_sha256=BANK_SHA, target_rl_sha256=sha(RUN/'inputs/target_rl_config.json'),new_sample_budget=10_000_000))

def preflight():
    os.environ.update(environment()); sys.path.insert(0,str(SOURCE/'src'))
    import numpy as np
    import mujoco,torch,stable_baselines3
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv
    from panda_cable_grasp.rl import train
    from panda_cable_grasp.rl.target_node import warm_start_policy
    from panda_cable_grasp.rl.target_e7 import PROFILE
    sys.argv=['train',*common(),'--warm-start',str(RUN/'inputs/ordinary_model.zip')]
    args=train.parse_args(); cfg=train.rl_config_from_args(args)
    assert cfg.target_reward_profile==PROFILE and cfg.reward_slip==0.
    assert cfg.lift_only_mode_enabled and cfg.yaw_control_mode=='instantaneous'
    assert (cfg.translation_delta_scale,cfg.yaw_delta_scale)==(.018,.08)
    records=[]
    with np.load(RUN/'inputs/banks/replay_src_shape_fixed080_collision_v1.npz') as bank:
        check_seed=int(bank['seeds'][0])
    for robot in ['nero','panda']:
        args.robot=robot
        env=train.make_configured_env(args,seed=check_seed,scenario_names=args.training_scenario_names)
        try:
            for scene in args.training_scenario_names:
                env.set_rollout_curriculum(0, (scene,), (1.,), {scene: 0. if 'static' in scene else 1.})
                obs,info=env.reset(seed=check_seed)
                assert obs.shape==(109,) and np.isfinite(obs).all()
                assert abs(env.data.time)<1e-12
                index=env.goal.index
                initial=env.data.qpos.copy()
                obs2,info2=env.reset(seed=check_seed,options={'goal_node_index':int(env.goal.candidates[-1])})
                assert np.array_equal(initial,env.data.qpos), f'Target selection changed physics: {robot} {scene} {np.max(np.abs(initial-env.data.qpos))}'
                obs,info=env.reset(seed=check_seed)
                assert env.goal.index==index
                for _ in range(3):
                    obs,reward,done,truncated,info=env.step(np.zeros(5))
                    assert env.goal.index==index and np.isfinite(reward)
                records.append(dict(robot=robot,scene=scene,goal=index,candidates=len(env.goal.candidates),finite=True))
        finally: env.close()
    args.robot='nero'
    vector=DummyVecEnv([lambda: train.make_configured_env(args,seed=20261030,scenario_names=args.training_scenario_names)])
    try:
        destination=PPO('MlpPolicy',vector,device='cpu',n_steps=128,batch_size=128,
            policy_kwargs=dict(activation_fn=torch.nn.ReLU,net_arch=dict(pi=[256,256,128],vf=[256,256,128])))
        transferred=warm_start_policy(destination,RUN/'inputs/ordinary_model.zip')
        original=PPO.load(RUN/'inputs/ordinary_model.zip',device='cpu')
        obs=vector.reset()
        a,_=original.predict(obs[:,:99],deterministic=True)
        b,_=destination.predict(obs,deterministic=True)
        assert np.allclose(a,b,atol=1e-7), 'Warm start changed initial actions'
        assert destination.num_timesteps==0 and destination._n_updates==0
        assert not destination.policy.optimizer.state
        obs[:,99:]=np.arange(10)
        c,_=destination.predict(obs,deterministic=True)
        assert np.array_equal(b,c), 'New goal columns not zero initialized'
    finally: vector.close()
    atomic(RUN/'preflight.json',dict(verified_at=now(),scenarios=records,warm_start=transferred,
        action_transfer_equal=True,new_optimizer=True,new_sample_counter=True,
        versions=dict(mujoco=mujoco.__version__,torch=torch.__version__,sb3=stable_baselines3.__version__)))
    print(json.dumps(dict(preflight='passed',scenario_robot_pairs=len(records))))

def launch(stage):
    if stage=='formal':
        smoke=json.loads((RUN/'smoke/status.json').read_text())
        failed=json.loads((RUN/'failure_probe/status.json').read_text())
        assert smoke['status']=='complete' and smoke['completed']==1600 and smoke['health']['normal_training']
        assert failed['status']=='failed' and failed['exit_code']!=0
        assert (RUN/'preflight.json').exists() and (RUN/'native_tests.txt').exists()
        assert '49 passed' in (RUN/'native_tests.txt').read_text()
        assert '7 passed' in (RUN/'course_tests.txt').read_text()
        assert not subprocess.check_output(['git','status','--porcelain'],cwd=SOURCE).strip()
    output=RUN/stage
    if output.exists():
        raise RuntimeError('Existing stage preserved; do not launch duplicate: '+str(output))
    output.mkdir()
    budget=10_000_000 if stage=='formal' else 64 if stage=='report_probe' else 1600
    workers=48 if stage=='formal' else 2
    command=[str(PYTHON),'-m','panda_cable_grasp.rl.train','--output',str(output),*common(),
        '--warm-start',str(RUN/'inputs/ordinary_model.zip'),'--timesteps',str(budget),
        '--workers',str(workers),'--torch-threads','1','--worker-affinity','none']
    if stage in {'smoke','report_probe'}: command+=['--n-steps','128','--batch-size','128','--n-epochs','2']
    if stage.startswith('failure_probe'):command=[str(PYTHON),'-c',"raise RuntimeError('Intentional target E7 supervisor failure probe')"]
    identity=json.loads((RUN/'source_identity.json').read_text()) if (RUN/'source_identity.json').exists() else {}
    manifest=dict(run_id=RUN.name,stage=stage,output=str(output),cwd=str(SOURCE),command=command,
        environment=environment(),budget=budget,workers=workers,created_at=now(),
        progress_timeout_seconds=1800,source_interval_seconds=10 if stage=='formal' else 2,
        recovery_limit=2,initial_wall_budget_seconds=72*3600 if stage=='formal' else 1800,
        source_commit=identity.get('commit'),source_identity=str(RUN/'source_identity.json'))
    manifest['configuration_sha256']=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    atomic(output/'launch_manifest.json',manifest)
    stamp=dt.datetime.now(dt.timezone.utc)
    atomic(output/'status.json',dict(run_id=RUN.name,stage=stage,status='starting',experiment_state='starting',
        heartbeat_at=stamp.isoformat(),source_updated_at=stamp.isoformat(),last_progress_at=stamp.isoformat(),
        heartbeat_timeout_seconds=120,progress_deadline_at=(stamp+dt.timedelta(seconds=1800)).isoformat(),
        overall_deadline_at=(stamp+dt.timedelta(seconds=manifest['initial_wall_budget_seconds'])).isoformat(),
        completed=0,planned=budget,recovery_attempts=0,recovery_limit=2,last_recovery_action=None,last_recovery_at=None,
        error=None,exit_code=None,configuration_sha256=manifest['configuration_sha256'],
        result_path=str(output/'final_model.zip'),report_path=str(output/'training_summary.json'),
        source_commit=identity.get('commit'),source_manifest_sha256=sha(RUN/'source_identity.json') if identity else None))
    with (output/'supervisor.stdout.log').open('ab') as out,(output/'supervisor.stderr.log').open('ab') as err:
        child=subprocess.Popen([str(PYTHON),str(SOURCE/'tools/rl/supervise_training.py'),str(output/'launch_manifest.json')],
            cwd=SOURCE,env=environment(),stdout=out,stderr=err,start_new_session=True,stdin=subprocess.DEVNULL)
    atomic(output/'launch_receipt.json',dict(supervisor_pid=child.pid,launched_at=now()))
    print(json.dumps(dict(stage=stage,pid=child.pid,output=str(output))))

if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='prepare': prepare_inputs()
    elif mode=='preflight': preflight()
    else: launch(mode)
