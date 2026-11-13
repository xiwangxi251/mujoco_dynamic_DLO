"""Fresh deterministic remote rollouts; preserve real states for independent HD rendering."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

SOURCE=Path(__file__).resolve().parents[2]
ROOT=SOURCE.parent.parent
TRAIN=Path(os.environ.get('VIDEO_INPUT_ROOT',str(ROOT/'outputs/targetnode_e7_scratch20m_eval7x10_20261105')))
OUT=Path(os.environ.get('VIDEO_RUN_OUT',str(ROOT/'outputs/targetnode_e7_scratch20m_eval7x10_20261105')))
os.environ.update(PYTHONPYCACHEPREFIX=str(OUT/'cache'),MUJOCO_MENAGERIE_PATH=str(ROOT/'mujoco_menagerie'))
sys.path.insert(0,str(SOURCE/'src'))
import numpy as np
import mujoco
import torch
from stable_baselines3 import PPO
from panda_cable_grasp.rl.environment import make_rl_env,RLConfig
from panda_cable_grasp.rl.penalty_ramp import apply_progress

INPUT=json.loads(Path(os.environ.get('VIDEO_RECORDING_INPUT',str(OUT/'recording_input.json'))).read_text(encoding='utf8'))
CHECKPOINT=Path(os.environ.get('VIDEO_MODEL',str(TRAIN/'inputs/model.zip')))
MODEL_SHA=INPUT['checkpoint_sha256']
MODEL_STEPS=INPUT['checkpoint_steps']
def native(x):
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,np.ndarray):return x.tolist()
 raise TypeError(type(x).__name__)
def save(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);p=path.with_suffix('.tmp');p.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=native),encoding='utf8');p.replace(path)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def create(seed,scene,cameras=True,scenario_names=None):
 cfg=read(TRAIN/'inputs/training_config.json');rl=read(TRAIN/'inputs/wide_rl_config.json')
 rl['action_workspace_path']=str(SOURCE/'src'/rl['action_workspace_path'].split('/src/',1)[1])
 env=make_rl_env(robot='nero',action_mode=cfg['action_mode'],seed=seed,scenario_names=[scene] if scenario_names is None else scenario_names,episode_seconds=15.,rl_config=RLConfig(**rl),controller_profile=cfg['controller_profile'],control_pipeline_config=cfg['control_pipeline_config'],table_execution_guard_enabled=cfg['table_execution_guard_enabled'],table_finger_collision_filter_enabled=False,dynamicvla_cameras_enabled=cameras,workspace_start_protocol='policy_from_initial_v2',workspace_entry_seconds=0.,workspace_reset_attempts=1,replay_bank_dir=TRAIN/'inputs/banks',replay_seed_fallback='error')
 difficulty=0. if scene in ('dev_static_x075_fixed080_collision_v1','dev_static_midshape_v1_x075_fixed080_collision_v1') else 1.
 env.set_rollout_curriculum(2,(scene,),(1.,),{scene:difficulty});env.set_target_selection_phase(2);env.base_env.config.contact_read_cache_enabled=True
 expected=read(TRAIN/'inputs/worker_physics_identity.json');actual=env.execution_configuration()
 assert expected['compiled_hashes']==actual['compiled_hashes'] and expected['robot_execution_layout']==actual['robot_execution_layout']
 return env
def load_policy():
 torch.set_num_threads(1)
 p=PPO.load(CHECKPOINT,device='cpu',custom_objects=dict(learning_rate=0.,lr_schedule=lambda _:0.))
 assert p.num_timesteps==MODEL_STEPS and p.gamma==.995
 assert p.target_selection_state['version']=='target_selection_restored_wide_v1'
 assert p.target_scratch_initialization=={k:v for k,v in read(TRAIN/'inputs/scratch_initialization.json').items() if k!='simulation_steps'}
 return p
def record(job):
 seed,scene,goal=job;folder=OUT/'episodes'/scene/f'seed_{seed}_goal_{goal}'
 assert not (folder/'result.json').exists(),'Never rerun an already recorded episode'
 folder.mkdir(parents=True,exist_ok=True);policy=load_policy();env=create(seed,scene);env.goal.pending_selection_phase=2;apply_progress(env,policy,policy.penalty_ramp_schedule)
 obs,info=env.reset(seed=seed,options={'goal_node_index':goal});b=env.base_env;spec=mujoco.mjtState.mjSTATE_INTEGRATION
 states=[];poses=[];fk=[];rows=[];actions=[];rewards=[];cum=0.;probe=mujoco.MjData(env.model)
 reference=INPUT['initial_state_sha256'][f'{scene}/{seed}']
 def capture(info,reward=None):
  state=np.empty(mujoco.mj_stateSize(env.model,spec));mujoco.mj_getState(env.model,env.data,state,spec);states.append(state);poses.append(env.data.xpos[b.cable_ids].copy())
  mujoco.mj_copyData(probe,env.model,env.data);mujoco.mj_fwdPosition(env.model,probe);fk.append((probe.xpos[b.hand_id]+probe.xmat[b.hand_id].reshape(3,3)@b.GRASP_CENTER_LOCAL).copy())
  rows.append(dict(t=float(env.data.time),action=(actions[-1].tolist() if actions else None),reward=reward,cumulative_reward=cum,grasp_node=env.goal.actual_index(),grasp_nodes=list(env.goal.actual_indices()),grasp_confirmed=bool(env.goal.actual_indices()),primary_grasp_confirmed=bool(b.grasp_confirmed),material_holding=bool(env.goal.material_holding()),goal_match=bool(env.goal.matches()),gripper_closed=bool(env._gripper_closed),success_hold=float(info.get('success_hold',getattr(b,'success_hold',0.))),aperture_mm=float(b.finger_aperture*1000),goal_xyz=env.data.xpos[b.cable_ids[goal]].tolist(),hand_xyz=env._grasp_center_position().tolist(),reward_components={k:float(v) for k,v in info.items() if k.startswith('reward_') and isinstance(v,(int,float,np.number))},pregrasp={k:info[k] for k in ('pregrasp_material_index','pregrasp_material_error','pregrasp_distance','pregrasp_potential','pregrasp_discounted_total','pregrasp_reward_closed','grasp_position_quality_current') if k in info}))
 capture(info);initial_hash=hashlib.sha256(states[0].tobytes()).hexdigest();assert initial_hash==reference
 previous_phi=env.goal.pregrasp_credit.current;last_quality=None;discounted=quality_total=0.
 try:
  for step in range(750):
   action=policy.predict(obs,deterministic=True)[0];obs,reward,done,truncated,info=env.step(action)
   rewards.append(float(reward));actions.append(action);cum+=float(reward);capture(info,float(reward));assert env.goal.index==goal
   assert np.isfinite(action).all() and np.isfinite(rows[-1]['hand_xyz']).all() and np.isfinite(reward)
   phi=env.goal.pregrasp_credit.current;selection=info['reward_pregrasp_selection_progress']
   assert abs(selection-(.995*phi-previous_phi))<1e-8
   discounted+=.995**step*selection;previous_phi=phi
   quality=last_quality
   if env.goal.material_holding():
    e=abs(env.goal.actual_index()-goal);quality=max(-1.,3.*(1.-max(e-2.,0.)/20.))
   change=(quality or 0.)-(last_quality or 0.)
   assert abs(info['reward_grasp_position_quality']-change)<1e-8
   quality_total+=change;last_quality=quality
   assert abs(quality_total-(quality or 0.))<1e-8
   if step%50==0:save(folder/'progress.json',dict(stage='simulation',steps=step+1,planned=750,updated_at=time.time()))
   if done or truncated:break
  assert env.goal.pregrasp_credit.closed and abs(env.goal.pregrasp_credit.discounted_total+env.goal.pregrasp_credit.baseline)<1e-8
  assert abs(discounted+env.goal.pregrasp_credit.baseline)<1e-8 and previous_phi==0.
  meta=dict(seed=seed,scene=scene,goal_node=goal,goal_tolerance=2,frames=len(states),steps=len(rewards),duration=float(env.data.time),task_success=bool(info['success']),first_grasp=env.goal.first_grasp_index,first_correct=bool(env.goal.first_grasp_correct),loaded_lift=bool(info['loaded_lift']),ever_grasped=bool(info['ever_grasped']),ever_confirmed=any(a['grasp_confirmed'] for a in rows),ever_goal_match=any(a['goal_match'] for a in rows),actual_grasp_nodes=sorted({a['grasp_node'] for a in rows if a['grasp_node'] is not None}),max_success_hold=max(a['success_hold'] for a in rows),min_goal_distance=min(np.linalg.norm(np.asarray(a['hand_xyz'])-a['goal_xyz']) for a in rows),episode_return=cum,checkpoint_steps=MODEL_STEPS,checkpoint_sha256=MODEL_SHA,initial_state_sha256=initial_hash,stage=2,model_training_stage=int(policy.target_selection_state['phase']),recording='Fresh remote deterministic rollout from immutable completed-update snapshot; exact states rendered later without physics stepping',initial_reference=dict(path=str(OUT/'recording_input.json'),physical_state_matched=True),reward_ledgers_verified=True,model_observations_unchanged=True,directory=str(folder.relative_to(OUT)),motion_difficulty=float(info['motion_curriculum_difficulty']),target_candidate_count=len(env.goal.candidates),recorded_at=dt.datetime.now(dt.timezone.utc).isoformat())
  meta['first_grasp_error']=None if env.goal.first_grasp_index is None else abs(env.goal.first_grasp_index-goal)
  meta.update(first_grasp_nodes=list(env.goal.first_grasp_indices),actual_grasp_nodes=sorted({node for row in rows for node in row['grasp_nodes']}),target_grasp_scoring_version='any_confirmed_strand_v1')
  meta.update(ever_goal_match=bool(env.goal.target_ever_pinched),
              target_capture_success=bool(info.get('target_capture_success', False)),
              target_capture_hold_high_water=float(info.get('target_capture_hold_high_water', 0.)),
              terminated=bool(done), truncated=bool(truncated),
              termination_reason=info.get('termination_reason'),
              failure_reason=info.get('failure_reason'))
  valid_errors=[abs(a['grasp_node']-goal) for a in rows if a['material_holding'] and a['grasp_node'] is not None]
  meta['best_grasp_error']=min(valid_errors) if valid_errors else None
  cameras={}
  for view,name in [('global','dynamicvla_opst_camera'),('wrist','dynamicvla_wrist_camera')]:
   cid=mujoco.mj_name2id(env.model,mujoco.mjtObj.mjOBJ_CAMERA,name);assert cid>=0
   cameras[view]=dict(name=name,pos=env.model.cam_pos[cid].tolist(),quat=env.model.cam_quat[cid].tolist(),fovy=float(env.model.cam_fovy[cid]),parent_body=mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_BODY,int(env.model.cam_bodyid[cid])),source='src/panda_cable_grasp/env/environment.py EnvConfig and compiled camera rig')
  workspace_path=Path(env.rl_config.action_workspace_path);meta['workspace']=dict(asset=read(workspace_path),path=str(workspace_path),sha256=sha(workspace_path));meta['cameras']=cameras
  np.savez_compressed(folder/'trajectory.npz',states=states,actions=actions,rewards=rewards,cable_xpos=poses,tcp_fk_reference=fk,state_spec=int(spec),frame_times=[a['t'] for a in rows],cable_ids=b.cable_ids,hand_id=b.hand_id,grasp_center_local=b.GRASP_CENTER_LOCAL,table_geom_id=b.table_geom_id)
  env.model.vis.global_.offwidth=1280;env.model.vis.global_.offheight=960;mujoco.mj_saveModel(env.model,str(folder/'model.mjb'))
  save(folder/'trace.json',rows);save(folder/'result.json',meta);save(folder/'progress.json',dict(stage='recorded',steps=len(rewards),frames=len(states),updated_at=time.time()))
  return meta
 finally:env.close()
def main():
 assert sha(CHECKPOINT)==MODEL_SHA
 jobs=[tuple(job) for job in INPUT['jobs']];assert len(jobs) in (2,70)
 planned=len(jobs)
 seed,scene,goal=jobs[0];policy=load_policy();a=create(seed,scene,False);b=create(seed,scene,True)
 try:
  a.goal.pending_selection_phase=b.goal.pending_selection_phase=2
  apply_progress(a,policy,policy.penalty_ramp_schedule);apply_progress(b,policy,policy.penalty_ramp_schedule)
  oa,_=a.reset(seed=seed,options={'goal_node_index':goal});ob,_=b.reset(seed=seed,options={'goal_node_index':goal})
  for _ in range(60):
   np.testing.assert_array_equal(oa,ob);action=policy.predict(oa,deterministic=True)[0]
   oa,ra,da,ta,_=a.step(action);ob,rb,db,tb,_=b.step(action);assert ra==rb and (da,ta)==(db,tb)
   np.testing.assert_array_equal(a.data.qpos,b.data.qpos);np.testing.assert_array_equal(a.data.qvel,b.data.qvel)
  save(OUT/'camera_equivalence.json',dict(steps=60,same_observations_rewards_qpos_qvel=True,formal_training_samples=0))
 finally:a.close();b.close()
 save(OUT/'recording_plan.json',dict(checkpoint=str(CHECKPOINT),checkpoint_sha256=MODEL_SHA,checkpoint_samples=MODEL_STEPS,jobs=jobs,planned_episodes=planned,selection='Seven scenes; fixed seeds20260820..20260829; one uniformly sampled valid material target per episode',rollout_runtime=dict(python=sys.version,mujoco=mujoco.__version__,torch=torch.__version__),native_render=[1280,960,50],recording_only=True))
 results=[]
 pending_jobs=[]
 for job in jobs:
  seed,scene,goal=job;p=OUT/'episodes'/scene/f'seed_{seed}_goal_{goal}'/'result.json'
  if p.exists():
   meta=read(p);assert (meta['seed'],meta['scene'],meta['goal_node'],meta['checkpoint_sha256'])==(seed,scene,goal,MODEL_SHA)
   assert (p.parent/'trajectory.npz').exists() and (p.parent/'trace.json').exists();results.append(meta)
  else:pending_jobs.append(job)
 save(OUT/'worker_ready.json',dict(checkpoint_sha256=MODEL_SHA,planned=planned,preserved_complete=len(results),pending=len(pending_jobs),updated_at=time.time()))
 with concurrent.futures.ProcessPoolExecutor(max_workers=min(int(os.environ.get("VIDEO_RECORD_WORKERS","6")),planned)) as pool:
  pending={pool.submit(record,job):job for job in pending_jobs}
  for future in concurrent.futures.as_completed(pending):
   results.append(future.result());save(OUT/'record_status.json',dict(status='running',completed=len(results),planned=planned,updated_at=time.time()));print('RECORDED',pending[future],flush=True)
 save(OUT/'episodes.json',sorted(results,key=lambda a:(a['scene'],a['seed'],a['goal_node'])));save(OUT/'record_status.json',dict(status='complete',completed=planned,planned=planned,updated_at=time.time()))
if __name__=='__main__':
 try:main()
 except BaseException:
  save(OUT/'record_status.json',dict(status='failed',error=traceback.format_exc(),updated_at=time.time()));raise
