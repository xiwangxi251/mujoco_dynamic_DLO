"""Native local named-camera rendering of freshly recorded exact integration states."""
import os
os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl')
import concurrent.futures
import multiprocessing
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
import traceback
import sys
import numpy as np
import mujoco
from signed_video_overlay import annotate

ROOT=Path(__file__).resolve().parents[2].parent.parent
OUT=Path(os.environ.get('VIDEO_RUN_OUT',str(ROOT/'outputs/targetnode_e7_scratch20m_eval7x10_20261105')))
FFMPEG=Path(os.environ.get('FFMPEG','/usr/bin/ffmpeg'));FFPROBE=Path(os.environ.get('FFPROBE','/usr/bin/ffprobe'))
FLAGS=0
def save(p,x):
 p=Path(p);t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False),encoding='utf8');t.replace(p)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def boundary(model,table,workspace):
 asset=workspace['asset'];center=np.asarray(asset['center_xy_m']);top=float(model.geom_pos[table,2]+model.geom_size[table,2]);lines=[]
 for r0,r1,a0,a1,z0,z1 in asset['cells_r_theta_z']:
  angles=np.linspace(a0,a1,81)*np.pi/180.
  for h in (z0,z1):
   for radius in (r0,r1):lines.append(np.column_stack((center[0]+radius*np.cos(angles),center[1]+radius*np.sin(angles),np.full(81,top+h))))
   for angle in (angles[0],angles[-1]):lines.append(np.array([[center[0]+r0*np.cos(angle),center[1]+r0*np.sin(angle),top+h],[center[0]+r1*np.cos(angle),center[1]+r1*np.sin(angle),top+h]]))
  for radius in (r0,r1):
   for angle in (angles[0],angles[-1]):lines.append(np.array([[center[0]+radius*np.cos(angle),center[1]+radius*np.sin(angle),top+z0],[center[0]+radius*np.cos(angle),center[1]+radius*np.sin(angle),top+z1]]))
 return lines
def render(meta):
 identity=multiprocessing.current_process()._identity
 devices=os.environ.get('VIDEO_RENDER_GPUS','3,5').split(',')
 os.environ['MUJOCO_EGL_DEVICE_ID']=devices[(identity[0]-1)%len(devices) if identity else 0]
 folder=OUT/meta['directory']
 assert not (folder/'render_verification.json').exists(),'Do not re-render completed cases blindly'
 trace=read(folder/'trace.json');pack=np.load(folder/'trajectory.npz');states=pack['states'];times=pack['frame_times'];ids=pack['cable_ids'].astype(int);hand=int(pack['hand_id']);offset=pack['grasp_center_local'];spec=mujoco.mjtState(int(pack['state_spec']))
 assert len(states)==len(trace)==meta['frames'] and len(states)==meta['steps']+1
 assert np.max(np.abs(times[:-1]-np.arange(len(states)-1)*.02))<1e-8
 assert 0.<times[-1]-times[-2]<=.02000001
 terminal_partial=abs(times[-1]-(len(states)-1)*.02)>1e-8
 timing=[]
 if terminal_partial:
  vf=f'settb=expr=1/500,setpts=if(eq(N\\,{len(states)-1})\\,{int(round(times[-1]*500))}\\,N*10)'
  timing=['-vf',vf,'-enc_time_base','1:500','-fps_mode','passthrough']
  # Keep the final sample visible in MP4 even when it ends a partial control step.
  timing+=['-bsf:v',f'setts=duration=if(eq(N\\,{len(states)-1})\\,10\\,DURATION)',
           '-use_editlist','0']
 model=mujoco.MjModel.from_binary_path(str(folder/'model.mjb'));model.vis.global_.offwidth=1280;model.vis.global_.offheight=960
 data=mujoco.MjData(model);renderer=mujoco.Renderer(model,height=960,width=1280);option=mujoco.MjvOption();option.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT]=False
 lines=boundary(model,int(pack['table_geom_id']),meta['workspace']);views={'global':'dynamicvla_opst_camera','wrist':'dynamicvla_wrist_camera'};writers={};logs={};cached_error=state_error=fk_error=0.;started=time.time()
 for view,camera in views.items():
  cid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_CAMERA,camera);assert cid>=0
  np.testing.assert_array_equal(model.cam_pos[cid],meta['cameras'][view]['pos']);np.testing.assert_array_equal(model.cam_quat[cid],meta['cameras'][view]['quat']);assert float(model.cam_fovy[cid])==meta['cameras'][view]['fovy']
  existing=folder/(view+'_annotated.mp4')
  if existing.exists():
   assert existing.resolve().is_relative_to(OUT.resolve())
   existing.rename(existing.with_name(existing.stem+f'.partial_{time.time_ns()}.mp4'))
  logs[view]=(folder/(view+'_encoder.log')).open('ab')
  writers[view]=subprocess.Popen([str(FFMPEG),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x960','-r','50','-i','-']+timing+['-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','16','-g','12','-keyint_min','12','-sc_threshold','0','-bf','0','-pix_fmt','yuv420p','-movflags','+faststart',str(folder/(view+'_annotated.mp4'))],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=logs[view],creationflags=FLAGS)
 try:
  for j,state in enumerate(states):
   mujoco.mj_setState(model,data,state,spec);mujoco.mj_forward(model,data);before=np.empty_like(state);mujoco.mj_getState(model,data,before,spec);np.testing.assert_array_equal(before,state)
   actual=data.xpos[hand]+data.xmat[hand].reshape(3,3)@offset;fk_error=max(fk_error,float(np.max(np.abs(actual-pack['tcp_fk_reference'][j]))));assert fk_error<1e-10
   cached_error=max(cached_error,float(np.max(np.abs(data.xpos[ids]-pack['cable_xpos'][j]))))
   for view,camera in views.items():
    renderer.update_scene(data,camera=camera,scene_option=option);frame=annotate(renderer.render(),model,data,camera,trace[j],meta,ids,lines)
    if j==0:frame.save(folder/(view+'_annotated_poster.png'))
    if j==min(250,len(states)-1) and view=='global':frame.save(folder/'review_frame.png')
    writers[view].stdin.write(np.asarray(frame).tobytes())
   after=np.empty_like(state);mujoco.mj_getState(model,data,after,spec);state_error=max(state_error,float(np.max(np.abs(after-before))));assert state_error==0.
   if j%50==0:save(folder/'render_progress.json',dict(stage='rendering',frames=j+1,planned=len(states),updated_at=time.time()))
 finally:
  for writer in writers.values():writer.stdin.close()
  for view,writer in writers.items():assert writer.wait(timeout=90)==0,(folder/(view+'_encoder.log')).read_text();logs[view].close()
  renderer.close()
 streams={}
 for view in views:
  path=folder/(view+'_annotated.mp4')
  stream=json.loads(subprocess.check_output([str(FFPROBE),'-v','error','-show_entries','stream=width,height,r_frame_rate,nb_frames,has_b_frames','-of','json',str(path)],creationflags=FLAGS))['streams'][0]
  assert (stream['width'],stream['height'],stream['r_frame_rate'],int(stream['nb_frames']),stream['has_b_frames'])==(1280,960,'50/1',len(states),0)
  frames=json.loads(subprocess.check_output([str(FFPROBE),'-v','error','-select_streams','v:0','-show_entries','frame=best_effort_timestamp_time,key_frame','-of','json',str(path)],creationflags=FLAGS))['frames'];pts=np.array([float(f['best_effort_timestamp_time']) for f in frames]);np.testing.assert_allclose(pts,times,rtol=0,atol=1e-6)
  keys=[float(f['best_effort_timestamp_time']) for f in frames if f['key_frame']];gap=max(np.diff(keys)) if len(keys)>1 else 0.;assert gap<=.240001
  streams[view]=dict(stream=stream,max_keyframe_gap_s=float(gap),frame_timestamps_verified=True,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
 values=[a['reward'] for a in trace if a['reward'] is not None];assert math.isclose(sum(values),meta['episode_return'],abs_tol=1e-7)
 verification=dict(streams=streams,cameras=meta['cameras'],workspace=meta['workspace'],saved_integration_state_exact=True,render_state_max_difference=state_error,per_frame_tcp_fk_max_error=fk_error,cached_xpos_vs_integrated_state_max_delta=cached_error,render_seconds=time.time()-started,renderer_runtime=dict(python=sys.version,mujoco=mujoco.__version__),render_only_no_physics_steps=True,nominal_control_fps=50,terminal_partial_interval_seconds=float(times[-1]-times[-2]),source_frame_times_matched=True)
 save(folder/'render_verification.json',verification);save(folder/'render_progress.json',dict(stage='complete',frames=len(states),updated_at=time.time()));return dict(scene=meta['scene'],seed=meta['seed'],goal=meta['goal_node'],frames=len(states))
def main():
 episodes=read(OUT/'episodes.json');assert len(episodes) in (2,70)
 pending=[]
 for episode in episodes:
  folder=OUT/episode['directory']
  if (folder/'render_verification.json').exists():
   v=read(folder/'render_verification.json')
   assert all(hashlib.sha256((folder/(view+'_annotated.mp4')).read_bytes()).hexdigest()==v['streams'][view]['sha256'] for view in ('global','wrist'))
  else:pending.append(episode)
 with concurrent.futures.ProcessPoolExecutor(max_workers=min(int(os.environ.get('VIDEO_RENDER_WORKERS','4')),len(pending) or 1),mp_context=multiprocessing.get_context('spawn')) as pool:
  for future in concurrent.futures.as_completed([pool.submit(render,e) for e in pending]):
   print('RENDERED',future.result(),flush=True)
 save(OUT/'render_status.json',dict(status='complete',completed=len(episodes),planned=len(episodes),updated_at=time.time()))
if __name__=='__main__':
 try:main()
 except BaseException:
  save(OUT/'render_status.json',dict(status='failed',error=traceback.format_exc(),updated_at=time.time()));raise
