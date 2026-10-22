"""Bounded, native HD/50 Hz Panda/NERO controller comparison, without a policy."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

CASES = ('position_loop', 'yaw_sweep', 'sector_reach')
NO_WINDOW = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
FPS, WIDTH, HEIGHT = 50, 1280, 960


def atomic(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def process_birth():
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.GetProcessTimes.argtypes = [wintypes.HANDLE]+[ctypes.POINTER(wintypes.FILETIME)]*4
    times = [wintypes.FILETIME() for _ in range(4)]
    if not kernel.GetProcessTimes(kernel.GetCurrentProcess(),*[ctypes.byref(t) for t in times]):
        raise ctypes.WinError(ctypes.get_last_error())
    return ((times[0].dwHighDateTime << 32)+times[0].dwLowDateTime)/1e7-11644473600


def target(case, t):
    import numpy as np
    u = max(0., t-3.)
    phase = 2*math.pi*u/6.
    if case == 'position_loop':
        return np.array([.70+.04*math.cos(phase), .10+.04*math.sin(phase),
                         .14+.03*math.sin(2*phase)]), 0.
    if case == 'yaw_sweep':
        return np.array([.74, .10, .12]), math.radians(45)*math.sin(phase)
    def polar(r, a, z):
        return [.35+r*math.cos(math.radians(a)), r*math.sin(math.radians(a)), z]
    points = np.array([polar(.32,-20,.15), polar(.52,-20,.10),
                       polar(.52,60,.10), polar(.32,60,.08), polar(.40,20,.025)])
    segment = min(3, int(u/1.5))
    s = min(1., (u-1.5*segment)/1.5)
    # Smooth waypoint transitions with identical timing for both robots.
    s = s*s*(3-2*s)
    return points[segment]*(1-s)+points[segment+1]*s, 0.


def verify_video(path, count):
    probe = shutil.which('ffprobe')
    raw = subprocess.check_output([probe, '-v', 'error', '-select_streams', 'v:0',
        '-show_streams', '-show_frames', '-show_entries',
        'stream=width,height,r_frame_rate,nb_frames,codec_name:frame=key_frame,best_effort_timestamp_time',
        '-of', 'json', str(path)], creationflags=NO_WINDOW)
    info = json.loads(raw)
    stream = info['streams'][0]
    frames = info['frames']
    assert (stream['width'], stream['height'], stream['r_frame_rate'], stream['codec_name']) == (
        WIDTH, HEIGHT, '50/1', 'h264')
    assert len(frames) == count and int(stream['nb_frames']) == count
    times = [float(f['best_effort_timestamp_time']) for f in frames]
    assert all(abs(b-a-.02) < 1e-6 for a,b in zip(times,times[1:]))
    keys = [i for i,f in enumerate(frames) if f['key_frame']]
    assert max((b-a for a,b in zip(keys,keys[1:])), default=0) <= 12
    return dict(**stream, frames_verified=True, timestamps_verified=True, max_gop=12,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def capture(args):
    import numpy as np
    import mujoco
    from PIL import Image, ImageDraw, ImageFont
    from panda_cable_grasp.rl.train import parse_args, rl_config_from_args
    from panda_cable_grasp.rl.environment import VerticalDownRLCableGraspEnv
    from panda_cable_grasp.rl.workspace import WORKSPACE_SCENE_FAMILIES
    directory = args.output/f'{args.robot}_{args.case}'
    directory.mkdir(parents=True, exist_ok=True)
    status = dict(state='starting', updated_at=now(), frames=0, planned_frames=args.frames,
                  robot=args.robot, case=args.case, pid=os.getpid())
    atomic(directory/'status.json', status)
    if args.fail:
        raise RuntimeError('Intentional bounded recorder failure-path check')
    sys.argv = ['train', '--robot', args.robot]
    config = parse_args()
    scenario = WORKSPACE_SCENE_FAMILIES['cable_x075_v1'][0]
    env = VerticalDownRLCableGraspEnv(robot=args.robot, seed=20260804,
        episode_seconds=10., scenario_names=(scenario,), dynamicvla_cameras_enabled=True,
        rl_config=rl_config_from_args(config), controller_profile=config.controller_profile,
        table_execution_guard_enabled=True, table_finger_collision_filter_enabled=False)
    env.reset(seed=20260804)
    base = env.base_env
    model, data = env.model, env.data
    model.vis.global_.offwidth = max(WIDTH, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(HEIGHT, model.vis.global_.offheight)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH, max_geom=6000)
    option = mujoco.MjvOption()
    option.geomgroup[3] = 0
    fonts = [ImageFont.truetype('C:/Windows/Fonts/arial.ttf', size) for size in (27,22)]
    writers = {}
    for view in ('global', 'wrist'):
        command = [shutil.which('ffmpeg'), '-hide_banner', '-loglevel', 'error', '-y',
            '-f', 'rawvideo', '-pixel_format', 'rgb24', '-video_size', f'{WIDTH}x{HEIGHT}',
            '-framerate', str(FPS), '-i', '-', '-an', '-c:v', 'libx264', '-preset', 'veryfast',
            '-crf', '16', '-threads', '2', '-g', '12', '-keyint_min', '12',
            '-sc_threshold', '0', '-bf', '0', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
            str(directory/f'{view}.mp4')]
        writers[view] = subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=NO_WINDOW)
    workspace = env._action_workspace
    center, cells = workspace.center, workspace.cells
    radii = [float(cells[:,0].min()), float(cells[:,1].max())]
    angles = [float(cells[:,2].min()), float(cells[:,3].max())]
    heights = [float(cells[:,4].min()), float(cells[:,5].max())]
    def point(r, a, z):
        return np.r_[center+r*np.array([math.cos(a),math.sin(a)]), z]
    boundaries = []
    for z in heights:
        aa = np.linspace(*np.radians(angles), 41)
        for r in radii:
            pp = [point(r,a,z) for a in aa]
            boundaries.extend(zip(pp, pp[1:]))
        for a in np.radians(angles):
            boundaries.append((point(radii[0],a,z), point(radii[1],a,z)))
    for r in radii:
        for a in np.radians(angles):
            boundaries.append((point(r,a,heights[0]), point(r,a,heights[1])))
    def line(a, b, color, width=2.):
        scene = renderer.scene
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, mujoco.mjtGeom.mjGEOM_LINE, np.zeros(3), np.zeros(3),
                           np.eye(3).ravel(), np.array(color,dtype=float))
        mujoco.mjv_connector(geom, mujoco.mjtGeom.mjGEOM_LINE, width, a, b)
        scene.ngeom += 1
    def sphere(p,color):
        scene = renderer.scene
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE,
                           np.array([.005,0,0]), p, np.eye(3).ravel(), np.array(color))
        scene.ngeom += 1
    rows, states, controls = [], [], []
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    actual_history, target_history = [], []
    cameras = {view: ('dynamicvla_opst_camera' if view=='global' else 'dynamicvla_wrist_camera')
               for view in writers}
    camera_metadata = {}
    for view, name in cameras.items():
        c = model.camera(name).id
        camera_metadata[view] = dict(name=name, pos=model.cam_pos[c].tolist(),
            quat=model.cam_quat[c].tolist(), fovy=float(model.cam_fovy[c]), body_id=int(model.cam_bodyid[c]))
    info = {}
    try:
        for frame in range(args.frames):
            t = float(data.time)
            desired, yaw = target(args.case,t)
            actual = base.hand_position.copy()
            closing = data.xmat[base.hand_id].reshape(3,3) @ base.gripper_closing_axis_local
            actual_yaw = math.atan2(-closing[0],closing[1])
            yaw_error = math.atan2(math.sin(yaw-actual_yaw),math.cos(yaw-actual_yaw))
            approach = data.xmat[base.hand_id].reshape(3,3) @ base.gripper_approach_axis_local
            tilt = math.acos(float(np.clip(-approach[2],-1,1)))
            xyz_error = float(np.linalg.norm(actual-desired))
            desired_closing = np.array([-math.sin(yaw),math.cos(yaw),0.])
            actual_history.append(actual)
            target_history.append(desired)
            row = dict(frame=frame,time=frame/FPS,simulation_time=t,target=desired.tolist(),
                actual=actual.tolist(),target_yaw_deg=math.degrees(yaw),
                actual_yaw_deg=math.degrees(actual_yaw),position_error_mm=1000*xyz_error,
                yaw_error_deg=math.degrees(abs(yaw_error)),tilt_error_deg=math.degrees(tilt),
                guard_intervention_ratio=info.get('table_execution_guard',{}).get('intervention_ratio',0.))
            rows.append(row)
            state = np.empty(mujoco.mj_stateSize(model,state_spec))
            mujoco.mj_getState(model,data,state,state_spec)
            states.append(state)
            for view, writer in writers.items():
                renderer.update_scene(data,camera=cameras[view],scene_option=option)
                if view == 'global':
                    for a,b in boundaries:
                        line(a,b,[.65,.7,.8,.4],1.)
                    for history,color in ((target_history,[1.,.55,.08,.9]),(actual_history,[.0,.85,1.,.9])):
                        sampled = history[-150:][::3]
                        for a,b in zip(sampled,sampled[1:]):
                            line(a,b,color,2.)
                sphere(desired,[1.,.55,.08,1.]); sphere(actual,[.0,.85,1.,1.])
                line(desired-.025*desired_closing,desired+.025*desired_closing,[1.,.55,.08,1.],4.)
                line(actual-.025*closing,actual+.025*closing,[.0,.85,1.,1.],4.)
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                draw.rectangle((12,12,1268,142),fill='#0d1c2e')
                draw.text((28,19),f'{args.robot.upper()} | {args.case} | {view.upper()} | t={t:.2f}s',font=fonts[0],fill='white')
                draw.text((28,55),f'Position error {1000*xyz_error:.1f} mm | yaw {math.degrees(abs(yaw_error)):.1f} deg | tilt {math.degrees(tilt):.1f} deg',font=fonts[1],fill='#d5e7f4')
                draw.text((28,86),'Orange: target / Cyan: actual TCP | Enhanced6 + acceleration + table guard',font=fonts[1],fill='#d5e7f4')
                draw.text((28,114),'Controller test / no trained PPO policy | native 1280 x 960 / 50 fps',font=fonts[1],fill='#d5e7f4')
                writer.stdin.write(np.asarray(image).tobytes())
                if frame in (0,250): image.save(directory/f'{view}_{frame:04d}.png')
            # An external reference tracker drives the SAME 5D PPO action path.
            # No direct joint/pose state edits or alternate IK solve are used.
            command_yaw = math.atan2(-(env._desired_hand_rotation@base.gripper_closing_axis_local)[0],
                                      (env._desired_hand_rotation@base.gripper_closing_axis_local)[1])
            dyaw = math.atan2(math.sin(yaw-command_yaw),math.cos(yaw-command_yaw))
            action = np.r_[6.*(desired-actual)*.02/env.rl_config.translation_delta_scale,
                            dyaw/env.rl_config.yaw_delta_scale,1.]
            action = np.clip(action,-1.,1.)
            controls.append(action)
            if frame+1 < args.frames:
                observation, reward, terminated, truncated, info = env.step(action)
                if not np.isfinite(observation).all() or not np.isfinite(reward):
                    raise RuntimeError('Non-finite physical controller result')
                if terminated or truncated: raise RuntimeError('Unexpected early termination')
            if frame%25 == 0:
                atomic(directory/'status.json',dict(status,state='running',frames=frame+1,updated_at=now()))
        for writer in writers.values():
            writer.stdin.close()
            if writer.wait(timeout=45): raise RuntimeError('Video encoder failed')
        videos = {view:verify_video(directory/f'{view}.mp4',args.frames) for view in writers}
        active = [r for r in rows if r['time']>=3.]
        if not active: active=rows
        summary = {key:dict(mean=float(np.mean([r[key] for r in active])),
                           p95=float(np.percentile([r[key] for r in active],95)),
                           max=float(max(r[key] for r in active)))
                   for key in ('position_error_mm','yaw_error_deg','tilt_error_deg')}
        summary['tracking_pass'] = bool(summary['position_error_mm']['mean']<=10.
                                         and summary['yaw_error_deg']['mean']<=5.
                                         and summary['tilt_error_deg']['mean']<=5.)
        mujoco.mj_saveModel(model,str(directory/'model.mjb'),None)
        np.savez_compressed(directory/'states.npz',states=np.array(states),state_spec=int(state_spec),
                            fps=FPS,actions=np.array(controls))
        atomic(directory/'trace.json',rows)
        result = dict(robot=args.robot,case=args.case,scenario=scenario,seed=20260804,frames=args.frames,
            duration_s=args.frames/FPS,summary=summary,videos=videos,cameras=camera_metadata,
            execution=env.execution_configuration(),workspace=workspace.metadata,
            state_model_sha256=hashlib.sha256((directory/'model.mjb').read_bytes()).hexdigest(),
            policy='external reference tracker through 5D PPO actions; no learned weights',
            metrics_start_s=3.,trajectory='target() in retained recording source',
            guard=base._table_execution_guard.summary())
        atomic(directory/'result.json',result)
        atomic(directory/'status.json',dict(status,state='complete',frames=args.frames,updated_at=now()))
    finally:
        for writer in writers.values():
            if writer.poll() is None:
                writer.kill(); writer.wait(timeout=10)
        renderer.close();env.close()


def supervise(args):
    output=args.output
    output.mkdir(parents=True,exist_ok=True)
    source = Path(__file__).resolve()
    git = subprocess.check_output(['git','rev-parse','HEAD'],cwd=source.parents[2],
                                  creationflags=NO_WINDOW,text=True).strip()
    status=dict(state='starting',updated_at=now(),pid=os.getpid(),birth=process_birth(),
        source_commit=git,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        completed_jobs=0,planned_jobs=(1 if args.fail else 6),heartbeat_timeout_seconds=120,recovery_attempts=0,
        recovery_limit=0,progress_timeout_seconds=300,failures=[])
    atomic(output/'status.json',status)
    pending=[(r,c) for c in CASES for r in ('panda','nero')]
    if args.fail: pending=pending[:1]
    running={}
    try:
        previous_frames = -1
        while pending or running:
            while pending and len(running)<2:
                robot,case=pending.pop(0)
                key=f'{robot}_{case}'
                log=(output/f'{key}.log').open('wb')
                child=subprocess.Popen([sys.executable,str(source),'--output',str(output),
                    '--robot',robot,'--case',case,'--frames',str(args.frames),
                    *(['--fail'] if args.fail else [])],
                    stdout=log,stderr=subprocess.STDOUT,creationflags=NO_WINDOW)
                running[key]=(child,log,time.monotonic())
            for key,(child,log,started) in list(running.items()):
                if child.poll() is not None:
                    log.close()
                    if child.returncode: raise RuntimeError(f'{key} exited {child.returncode}; see its log')
                    status['completed_jobs']+=1
                    del running[key]
                elif time.monotonic()-started>600:
                    raise RuntimeError(f'{key} exceeded 10-minute capture deadline')
            progress = 0
            for path in output.glob('*/status.json'):
                progress += json.loads(path.read_text(encoding='utf-8')).get('frames',0)
            if progress != previous_frames:
                from datetime import datetime, timezone, timedelta
                status.update(last_progress_at=now(),completed_frames=progress,
                    progress_deadline_at=(datetime.now(timezone.utc)+timedelta(seconds=300)).isoformat())
                previous_frames=progress
            status.update(state='running',updated_at=now(),workers={k:v[0].pid for k,v in running.items()})
            atomic(output/'status.json',status)
            time.sleep(.5)
        results=[json.loads((output/f'{r}_{c}'/'result.json').read_text(encoding='utf-8'))
                 for c in CASES for r in ('panda','nero')]
        atomic(output/'manifest.json',dict(source_commit=git,source_sha256=status['source_sha256'],
            created_at=now(),cases=CASES,results=results,formal_training=False))
        atomic(output/'status.json',dict(status,state='complete',updated_at=now()))
    except BaseException as error:
        atomic(output/'status.json',dict(status,state='failed',updated_at=now(),error=str(error),
                                        traceback=traceback.format_exc()))
        for child,log,_ in running.values():
            if child.poll() is None: child.kill();child.wait(timeout=10)
            log.close()
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--robot',choices=('panda','nero'))
    parser.add_argument('--case',choices=CASES)
    parser.add_argument('--frames',type=int,default=500)
    parser.add_argument('--supervise',action='store_true')
    parser.add_argument('--fail',action='store_true')
    args=parser.parse_args()
    try:
        supervise(args) if args.supervise else capture(args)
    except BaseException:
        traceback.print_exc()
        sys.exit(7)
