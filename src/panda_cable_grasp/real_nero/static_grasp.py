"""Static rule-based cable grasp preview and supervised execution."""
import ctypes
import dataclasses
import json
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .cameras import TopD436Camera
from .ik import KinematicsError, NeroKinematics, plan_joint_trajectory
from .operations import read_initial
from .perception_static import detect_cable
from .robot import RealNeroBackend
from .safety import EstopLatch, SafetyError, SafetyGovernor


def _project_base_point(pt_base, T_base_cam, intr):
    T_cam_base = np.linalg.inv(np.asarray(T_base_cam, dtype=float))
    pc = T_cam_base[:3, :3] @ np.asarray(pt_base, dtype=float) + T_cam_base[:3, 3]
    if pc[2] <= 1e-4:
        return None
    u = int(round(intr['fx'] * pc[0] / pc[2] + intr['cx']))
    v = int(round(intr['fy'] * pc[1] / pc[2] + intr['cy']))
    return (u, v)


def preview_grasp(cfg, out):
    out = Path(out).resolve()
    allowed = Path('C:/Users/27642/Desktop/mujoco/outputs/tmp/real_nero_stage4').resolve()
    if out != allowed and allowed not in out.parents:
        raise ValueError('preview output must be within outputs/tmp/real_nero_stage4')
    out.mkdir(parents=True, exist_ok=True)
    camera = TopD436Camera(cfg); robot = RealNeroBackend(cfg, read_only=True)
    try:
        robot.connect(); state = read_initial(robot)
        camera.start()
        frame = None
        deadline = time.monotonic() + 5.0
        while frame is None and time.monotonic() < deadline:
            frame = camera.read()
            if frame is None:
                time.sleep(0.02)
        if frame is None:
            raise RuntimeError('no aligned camera frame')
        if robot.tx_frames != 0:
            raise RuntimeError('read-only CAN transmission violation')
        np.savez_compressed(out/'frame.npz', bgr=frame.bgr, depth_mm=frame.depth_mm,
                            intrinsics=json.dumps(frame.intrinsics), state=json.dumps(dataclasses.asdict(state)))
    finally:
        camera.close(); robot.close()

    result = detect_cable(frame.bgr, frame.depth_mm, frame.intrinsics, cfg.T_base_cam,
                          cfg.workspace_min_m, cfg.workspace_max_m, cfg.table_z_m)
    raw_target = np.asarray(result['point_xyz_m'], dtype=float)
    clamped_target = raw_target.copy()
    clamped_target[2] = max(float(raw_target[2]) - 0.010, float(cfg.table_min_z_m) + 0.003)
    result['raw_point_xyz_m'] = raw_target.tolist()
    result['clamped_grasp_xyz_m'] = clamped_target.tolist()

    # Draw workspace box, cable contour, blue tangent line, green jaw-opening line
    image = frame.bgr.copy()
    ws_corners = [
        [cfg.workspace_min_m[0], cfg.workspace_min_m[1], cfg.table_z_m],
        [cfg.workspace_max_m[0], cfg.workspace_min_m[1], cfg.table_z_m],
        [cfg.workspace_max_m[0], cfg.workspace_max_m[1], cfg.table_z_m],
        [cfg.workspace_min_m[0], cfg.workspace_max_m[1], cfg.table_z_m],
    ]
    pts2d = [_project_base_point(c, cfg.T_base_cam, frame.intrinsics) for c in ws_corners]
    if all(p is not None for p in pts2d):
        cv2.polylines(image, [np.array(pts2d, dtype=np.int32)], True, (180, 180, 180), 1)

    contours, _ = cv2.findContours(result['mask'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (0, 220, 255), 2)
    px = tuple(result['pixel_xy'])
    # Blue tangent line (cable direction) & green jaw opening line (perpendicular)
    t_yaw = float(result['tangent_yaw'])
    g_yaw = float(result['grasp_yaw'])
    p_t1 = _project_base_point(clamped_target + 0.04 * np.array([np.cos(t_yaw), np.sin(t_yaw), 0.]), cfg.T_base_cam, frame.intrinsics)
    p_t2 = _project_base_point(clamped_target - 0.04 * np.array([np.cos(t_yaw), np.sin(t_yaw), 0.]), cfg.T_base_cam, frame.intrinsics)
    p_g1 = _project_base_point(clamped_target + 0.035 * np.array([np.cos(g_yaw), np.sin(g_yaw), 0.]), cfg.T_base_cam, frame.intrinsics)
    p_g2 = _project_base_point(clamped_target - 0.035 * np.array([np.cos(g_yaw), np.sin(g_yaw), 0.]), cfg.T_base_cam, frame.intrinsics)
    if p_t1 and p_t2:
        cv2.line(image, p_t1, p_t2, (255, 120, 0), 2)
    if p_g1 and p_g2:
        cv2.line(image, p_g1, p_g2, (0, 255, 0), 2)
    cv2.drawMarker(image, px, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(image, 'grasp xyz: ' + ', '.join(f'{x:.3f}' for x in clamped_target), (8, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 255), 2)
    cv2.putText(image, 'BLUE=cable tangent | GREEN=jaw opening', (8, 48),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 255, 0), 1)
    if not cv2.imwrite(str(out/'target_preview.jpg'), image):
        raise RuntimeError('could not write target preview')
    result.pop('mask')

    report = {'target': result, 'state': dataclasses.asdict(state), 'tx_frames': robot.tx_frames,
              'blocked_tx_attempts': robot.blocked_tx_attempts, 'waypoints': {}, 'executable': False}
    k = NeroKinematics(cfg)
    errors = []
    for yaw in (result['grasp_yaw'], result['grasp_yaw'] - np.pi):
        try:
            current = list(state.q_rad)
            waypoints = {}
            for name, offset in (('pre_grasp', .10), ('grasp', 0.), ('lift', .15)):
                solution = k.solve(current, clamped_target + np.array([0., 0., offset]), yaw)
                for q in plan_joint_trajectory(current, solution['q_rad'], max_vel=0.10, max_accel=0.15):
                    xyz, _ = k.fk(q)
                    if np.any(xyz < cfg.workspace_min_m) or np.any(xyz > cfg.workspace_max_m) or xyz[2] < cfg.table_min_z_m:
                        raise KinematicsError(f'interpolated {name} trajectory leaves workspace: z={xyz[2]:.4f}')
                waypoints[name] = solution
                current = solution['q_rad']
            report['waypoints'] = waypoints
            report['chosen_yaw_rad'] = float(yaw)
            report['executable'] = True
            break
        except KinematicsError as exc:
            errors.append(str(exc))
    if not report['waypoints']:
        report['planning_error'] = errors
    (out/'plan.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))
    if not report['waypoints']:
        raise KinematicsError('no feasible read-only preview plan')
    return report


class _TopVideoRecorder:
    def __init__(self, cfg, out_mp4):
        self.cfg = cfg
        self.out_mp4 = Path(out_mp4)
        self.stop_event = threading.Event()
        self.thread = None
        self.frames = 0
        self.error = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        cam = TopD436Camera(self.cfg)
        writer = None
        try:
            cam.start()
            while not self.stop_event.is_set():
                f = cam.read()
                if f is None:
                    time.sleep(0.01)
                    continue
                if writer is None:
                    h, w = f.bgr.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(str(self.out_mp4), fourcc, 30.0, (w, h))
                writer.write(f.bgr)
                self.frames += 1
                time.sleep(0.030)
        except Exception as exc:
            self.error = str(exc)
        finally:
            if writer is not None:
                writer.release()
            cam.close()

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=3.0)


def _stream_segment(backend, latch, q_start, q_goal, *, phase, target_xyz, max_vel, max_accel, traj_file):
    samples = plan_joint_trajectory(q_start, q_goal, dt=0.02, max_vel=max_vel, max_accel=max_accel)
    winmm = ctypes.windll.winmm if os.name == 'nt' else None
    if winmm:
        winmm.timeBeginPeriod(1)
    max_err = 0.0
    try:
        begin = time.monotonic()
        for i, target in enumerate(samples[1:], 1):
            deadline = begin + i * 0.02
            delay = deadline - time.monotonic()
            if delay > 0.002:
                time.sleep(delay - 0.001)
            last_ns = getattr(backend, '_last_send_ns', 0)
            while time.monotonic() < deadline or (last_ns and (time.perf_counter_ns() - last_ns) < 16_000_000):
                time.sleep(0.0005)
            if time.monotonic() - deadline > 0.08:
                raise SafetyError(f'{phase}: streaming deadline missed')
            if latch.latched:
                raise SafetyError('estop latched')
            state = backend.send_move_js_trajectory_point(
                target.tolist(), max_vel=max(max_vel * 1.4, 0.15), max_accel=max(max_accel * 1.5, 0.25)
            )
            err = max(abs(a - b) for a, b in zip(state.q_rad, target))
            max_err = max(max_err, err)
            traj_file.write(json.dumps({
                't_wall_ns': time.time_ns(), 'phase': phase, 'target_xyz': list(target_xyz),
                'cmd_q_rad': [float(x) for x in target], 'meas_q_rad': list(state.q_rad),
                'meas_tcp': list(state.tcp_pose_m_rad), 'gripper_width_m': state.gripper_width_m,
            }) + '\n')
        # Settle briefly at goal while holding target
        settle_end = time.monotonic() + 1.0
        while time.monotonic() < settle_end:
            if latch.latched:
                raise SafetyError('estop latched')
            last_ns = getattr(backend, '_last_send_ns', 0)
            while last_ns and (time.perf_counter_ns() - last_ns) < 19_000_000:
                time.sleep(0.0005)
            state = backend.send_move_js_trajectory_point(
                list(q_goal), max_vel=0.15, max_accel=0.25
            )
            if max(abs(a - b) for a, b in zip(state.q_rad, q_goal)) < 0.015 and state.motion_status == 0:
                break
        return max_err
    finally:
        if winmm:
            winmm.timeEndPeriod(1)


def run_static_grasp(cfg, plan_path, *, hover_only=False, claim_idle_ethernet=False):
    if not sys.stdin.isatty():
        raise RuntimeError('interactive TTY confirmation required')
    plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
    if not plan.get('executable') or not plan.get('waypoints'):
        raise RuntimeError('plan is not executable')

    run_dir = Path('C:/Users/27642/Desktop/mujoco/outputs/tmp/real_nero_stage4') / (
        ('hover_' if hover_only else 'grasp_') + time.strftime('%Y%m%d_%H%M%S')
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    target_xyz = plan['target']['clamped_grasp_xyz_m']
    wp = plan['waypoints']

    preview_backend = RealNeroBackend(cfg, read_only=True)
    try:
        preview_backend.connect()
        initial = read_initial(preview_backend)
    finally:
        preview_backend.close()

    summary = {
        'mode': 'HOVER-ONLY (10cm above cable)' if hover_only else 'FULL STATIC GRASP',
        'target_grasp_xyz_m': target_xyz,
        'initial_q_rad': initial.q_rad,
        'ctrl_mode': initial.ctrl_mode,
        'arm_status': initial.arm_status,
        'pre_grasp_xyz': wp['pre_grasp']['tcp_xyz_m'],
        'grasp_xyz': wp['grasp']['tcp_xyz_m'],
        'lift_xyz': wp['lift']['tcp_xyz_m'],
        'run_dir': str(run_dir),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    if input('Type YES to execute real robot motion: ') != 'YES':
        raise RuntimeError('operator did not confirm')

    cfg_exec = dataclasses.replace(cfg, read_only=False)
    latch = EstopLatch(cfg.estop_file)
    gov = SafetyGovernor(cfg_exec, latch)
    backend = RealNeroBackend(cfg_exec, read_only=False)
    backend.set_governor(gov)
    recorder = _TopVideoRecorder(cfg, run_dir / 'top_rgb.mp4')
    recorder.start()
    result = {'mode': 'hover_only' if hover_only else 'full_grasp', 'run_dir': str(run_dir), 'status': 'started'}
    try:
        backend.connect()
        read_initial(backend)
        prepared = backend.prepare_streaming(initial.q_rad, allow_singularity_joint_jog=False,
                                             claim_idle_ethernet=claim_idle_ethernet)
        with (run_dir / 'trajectory.jsonl').open('w', encoding='utf-8') as traj_file:
            # 1. Open gripper
            backend.set_gripper(0.07, 1.0)
            time.sleep(0.8)
            # Refresh seed timer after gripper pause
            st = read_initial(backend)
            backend._previous = list(st.q_rad); backend._velocity = [0.] * 7; backend._last_send_ns = time.perf_counter_ns()

            # 2. Move to pre_grasp (10 cm above cable)
            print('Phase 1/4: moving to pre_grasp (10 cm above cable)...', flush=True)
            err_pre = _stream_segment(backend, latch, st.q_rad, wp['pre_grasp']['q_rad'],
                                      phase='pre_grasp', target_xyz=wp['pre_grasp']['tcp_xyz_m'],
                                      max_vel=0.10, max_accel=0.15, traj_file=traj_file)
            result['pre_grasp_max_err_rad'] = err_pre

            if hover_only:
                print('Hovering 2s at pre_grasp for visual check...', flush=True)
                time.sleep(2.0)
            else:
                # 3. Descend slowly to grasp
                print('Phase 2/4: descending slowly to grasp...', flush=True)
                st = read_initial(backend)
                backend._previous = list(st.q_rad); backend._velocity = [0.] * 7; backend._last_send_ns = time.perf_counter_ns()
                err_grp = _stream_segment(backend, latch, st.q_rad, wp['grasp']['q_rad'],
                                          phase='grasp', target_xyz=wp['grasp']['tcp_xyz_m'],
                                          max_vel=0.06, max_accel=0.12, traj_file=traj_file)
                result['grasp_max_err_rad'] = err_grp

                # 4. Close gripper
                print('Phase 3/4: closing gripper (force=1.5N)...', flush=True)
                backend.set_gripper(0.0, 1.5)
                time.sleep(1.2)
                st_closed = read_initial(backend)
                result['closed_gripper_width_m'] = st_closed.gripper_width_m
                print(f'Gripper closed width: {st_closed.gripper_width_m*1000:.2f} mm', flush=True)

                # 5. Lift vertically 15 cm
                print('Phase 4/4: lifting 15 cm...', flush=True)
                backend._previous = list(st_closed.q_rad); backend._velocity = [0.] * 7; backend._last_send_ns = time.perf_counter_ns()
                err_lft = _stream_segment(backend, latch, st_closed.q_rad, wp['lift']['q_rad'],
                                          phase='lift', target_xyz=wp['lift']['tcp_xyz_m'],
                                          max_vel=0.08, max_accel=0.15, traj_file=traj_file)
                result['lift_max_err_rad'] = err_lft

        final_st = read_initial(backend)
        result.update(status='completed', final_gripper_width_m=final_st.gripper_width_m,
                      final_tcp_xyz_m=final_st.tcp_pose_m_rad[:3], tx_frames=backend.tx_frames)
        return result
    except BaseException as exc:
        try:
            if backend._prepared:
                backend.try_measured_hold()
        finally:
            latch.trigger()
        result.update(status='error', exception=f'{type(exc).__name__}: {exc}', tx_frames=backend.tx_frames)
        raise
    finally:
        backend.close()
        recorder.stop()
        result['video_frames'] = recorder.frames
        result['video_error'] = recorder.error
        (run_dir / 'result.json').write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
        print(json.dumps(result, ensure_ascii=False), flush=True)
