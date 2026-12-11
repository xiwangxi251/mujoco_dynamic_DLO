"""Offline, causal conversion of real NERO recordings to visual-policy episodes."""
import json
import math
from pathlib import Path

import cv2
import numpy as np

from ..dynamicvla.finetune.convert_dataset import JointTargetForwardKinematics


def _resample_video(source, destination, expected, indices, size, fps):
    """Decode sequentially and duplicate only the selected causal frames."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f'cannot open video: {source}')
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
    if not writer.isOpened():
        capture.release()
        raise ValueError(f'cannot create video: {destination}')
    count = emitted = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if emitted < len(indices) and indices[emitted] == count:
                resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                while emitted < len(indices) and indices[emitted] == count:
                    writer.write(resized)
                    emitted += 1
            count += 1
    finally:
        capture.release()
        writer.release()
    if count != expected or emitted != len(indices):
        raise ValueError(f'{source.name}: {count} video frames, {expected} timestamps, {emitted} samples written')


def export_real_demos_to_dp(run_dirs, out_dir, *, target_hz=25.0, image_size=(160, 120), scenario_name='real_nero_dynamic'):
    if isinstance(target_hz, bool) or not math.isfinite(target_hz) or target_hz <= 0:
        raise ValueError('target_hz must be positive and finite')
    if len(image_size) != 2 or any(type(x) is not int or x <= 0 or x % 2 for x in image_size):
        raise ValueError('image_size must contain positive even integers')
    import mujoco
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob('episode_*.npz')):
        raise ValueError('output directory already contains episodes')
    xml = Path(__file__).resolve().parents[3] / 'assets' / 'mujoco' / 'nero' / 'nero.xml'
    model_path = out / 'nero.mjb'
    model = mujoco.MjModel.from_xml_path(str(xml))
    mujoco.mj_saveModel(model, str(model_path), None)
    fk = JointTargetForwardKinematics(model_path)
    if fk.robot != 'nero' or fk.gripper_actuator_id != 7:
        raise ValueError('unexpected NERO actuator layout')
    low, high = fk.gripper_ctrl_range
    if not low < high:
        raise ValueError('invalid gripper control range')
    manifest = {'target_hz': target_hz, 'image_size': list(image_size), 'model_file': model_path.name, 'episodes': [], 'skipped': []}
    required = ('result.json', 'raw_top_rgb.mp4', 'raw_wrist_rgb.mp4', 'raw_top_frame_mono_ns.json', 'raw_wrist_frame_mono_ns.json', 'trajectory.jsonl')
    for run in map(Path, run_dirs):
        created = []
        try:
            missing = [name for name in required if not (run / name).is_file()]
            if missing:
                raise ValueError('missing: ' + ', '.join(missing))
            if json.loads((run/'result.json').read_text(encoding='utf-8')).get('status') != 'completed':
                raise ValueError('status is not completed')
            rows = [json.loads(line) for line in (run/'trajectory.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
            if not rows:
                raise ValueError('empty trajectory')
            times = np.array([int(row['t_mono_ns']) for row in rows], dtype=np.int64)
            if np.any(np.diff(times) < 0):
                raise ValueError('control timestamps are not monotonic')
            stamps = []
            for camera in ('top', 'wrist'):
                values = json.loads((run/f'raw_{camera}_frame_mono_ns.json').read_text(encoding='utf-8'))
                if not values or any(type(v) is not int for v in values):
                    raise ValueError(f'invalid {camera} timestamps')
                arr = np.array(values, dtype=np.int64)
                if np.any(np.diff(arr) < 0):
                    raise ValueError(f'nonmonotonic {camera} timestamps')
                stamps.append(arr)
            start = max(times[0], stamps[0][0], stamps[1][0])
            end = times[-1]
            count = max(0, int(math.floor((int(end)-int(start))*target_hz/1e9 + 1e-9))+1)
            if count == 0:
                raise ValueError('no overlapping causal samples')
            sample_times = np.array([int(start)+int(round(i*1e9/target_hz)) for i in range(count)], dtype=np.int64)
            sample_times = sample_times[sample_times <= end]
            control_idx = np.searchsorted(times, sample_times, side='right')-1
            indices = [np.searchsorted(x, sample_times, side='right')-1 for x in stamps]
            selected = [rows[int(i)] for i in control_idx]
            measured = np.asarray([r['meas_q_rad'] for r in selected], dtype=float)
            commanded = np.asarray([r['cmd_q_rad'] for r in selected], dtype=float)
            if measured.shape != (len(selected),7) or commanded.shape != measured.shape or not np.isfinite(measured).all() or not np.isfinite(commanded).all():
                raise ValueError('invalid measured or commanded joint values')
            position, quaternion = fk.poses(measured)
            closed = [bool(r.get('pre_close')) or str(r.get('phase','')).upper() in ('CLOSE','LIFT','DONE') or r.get('gripper_command') == 'close' for r in selected]
            actions = np.column_stack((commanded, np.where(closed, low, high))).astype(np.float32)
            prefix = f'episode_{len(manifest["episodes"]):04d}'
            video_names = [f'{prefix}_opst.mp4', f'{prefix}_wrist.mp4']
            for camera, ts, idx, name in zip(('top','wrist'), stamps, indices, video_names):
                created.append(out/name)
                _resample_video(run/f'raw_{camera}_rgb.mp4', out/name, len(ts), idx, image_size, float(target_hz))
            episode_path = out/f'{prefix}.npz'
            created.append(episode_path)
            np.savez_compressed(episode_path, hand_position=position, hand_quaternion=quaternion,
                applied_actions=actions, scenario_name=scenario_name, seed=len(manifest['episodes']),
                model_file=model_path.name, opst_video_file=video_names[0], wrist_video_file=video_names[1],
                sample_mono_ns=sample_times, control_mono_ns=times[control_idx],
                raw_top_frame_idx=indices[0], raw_wrist_frame_idx=indices[1],
                raw_top_frame_mono_ns=stamps[0][indices[0]], raw_wrist_frame_mono_ns=stamps[1][indices[1]])
            manifest['episodes'].append({'run_dir':str(run), 'file':episode_path.name, 'steps':len(selected)})
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
            for path in created:
                path.unlink(missing_ok=True)
            manifest['skipped'].append({'run_dir':str(run), 'reason':str(exc)})
    (out/'export_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    return manifest
