"""Safe sinusoidal driver-arm controller for dual-NERO physical feasibility tests."""
from __future__ import annotations

import ctypes
import dataclasses
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from .ik import NeroKinematics
from .operations import read_initial
from .robot import MockNeroBackend, RealNeroBackend
from .safety import EstopLatch, SafetyError, SafetyGovernor
from .static_grasp import _stationary_pair

DEFAULT_DRIVER_OUT_ROOT = Path('C:/Users/27642/Desktop/mujoco/outputs/tmp/real_nero_stage4')


@dataclass(frozen=True)
class DriverWaveConfig:
    can_serial: str | None = None
    mode: str = 'j1'
    amp_deg: float = 15.0
    j4_amp_deg: float = 8.0
    push_deg: float | None = None
    freq_hz: float = 0.35
    duration_s: float = 20.0
    ramp_s: float = 1.2
    max_vel_rad_s: float = 1.5
    max_accel_rad_s2: float = 3.5
    speed_percent: int = 85
    tracking_tol_rad: float = 0.30
    min_z_m: float = 0.05
    close_gripper: bool = False
    release_on_exit: bool = False
    dt_s: float = 0.02

    def __post_init__(self):
        if self.can_serial is not None and (not isinstance(self.can_serial, str) or not self.can_serial.strip()):
            raise ValueError('can_serial must be a non-empty string or None')
        if self.mode not in ('j1', 'j1_j4', 'push_sweep', 'multi_freq'):
            raise ValueError(f'unsupported driver-wave mode: {self.mode!r}')
        if not math.isfinite(self.amp_deg) or not 1.0 <= self.amp_deg <= 40.0:
            raise ValueError('amp_deg must be within [1.0, 40.0]')
        if self.push_deg is not None:
            if not math.isfinite(self.push_deg) or not 0.0 <= self.push_deg <= 20.0:
                raise ValueError('push_deg must be within [0.0, 20.0]')
            object.__setattr__(self, 'j4_amp_deg', float(self.push_deg))
        if not math.isfinite(self.j4_amp_deg) or not 0.0 <= self.j4_amp_deg <= 20.0:
            raise ValueError('j4_amp_deg must be within [0.0, 20.0]')
        if not math.isfinite(self.freq_hz) or not 0.05 <= self.freq_hz <= 1.00:
            raise ValueError('freq_hz must be within [0.05, 1.00]')
        if not math.isfinite(self.duration_s) or not 1.0 <= self.duration_s <= 120.0:
            raise ValueError('duration_s must be within [1.0, 120.0]')
        if not math.isfinite(self.ramp_s) or not 0.0 < self.ramp_s <= 10.0:
            raise ValueError('ramp_s must be within (0.0, 10.0]')
        if not math.isfinite(self.max_vel_rad_s) or not 0.0 < self.max_vel_rad_s <= 2.0:
            raise ValueError('max_vel_rad_s must be within (0.0, 2.0]')
        if not math.isfinite(self.max_accel_rad_s2) or not 0.0 < self.max_accel_rad_s2 <= 4.5:
            raise ValueError('max_accel_rad_s2 must be within (0.0, 4.5]')
        if type(self.speed_percent) is not int or not 1 <= self.speed_percent <= 100:
            raise ValueError('speed_percent must be an integer in [1, 100]')
        if not math.isfinite(self.tracking_tol_rad) or not 0.0 < self.tracking_tol_rad <= 0.50:
            raise ValueError('tracking_tol_rad must be within (0.0, 0.50]')
        if not math.isfinite(self.min_z_m) or self.min_z_m < 0.03:
            raise ValueError('min_z_m must be >= 0.03')
        if type(self.close_gripper) is not bool or type(self.release_on_exit) is not bool:
            raise ValueError('close_gripper and release_on_exit must be booleans')
        if not math.isfinite(self.dt_s) or not 0.005 <= self.dt_s <= 0.1:
            raise ValueError('dt_s must be within [0.005, 0.1]')


class _DriverSafetyGovernor(SafetyGovernor):
    """Safety checks for the opposite-side driver arm (min-Z clearance without old-arm XY box)."""

    def __init__(self, cfg, latch, *, min_z_m: float):
        super().__init__(cfg, latch)
        self.min_z_m = float(min_z_m)

    def workspace(self, pose):
        if len(pose) != 6 or any(not math.isfinite(float(x)) for x in pose):
            raise SafetyError('invalid pose')
        if float(pose[2]) < self.min_z_m:
            raise SafetyError(f'driver TCP z={float(pose[2]):.4f} m below min_z_m={self.min_z_m:.4f} m')


def _cosine_envelope(t_s: float, duration_s: float, ramp_s: float) -> float:
    if t_s <= 0.0 or t_s >= duration_s:
        return 0.0
    eff_ramp = min(ramp_s, 0.5 * duration_s)
    if eff_ramp <= 0.0:
        return 1.0
    if t_s < eff_ramp:
        return 0.5 * (1.0 - math.cos(math.pi * t_s / eff_ramp))
    if t_s > duration_s - eff_ramp:
        return 0.5 * (1.0 - math.cos(math.pi * (duration_s - t_s) / eff_ramp))
    return 1.0


def plan_driver_wave(q0, wave_cfg: DriverWaveConfig):
    """Generate discrete 20 ms joint trajectory samples with smooth cosine fade-in/out."""
    base = np.asarray(q0, dtype=float)
    if base.shape != (7,) or not np.isfinite(base).all():
        raise SafetyError('invalid initial joint vector')
    dt = wave_cfg.dt_s
    steps = max(1, int(round(wave_cfg.duration_s / dt)))
    total_duration = steps * dt
    times = np.arange(steps + 1, dtype=float) * dt
    phases = 2.0 * math.pi * wave_cfg.freq_hz * times
    amp1 = math.radians(wave_cfg.amp_deg)
    amp4 = math.radians(wave_cfg.j4_amp_deg) if wave_cfg.mode in ('j1_j4', 'push_sweep', 'multi_freq') else 0.0

    samples = np.repeat(base[None, :], steps + 1, axis=0)
    for k, (t_s, phase) in enumerate(zip(times, phases)):
        env = _cosine_envelope(float(t_s), total_duration, wave_cfg.ramp_s)
        ph = float(phase)
        if wave_cfg.mode == 'j1':
            samples[k, 0] = base[0] + env * amp1 * math.sin(ph)
        elif wave_cfg.mode == 'j1_j4':
            samples[k, 0] = base[0] + env * amp1 * math.sin(ph)
            samples[k, 3] = base[3] + env * amp4 * math.sin(ph)
        elif wave_cfg.mode == 'push_sweep':
            samples[k, 0] = base[0] + env * amp1 * math.sin(ph)
            samples[k, 3] = base[3] + env * amp4 * math.sin(2.0 * ph)
        elif wave_cfg.mode == 'multi_freq':
            samples[k, 0] = base[0] + env * amp1 * (
                0.65 * math.sin(ph) + 0.35 * math.sin(1.618 * ph + 0.8)
            )
            samples[k, 3] = base[3] + env * amp4 * math.sin(1.31 * ph + 1.2)
    samples[0] = base
    samples[-1] = base
    return times, phases, samples


def precheck_driver_wave(samples: np.ndarray, wave_cfg: DriverWaveConfig, kinematics: NeroKinematics) -> dict:
    """Offline safety precheck on every discrete sample before any robot motion."""
    dt = wave_cfg.dt_s
    prev_vel = np.zeros(7, dtype=float)
    max_vel = 0.0
    max_accel = 0.0
    min_fk_z = float('inf')
    max_fk_z = float('-inf')

    for k, q in enumerate(samples):
        if q.shape != (7,) or not np.isfinite(q).all():
            raise SafetyError(f'nonfinite joint sample at step {k}')
        for j in range(7):
            if q[j] < kinematics.lower[j] or q[j] > kinematics.upper[j]:
                raise SafetyError(
                    f'driver trajectory joint {j + 1} out of safe limits at step {k}: '
                    f'{q[j]:.4f} not in [{kinematics.lower[j]:.4f}, {kinematics.upper[j]:.4f}]'
                )
        if k > 0:
            vel = (q - samples[k - 1]) / dt
            acc = (vel - prev_vel) / dt
            step_max_vel = float(np.max(np.abs(vel)))
            step_max_acc = float(np.max(np.abs(acc)))
            max_vel = max(max_vel, step_max_vel)
            max_accel = max(max_accel, step_max_acc)
            if step_max_vel > wave_cfg.max_vel_rad_s + 1e-9:
                raise SafetyError(
                    f'driver trajectory velocity {step_max_vel:.4f} rad/s exceeds limit '
                    f'{wave_cfg.max_vel_rad_s:.4f} rad/s at step {k}'
                )
            if step_max_acc > wave_cfg.max_accel_rad_s2 + 1e-9:
                raise SafetyError(
                    f'driver trajectory acceleration {step_max_acc:.4f} rad/s^2 exceeds limit '
                    f'{wave_cfg.max_accel_rad_s2:.4f} rad/s^2 at step {k}'
                )
            prev_vel = vel
        tcp_xyz, _ = kinematics.fk(q)
        z = float(tcp_xyz[2])
        if not math.isfinite(z):
            raise SafetyError(f'nonfinite FK z at step {k}')
        min_fk_z = min(min_fk_z, z)
        max_fk_z = max(max_fk_z, z)
        if z < wave_cfg.min_z_m:
            raise SafetyError(
                f'driver trajectory FK z={z:.4f} m below min_z_m={wave_cfg.min_z_m:.4f} m at step {k}'
            )

    return {
        'num_points': int(len(samples)),
        'dt_s': float(dt),
        'duration_s': float((len(samples) - 1) * dt),
        'max_vel_rad_s': max_vel,
        'max_accel_rad_s2': max_accel,
        'min_fk_z_m': min_fk_z,
        'max_fk_z_m': max_fk_z,
        'j1_min_rad': float(np.min(samples[:, 0])),
        'j1_max_rad': float(np.max(samples[:, 0])),
        'j4_min_rad': float(np.min(samples[:, 3])),
        'j4_max_rad': float(np.max(samples[:, 3])),
    }


def _plan_smooth_brake(q_curr: np.ndarray, v_curr: np.ndarray, wave_cfg: DriverWaveConfig, kinematics: NeroKinematics):
    """Plan a smooth cosine-velocity deceleration ramp from current state to zero velocity."""
    peak_v = float(np.max(np.abs(v_curr)))
    if peak_v < 1e-5:
        return np.empty((0, 7), dtype=float)
    dt = wave_cfg.dt_s
    decel_budget = max(0.2, 0.7 * wave_cfg.max_accel_rad_s2)
    steps = max(8, int(math.ceil(peak_v / decel_budget / dt)))
    q = np.asarray(q_curr, dtype=float).copy()
    brake_points = []
    for i in range(1, steps + 1):
        scale = 0.5 * (1.0 + math.cos(math.pi * i / steps))
        q_next = np.clip(q + v_curr * scale * dt, kinematics.lower, kinematics.upper)
        tcp_xyz, _ = kinematics.fk(q_next)
        if not math.isfinite(float(tcp_xyz[2])) or float(tcp_xyz[2]) < wave_cfg.min_z_m:
            break
        q = q_next
        brake_points.append(q.copy())
    return np.asarray(brake_points, dtype=float) if brake_points else np.empty((0, 7), dtype=float)


def _record_step(traj_file, step: int, t_s: float, phase_rad: float, cmd_q, state):
    row = {
        'step': int(step),
        't_s': float(t_s),
        'timestamp_ns': int(state.host_wall_ns),
        'phase_rad': float(phase_rad),
        'cmd_q_rad': [float(x) for x in cmd_q],
        'meas_q_rad': [float(x) for x in state.q_rad],
        'meas_tcp': [float(x) for x in state.tcp_pose_m_rad] if state.tcp_pose_m_rad is not None else None,
        'gripper_width_m': float(state.gripper_width_m),
    }
    traj_file.write(json.dumps(row, ensure_ascii=False) + '\n')


def run_driver_wave(
    cfg,
    out_dir=None,
    *,
    wave_cfg: DriverWaveConfig | None = None,
    mock: bool = False,
    claim_idle_ethernet: bool = True,
    confirm_fn=None,
    stop_event=None,
    release_event=None,
    backend_factory=None,
    kinematics_factory=None,
):
    """Run a prechecked sinusoidal wave on the second NERO driver arm."""
    from .cli import confirm_operator

    wave_cfg = wave_cfg or DriverWaveConfig()
    effective_serial = wave_cfg.can_serial if wave_cfg.can_serial is not None else getattr(cfg, 'driver_can_serial', None)
    cfg_driver = dataclasses.replace(cfg, can_serial=effective_serial, speed_percent=wave_cfg.speed_percent)
    kinematics = kinematics_factory(cfg_driver) if kinematics_factory is not None else NeroKinematics(cfg_driver)

    if out_dir is None:
        out_path = DEFAULT_DRIVER_OUT_ROOT / f"driver_{time.strftime('%Y%m%d_%H%M%S')}"
    else:
        out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    traj_path = out_path / 'trajectory.jsonl'
    result_path = out_path / 'result.json'

    latch = EstopLatch(cfg_driver.estop_file)
    if not mock and latch.latched:
        raise SafetyError('estop latched')

    # 1. Read initial stationary state (read-only on real hardware).
    if mock:
        backend = backend_factory(cfg_driver, read_only=False) if backend_factory is not None else MockNeroBackend()
        backend.connect()
        try:
            initial = backend.state()
        except BaseException:
            backend.close()
            raise
    else:
        make_backend = backend_factory if backend_factory is not None else RealNeroBackend
        preview = make_backend(cfg_driver, read_only=True)
        try:
            preview.connect()
            initial = _stationary_pair(lambda: read_initial(preview))
        finally:
            preview.close()

    try:
        # 2. Plan full trajectory and run exhaustive offline precheck BEFORE confirmation/motion.
        times, phases, samples = plan_driver_wave(initial.q_rad, wave_cfg)
        precheck = precheck_driver_wave(samples, wave_cfg, kinematics)

        summary = {
            'operation': 'driver-wave',
            'mock': bool(mock),
            'can_serial': effective_serial,
            'wave_cfg': dataclasses.asdict(wave_cfg),
            'initial_q_rad': [float(x) for x in initial.q_rad],
            'precheck': precheck,
        }
        summary_text = json.dumps(summary, ensure_ascii=False)
        print(summary_text, flush=True)

        if confirm_fn is not None:
            if confirm_fn(summary_text) is not True:
                raise RuntimeError('operator did not confirm')
        elif not mock:
            confirm_operator(summary_text)

        result = {
            'operation': 'driver-wave',
            'mock': bool(mock),
            'can_serial': effective_serial,
            'wave_cfg': dataclasses.asdict(wave_cfg),
            'precheck': precheck,
            'out_dir': str(out_path),
            'trajectory_file': str(traj_path),
            'steps_executed': 0,
            'stopped_early': False,
            'released_by_event': False,
            'brake_steps': 0,
            'max_tracking_error_rad': 0.0,
            'tx_frames': 0,
            'status': 'started',
        }

        if mock:
            try:
                if wave_cfg.close_gripper:
                    backend.set_gripper(0.0, 1.2)
                prev_q = samples[0].copy()
                prev_v = np.zeros(7, dtype=float)
                max_err = 0.0
                with traj_path.open('w', encoding='utf-8') as tf:
                    _record_step(tf, 0, float(times[0]), float(phases[0]), samples[0], backend.state())
                    for k in range(1, len(samples)):
                        should_release = release_event is not None and release_event.is_set()
                        should_stop = stop_event is not None and stop_event.is_set()
                        if should_stop or should_release:
                            result['stopped_early'] = True
                            result['released_by_event'] = bool(should_release)
                            brake = _plan_smooth_brake(prev_q, prev_v, wave_cfg, kinematics)
                            for b_idx, b_q in enumerate(brake, 1):
                                backend.send_move_js(b_q.tolist())
                                st = backend.state()
                                _record_step(tf, k + b_idx - 1, float(times[k - 1] + b_idx * wave_cfg.dt_s), float(phases[k - 1]), b_q, st)
                            result['brake_steps'] = int(len(brake))
                            break
                        target = samples[k]
                        backend.send_move_js(target.tolist())
                        st = backend.state()
                        err = max(abs(float(a) - float(b)) for a, b in zip(st.q_rad, target))
                        max_err = max(max_err, err)
                        prev_v = (target - prev_q) / wave_cfg.dt_s
                        prev_q = target.copy()
                        result['steps_executed'] = k
                        _record_step(tf, k, float(times[k]), float(phases[k]), target, st)
                if wave_cfg.release_on_exit or result['released_by_event']:
                    backend.set_gripper(cfg_driver.open_width_m, 1.0)
                result['max_tracking_error_rad'] = float(max_err)
                result['final_state'] = dataclasses.asdict(backend.state())
                result['status'] = 'stopped_early' if result['stopped_early'] else 'completed'
                result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
                return result
            finally:
                backend.close()
    except BaseException:
        if mock:
            backend.close()
        raise

    # 3. Real hardware execution path.
    cfg_exec = dataclasses.replace(cfg_driver, read_only=False)
    make_backend = backend_factory if backend_factory is not None else RealNeroBackend
    real_backend = make_backend(cfg_exec, read_only=False)
    gov = _DriverSafetyGovernor(cfg_exec, latch, min_z_m=wave_cfg.min_z_m)
    real_backend.set_governor(gov)

    try:
        if latch.latched:
            raise SafetyError('estop latched')
        real_backend.connect()
        read_initial(real_backend)

        def validate_before_seed():
            state = _stationary_pair(
                lambda: real_backend._checked_state(
                    allow_idle_ethernet=claim_idle_ethernet,
                    allow_sticky_motion_status=True,
                )
            )
            real_backend._governor.check(state, kind='trajectory', read_only=False)
            if max(abs(a - b) for a, b in zip(state.q_rad, initial.q_rad)) > 0.010:
                raise SafetyError('pose drift before seed')
            return state

        prepared = real_backend.prepare_streaming(
            initial.q_rad,
            claim_idle_ethernet=claim_idle_ethernet,
            allow_confirmation_drift=True,
            before_seed_motion=validate_before_seed,
            allow_sticky_motion_status=True,
        )
        times, phases, samples = plan_driver_wave(prepared.q_rad, wave_cfg)
        precheck = precheck_driver_wave(samples, wave_cfg, kinematics)
        result['precheck'] = precheck

        if wave_cfg.close_gripper:
            real_backend.set_gripper(0.0, 1.2)
            time.sleep(0.8)
            st = read_initial(real_backend)
            real_backend._previous = list(st.q_rad)
            real_backend._velocity = [0.0] * 7
            real_backend._last_send_ns = time.perf_counter_ns()

        winmm = ctypes.windll.winmm if os.name == 'nt' else None
        if winmm:
            winmm.timeBeginPeriod(1)
        try:
            begin = time.monotonic()
            prev_q = samples[0].copy()
            prev_v = np.zeros(7, dtype=float)
            max_err = 0.0
            with traj_path.open('w', encoding='utf-8') as tf:
                _record_step(tf, 0, float(times[0]), float(phases[0]), samples[0], prepared)
                interrupted = False
                last_k = 0
                for k in range(1, len(samples)):
                    last_k = k
                    should_release = release_event is not None and release_event.is_set()
                    should_stop = stop_event is not None and stop_event.is_set()
                    if should_stop or should_release:
                        interrupted = True
                        result['released_by_event'] = bool(should_release)
                        break
                    try:
                        deadline = begin + k * wave_cfg.dt_s
                        delay = deadline - time.monotonic()
                        if delay > 0.002:
                            time.sleep(delay - 0.001)
                        last_ns = getattr(real_backend, '_last_send_ns', 0)
                        while time.monotonic() < deadline or (last_ns and (time.perf_counter_ns() - last_ns) < 14_000_000):
                            time.sleep(0.0005)
                        if latch.latched:
                            raise SafetyError('estop latched')
                        target = samples[k]
                        st = real_backend.send_move_js_trajectory_point(
                            target.tolist(),
                            max_vel=wave_cfg.max_vel_rad_s,
                            max_accel=wave_cfg.max_accel_rad_s2,
                            tracking_tol=wave_cfg.tracking_tol_rad,
                        )
                    except KeyboardInterrupt:
                        interrupted = True
                        break
                    err = max(abs(float(a) - float(b)) for a, b in zip(st.q_rad, target))
                    max_err = max(max_err, err)
                    prev_v = (target - prev_q) / wave_cfg.dt_s
                    prev_q = target.copy()
                    result['steps_executed'] = k
                    _record_step(tf, k, float(times[k]), float(phases[k]), target, st)

                if interrupted:
                    result['stopped_early'] = True
                    brake = _plan_smooth_brake(prev_q, prev_v, wave_cfg, kinematics)
                    for b_idx, b_q in enumerate(brake, 1):
                        if latch.latched:
                            raise SafetyError('estop latched')
                        time.sleep(wave_cfg.dt_s)
                        st = real_backend.send_move_js_trajectory_point(
                            b_q.tolist(),
                            max_vel=wave_cfg.max_vel_rad_s,
                            max_accel=wave_cfg.max_accel_rad_s2,
                            tracking_tol=wave_cfg.tracking_tol_rad,
                        )
                        _record_step(
                            tf,
                            last_k + b_idx - 1,
                            float(times[max(0, last_k - 1)] + b_idx * wave_cfg.dt_s),
                            float(phases[max(0, last_k - 1)]),
                            b_q,
                            st,
                        )
                    result['brake_steps'] = int(len(brake))
        finally:
            if winmm:
                winmm.timeEndPeriod(1)

        if (wave_cfg.release_on_exit or result['released_by_event']) and not latch.latched:
            real_backend.set_gripper(cfg_exec.open_width_m, 1.0)
            time.sleep(0.6)

        result['max_tracking_error_rad'] = float(max_err)
        result['tx_frames'] = int(real_backend.tx_frames)
        result['final_state'] = dataclasses.asdict(read_initial(real_backend))
        result['status'] = 'stopped_early' if result['stopped_early'] else 'completed'
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        return result
    except BaseException as exc:
        result['status'] = 'error'
        result['exception'] = f'{type(exc).__name__}: {exc}'
        try:
            if getattr(real_backend, '_prepared', False):
                real_backend.try_measured_hold()
        except Exception as hold_err:
            exc.add_note(f'measured hold attempt failed: {hold_err}')
        finally:
            latch.trigger()
        raise
    finally:
        result['tx_frames'] = int(getattr(real_backend, 'tx_frames', 0))
        result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        real_backend.close()


def set_driver_gripper(
    cfg,
    action: str,
    *,
    can_serial: str | None = None,
    force_n: float = 1.2,
    claim_idle_ethernet: bool = True,
    mock: bool = False,
    backend_factory=None,
):
    """Open or lightly close the second NERO driver arm's gripper and disconnect."""
    if action not in ('open', 'close'):
        raise ValueError(f'unsupported gripper action: {action!r}')
    if not math.isfinite(force_n) or not 0.5 <= force_n <= 1.5:
        raise ValueError('force_n must be within [0.5, 1.5]')

    effective_serial = can_serial if can_serial is not None else getattr(cfg, 'driver_can_serial', None)
    cfg_driver = dataclasses.replace(cfg, can_serial=effective_serial)
    target_width = float(cfg_driver.open_width_m) if action == 'open' else 0.0
    latch = EstopLatch(cfg_driver.estop_file)

    if not mock and latch.latched:
        raise SafetyError('estop latched')

    if mock:
        backend = backend_factory(cfg_driver, read_only=False) if backend_factory is not None else MockNeroBackend()
        backend.connect()
        try:
            backend.set_gripper(target_width, float(force_n))
            state = backend.state()
            return {
                'action': action,
                'mock': True,
                'can_serial': effective_serial,
                'target_width_m': target_width,
                'gripper_width_m': float(state.gripper_width_m),
                'force_n': float(force_n),
                'tx_frames': 0,
                'status': 'completed',
            }
        finally:
            backend.close()

    cfg_exec = dataclasses.replace(cfg_driver, read_only=False)
    make_backend = backend_factory if backend_factory is not None else RealNeroBackend
    backend = make_backend(cfg_exec, read_only=False)
    backend.set_governor(_DriverSafetyGovernor(cfg_exec, latch, min_z_m=0.03))
    backend.connect()
    try:
        initial = read_initial(backend)
        if claim_idle_ethernet and initial.ctrl_mode.split('(')[0] == 'ETHERNET_CONTROL_MODE':
            backend.prepare_streaming(initial.q_rad, claim_idle_ethernet=True)
        backend.set_gripper(target_width, float(force_n))
        time.sleep(0.8)
        final = read_initial(backend)
        return {
            'action': action,
            'mock': False,
            'can_serial': effective_serial,
            'target_width_m': target_width,
            'gripper_width_m': float(final.gripper_width_m),
            'force_n': float(force_n),
            'tx_frames': int(getattr(backend, 'tx_frames', 0)),
            'status': 'completed',
        }
    finally:
        backend.close()
