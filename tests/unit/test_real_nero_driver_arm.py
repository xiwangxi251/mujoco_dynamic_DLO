import dataclasses
import json
import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.driver_arm import (
    DriverWaveConfig,
    plan_driver_wave,
    precheck_driver_wave,
    run_driver_wave,
)
from panda_cable_grasp.real_nero.ik import NeroKinematics
from panda_cable_grasp.real_nero.robot import MockNeroBackend, RealNeroBackend, RobotState
from panda_cable_grasp.real_nero.safety import EstopLatch, SafetyError, SafetyGovernor
from panda_cable_grasp.real_nero.usb_can import resolve_gs_usb_channel


def _make_cfg(tmp_path, **overrides):
    cfg = load_config()
    base = dict(
        estop_file=str(tmp_path / 'estop.lock'),
        can_serial=None,
        driver_can_serial=None,
    )
    base.update(overrides)
    return dataclasses.replace(cfg, **base)


def test_site_config_serials_and_backward_compat(tmp_path):
    cfg = load_config()
    assert cfg.can_serial == '002100415547570420303135'
    assert cfg.driver_can_serial == '003500174648570A20303731'
    assert cfg.top_calibration_date == '2026-12-14'

    # Old YAML without can_serial / driver_can_serial still loads cleanly.
    import yaml
    yaml_path = Path(__file__).resolve().parents[2] / 'configs' / 'real_nero_site_local.yaml'
    raw = yaml.safe_load(yaml_path.read_text(encoding='utf-8-sig'))
    raw.pop('can_serial', None)
    raw.pop('driver_can_serial', None)
    old_yaml = tmp_path / 'old_site.yaml'
    old_yaml.write_text(yaml.safe_dump(raw), encoding='utf-8')
    old_cfg = load_config(old_yaml)
    assert old_cfg.can_serial is None
    assert old_cfg.driver_can_serial is None


def test_resolve_gs_usb_channel_and_dispose(monkeypatch):
    import gs_usb.gs_usb as gs_mod
    import panda_cable_grasp.real_nero.usb_can as usb_can_mod
    import usb.util

    monkeypatch.setattr(usb_can_mod, 'bootstrap_libusb', lambda: 'fake-backend')
    disposed = []
    monkeypatch.setattr(usb.util, 'dispose_resources', lambda dev: disposed.append(dev.serial_number))

    dev0 = SimpleNamespace(gs_usb=SimpleNamespace(serial_number='AAA'))
    dev1 = SimpleNamespace(gs_usb=SimpleNamespace(serial_number='BBB'))
    monkeypatch.setattr(gs_mod.GsUsb, 'scan', classmethod(lambda cls: [dev0, dev1]))

    assert resolve_gs_usb_channel('BBB') == 1
    assert disposed == ['AAA', 'BBB']

    disposed.clear()
    with pytest.raises(RuntimeError, match='not found'):
        resolve_gs_usb_channel('MISSING')
    assert disposed == ['AAA', 'BBB']

    disposed.clear()
    dup0 = SimpleNamespace(gs_usb=SimpleNamespace(serial_number='DUP'))
    dup1 = SimpleNamespace(gs_usb=SimpleNamespace(serial_number='DUP'))
    monkeypatch.setattr(gs_mod.GsUsb, 'scan', classmethod(lambda cls: [dup0, dup1]))
    with pytest.raises(RuntimeError, match='multiple'):
        resolve_gs_usb_channel('DUP')
    assert disposed == ['DUP', 'DUP']


def test_dual_real_nero_backend_concurrent_isolation(tmp_path, monkeypatch):
    from can.interfaces.gs_usb import GsUsbBus
    from pyAgxArm import AgxArmFactory
    from pyAgxArm.protocols.can_protocol.comms.can_comm import CanCommImpl
    import panda_cable_grasp.real_nero.usb_can as usb_can_mod

    orig_comm_send = CanCommImpl.send
    orig_bus_send = GsUsbBus.send

    monkeypatch.setattr(usb_can_mod, 'bootstrap_libusb', lambda: 'fake-backend')
    monkeypatch.setattr(usb_can_mod, 'patch_gs_usb_shutdown', lambda: None)
    monkeypatch.setattr(
        usb_can_mod,
        'resolve_gs_usb_channel',
        lambda serial: {'SER_RO': 0, 'SER_RW': 1}[serial],
    )

    class FakeComm:
        def __init__(self, channel):
            self._interface = 'gs_usb'
            self._channel = channel

    class FakeBus:
        def __init__(self, channel):
            self._index = channel

    class FakeRobot:
        class OPTIONS:
            class EFFECTOR:
                AGX_GRIPPER = 'gripper'

        def __init__(self, channel):
            self._comm = FakeComm(channel)
            self._bus = FakeBus(channel)

        def init_effector(self, *a):
            return None

        def connect(self):
            pass

        def disconnect(self):
            pass

        def set_auto_set_motion_mode_enabled(self, enabled):
            pass

    monkeypatch.setattr(
        'pyAgxArm.create_agx_arm_config',
        lambda **kw: dict(kw),
    )
    monkeypatch.setattr(
        AgxArmFactory,
        'create_arm',
        lambda cfg_dict: FakeRobot(cfg_dict['channel']),
    )

    # Make base send methods succeed cleanly without touching real USB.
    sent_calls = []
    monkeypatch.setattr(CanCommImpl, 'send', lambda self, msg: sent_calls.append(('comm', self._channel)))
    monkeypatch.setattr(GsUsbBus, 'send', lambda self, msg: sent_calls.append(('bus', self._index)))

    cfg_ro = _make_cfg(tmp_path, read_only=True, can_serial='SER_RO', estop_file=str(tmp_path / 'e_ro'))
    cfg_rw = _make_cfg(tmp_path, read_only=False, can_serial='SER_RW', estop_file=str(tmp_path / 'e_rw'))

    b_ro = RealNeroBackend(cfg_ro, read_only=True)
    b_rw = RealNeroBackend(cfg_rw, read_only=False)
    latch_rw = EstopLatch(cfg_rw.estop_file)
    b_rw.set_governor(SafetyGovernor(cfg_rw, latch_rw))

    b_ro.connect()
    b_rw.connect()
    try:
        # Same channel reconnect must still be rejected.
        b_dup = RealNeroBackend(_make_cfg(tmp_path, read_only=True, can_serial='SER_RO'))
        with pytest.raises(RuntimeError, match='another CAN guard is active'):
            b_dup.connect()

        # read_only instance always blocks and increments only its own counter.
        with pytest.raises(PermissionError):
            CanCommImpl.send(b_ro.robot._comm, 'msg')
        with pytest.raises(PermissionError):
            GsUsbBus.send(b_ro.robot._bus, 'msg')
        assert b_ro.blocked_tx_attempts == 2
        assert b_rw.blocked_tx_attempts == 0

        # Writable instance on channel 1 succeeds inside _allow_output() and counts only its own tx_frames.
        with b_rw._allow_output():
            CanCommImpl.send(b_rw.robot._comm, 'msg')
            GsUsbBus.send(b_rw.robot._bus, 'msg')
        assert b_rw.tx_frames == 1
        assert b_ro.tx_frames == 0
        assert sent_calls == [('comm', 1), ('bus', 1)]

        # Estop latch blocks writable instance too.
        latch_rw.trigger()
        with b_rw._allow_output():
            with pytest.raises(PermissionError):
                GsUsbBus.send(b_rw.robot._bus, 'msg')
        assert b_rw.blocked_tx_attempts == 1
    finally:
        b_rw.close()
        b_ro.close()
        # Restore original methods patched by monkeypatch for clean teardown.
        CanCommImpl.send = orig_comm_send
        GsUsbBus.send = orig_bus_send


def test_driver_wave_mock_j1_and_j1_j4_and_release(tmp_path):
    cfg = _make_cfg(tmp_path, driver_can_serial='003500174648570A20303731')
    out_j1 = tmp_path / 'wave_j1'
    res = run_driver_wave(
        cfg,
        out_j1,
        wave_cfg=DriverWaveConfig(
            mode='j1',
            amp_deg=10.0,
            freq_hz=0.35,
            duration_s=1.6,
            ramp_s=0.8,
            close_gripper=True,
            release_on_exit=True,
        ),
        mock=True,
    )
    assert res['status'] == 'completed'
    assert res['can_serial'] == '003500174648570A20303731'
    assert res['final_state']['gripper_width_m'] == pytest.approx(cfg.open_width_m)
    assert (out_j1 / 'result.json').is_file()
    traj_lines = (out_j1 / 'trajectory.jsonl').read_text(encoding='utf-8').splitlines()
    assert len(traj_lines) == res['precheck']['num_points']
    first = json.loads(traj_lines[0])
    for key in ('t_s', 'timestamp_ns', 'phase_rad', 'cmd_q_rad', 'meas_q_rad', 'meas_tcp', 'gripper_width_m'):
        assert key in first

    out_j1_j4 = tmp_path / 'wave_j1_j4'
    res2 = run_driver_wave(
        cfg,
        out_j1_j4,
        wave_cfg=DriverWaveConfig(mode='j1_j4', amp_deg=10.0, j4_amp_deg=6.0, freq_hz=0.35, duration_s=1.6, ramp_s=0.8),
        mock=True,
    )
    assert res2['status'] == 'completed'
    assert res2['precheck']['j4_max_rad'] > res2['precheck']['j4_min_rad']


def test_driver_wave_precheck_rejects_with_zero_tx(tmp_path):
    cfg = _make_cfg(tmp_path)
    tx_calls = []

    class FakePreviewBackend:
        def __init__(self, c, read_only=True):
            self.cfg = c
            self.read_only = read_only
            self.q = [0.0] * 7
            self._t = 0

        def connect(self):
            pass

        def close(self):
            pass

        def state(self):
            self._t += 1
            return RobotState(
                list(self.q),
                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0],
                0.07,
                'NORMAL',
                'CAN_CTRL',
                [False] * 7,
                [False] * 7,
                time.perf_counter_ns(),
                time.time_ns(),
                100.0,
                joint_mono_ns=time.perf_counter_ns() + self._t * 1000,
            )

        def send_move_js_trajectory_point(self, *a, **kw):
            tx_calls.append(a)

    # 1. Joint limit violation: start J1 near upper limit and wave +20 deg.
    kin = NeroKinematics(cfg)
    near_upper = [float(kin.upper[0] - 0.02), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    class NearLimitBackend(FakePreviewBackend):
        def __init__(self, c, read_only=True):
            super().__init__(c, read_only=read_only)
            self.q = list(near_upper)

    with pytest.raises(SafetyError, match='out of safe limits'):
        run_driver_wave(
            cfg,
            tmp_path / 'bad_limit',
            wave_cfg=DriverWaveConfig(amp_deg=20.0, freq_hz=0.20, duration_s=2.0, ramp_s=0.8),
            mock=False,
            confirm_fn=lambda _: True,
            backend_factory=NearLimitBackend,
        )
    assert tx_calls == []

    # 2. min_z_m violation via custom kinematics_factory.
    class LowZKinematics(NeroKinematics):
        def fk(self, q):
            p, r = super().fk(q)
            p[2] = 0.01
            return p, r

    with pytest.raises(SafetyError, match='below min_z_m'):
        run_driver_wave(
            cfg,
            tmp_path / 'bad_z',
            wave_cfg=DriverWaveConfig(amp_deg=10.0, duration_s=1.2, ramp_s=0.4, min_z_m=0.05),
            mock=False,
            confirm_fn=lambda _: True,
            backend_factory=FakePreviewBackend,
            kinematics_factory=LowZKinematics,
        )
    assert tx_calls == []

    # 3. Overspeed violation: peak velocity exceeds tight max_vel_rad_s while within accel limit.
    with pytest.raises(SafetyError, match='velocity'):
        run_driver_wave(
            cfg,
            tmp_path / 'bad_vel',
            wave_cfg=DriverWaveConfig(amp_deg=20.0, freq_hz=0.35, duration_s=3.0, ramp_s=1.2, max_vel_rad_s=0.15, max_accel_rad_s2=3.0),
            mock=False,
            confirm_fn=lambda _: True,
            backend_factory=FakePreviewBackend,
        )
    assert tx_calls == []

    # 4. Non-YES confirmation rejected before any write backend is created.
    with pytest.raises(RuntimeError, match='did not confirm'):
        run_driver_wave(
            cfg,
            tmp_path / 'bad_confirm',
            wave_cfg=DriverWaveConfig(amp_deg=10.0, duration_s=2.0, ramp_s=1.2),
            mock=False,
            confirm_fn=lambda _: False,
            backend_factory=FakePreviewBackend,
        )
    assert tx_calls == []


def test_driver_wave_stop_event_smooth_brake(tmp_path):
    cfg = _make_cfg(tmp_path)
    stop_event = threading.Event()
    sent_q = []

    class StopMidwayBackend(MockNeroBackend):
        def send_move_js(self, q_rad):
            super().send_move_js(q_rad)
            sent_q.append(list(q_rad))
            if len(sent_q) == 25:
                stop_event.set()

    out_dir = tmp_path / 'stop_brake'
    res = run_driver_wave(
        cfg,
        out_dir,
        wave_cfg=DriverWaveConfig(amp_deg=15.0, freq_hz=0.35, duration_s=3.0, ramp_s=1.2),
        mock=True,
        stop_event=stop_event,
        backend_factory=lambda c, read_only=True: StopMidwayBackend(),
    )
    assert res['stopped_early'] is True
    assert res['status'] == 'stopped_early'
    assert res['brake_steps'] >= 1
    assert len(sent_q) == res['steps_executed'] + res['brake_steps']
    # Verify brake steps decelerate smoothly to zero step delta.
    deltas = [abs(sent_q[i][0] - sent_q[i - 1][0]) for i in range(-res['brake_steps'], 0)]
    assert deltas[-1] <= deltas[0] + 1e-9
    assert (out_dir / 'result.json').is_file()


def test_driver_wave_push_sweep_multi_freq_and_release_event(tmp_path):
    from panda_cable_grasp.real_nero.driver_arm import set_driver_gripper

    cfg = _make_cfg(tmp_path, driver_can_serial='003500174648570A20303731')
    kin = NeroKinematics(cfg)

    for mode in ('push_sweep', 'multi_freq'):
        wcfg = DriverWaveConfig(
            mode=mode,
            amp_deg=20.0,
            push_deg=8.0,
            freq_hz=0.35,
            duration_s=2.4,
            ramp_s=1.2,
            max_vel_rad_s=2.0,
            max_accel_rad_s2=4.5,
        )
        assert wcfg.j4_amp_deg == 8.0
        _, _, samples = plan_driver_wave([0.0] * 7, wcfg)
        summary = precheck_driver_wave(samples, wcfg, kin)
        assert summary['j1_max_rad'] > 0.0
        assert summary['j4_max_rad'] > summary['j4_min_rad']

    # release_event triggers smooth brake + automatic gripper open.
    release_event = threading.Event()
    sent_q = []

    class ReleaseMidwayBackend(MockNeroBackend):
        def __init__(self):
            super().__init__()
            self.width = 0.0

        def send_move_js(self, q_rad):
            super().send_move_js(q_rad)
            sent_q.append(list(q_rad))
            if len(sent_q) == 25:
                release_event.set()

    out_rel = tmp_path / 'release_ev'
    res = run_driver_wave(
        cfg,
        out_rel,
        wave_cfg=DriverWaveConfig(
            mode='push_sweep',
            amp_deg=20.0,
            j4_amp_deg=8.0,
            freq_hz=0.35,
            duration_s=3.0,
            ramp_s=1.2,
            close_gripper=True,
            release_on_exit=False,
        ),
        mock=True,
        release_event=release_event,
        backend_factory=lambda c, read_only=True: ReleaseMidwayBackend(),
    )
    assert res['stopped_early'] is True
    assert res['released_by_event'] is True
    assert res['brake_steps'] >= 1
    assert res['final_state']['gripper_width_m'] == pytest.approx(cfg.open_width_m)

    # set_driver_gripper mock + validation + estop check.
    res_close = set_driver_gripper(cfg, 'close', mock=True)
    assert res_close['status'] == 'completed' and res_close['gripper_width_m'] == pytest.approx(0.0)
    res_open = set_driver_gripper(cfg, 'open', mock=True)
    assert res_open['status'] == 'completed' and res_open['gripper_width_m'] == pytest.approx(cfg.open_width_m)
    with pytest.raises(ValueError):
        set_driver_gripper(cfg, 'invalid', mock=True)
    EstopLatch(cfg.estop_file).trigger()
    with pytest.raises(SafetyError, match='estop latched'):
        set_driver_gripper(cfg, 'open', mock=False)
