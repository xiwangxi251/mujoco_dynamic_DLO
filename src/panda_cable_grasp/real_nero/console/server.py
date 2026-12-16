"""Local operator console. Mock mode never constructs camera or robot backends."""
import argparse
import dataclasses
import hmac
import json
import math
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, unquote, parse_qs

from ..config import load_config
from ..safety import EstopLatch

OUTPUT_ROOT = Path('C:/Users/27642/Desktop/mujoco/outputs/tmp/real_nero_stage4')
MOTION = {'hover', 'grasp', 'go-ready', 'track-only', 'dynamic-grasp'}
DYNAMIC = {'track-preview', 'track-only', 'dynamic-grasp'}
DUAL_PREVIEW = 'dual-camera-preview'
_RUN_NAME = re.compile(r'^[A-Za-z0-9][A-Za-z0-9._-]*$')
_EXPORT_NAME = re.compile(r'^curated_\d{8}_\d{6}_[0-9a-f]{8}\.zip$')
_DEFAULT_META = {'category':'未分类','tags':[],'starred':False,'note':''}
_CATEGORIES = ['未分类','精选/论文','成功抓取','失败分析','调试废片']


def _reveal_path(path, *, select_file=False):
    target = os.path.normpath(str(path))
    if os.name == 'nt':
        cmd = ['explorer.exe', f'/select,{target}'] if select_file else ['explorer.exe', target]
    elif sys.platform == 'darwin':
        cmd = ['open', '-R', target] if select_file else ['open', target]
    else:
        cmd = ['xdg-open', os.path.dirname(target) if select_file else target]
    subprocess.Popen(cmd)


def _reject_link(path):
    if path.is_symlink() or (path.exists() and getattr(path.lstat(),'st_file_attributes',0) & 0x400):
        raise ValueError('symbolic links or junctions are not allowed')


def _system_dir(root, name, *, create=False):
    root=Path(root).resolve()
    path=root/name
    _reject_link(path)
    if path.resolve().parent!=root: raise ValueError('invalid system directory')
    if create: path.mkdir(parents=True,exist_ok=True)
    return path


def _run_dir(root, run_id):
    if not isinstance(run_id,str) or not _RUN_NAME.fullmatch(run_id) or '..' in run_id or run_id.endswith('.'):
        raise ValueError('invalid run id')
    root=Path(root).resolve(); path=root/run_id
    _reject_link(path)
    folder=path.resolve()
    if folder.parent != root: raise ValueError('invalid run directory')
    if path.exists() and folder.name != run_id: raise ValueError('run id must match directory name')
    return folder


def _run_video(folder, name):
    path=folder/name
    _reject_link(path)
    if path.resolve().parent != folder: raise ValueError('invalid video path')
    return path


def _ffmpeg_path():
    executable=shutil.which('ffmpeg')
    if executable: return executable
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, OSError, RuntimeError):
        return None


def _is_h264(video):
    # OpenCV reports the stream's container fourcc without decoding or changing it.
    import cv2
    capture=cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened(): return False
        fourcc=int(capture.get(cv2.CAP_PROP_FOURCC))
        return ''.join(chr((fourcc >> (8*i)) & 255) for i in range(4)).lower() in ('avc1','h264')
    finally:
        capture.release()


def _browser_video(folder,view='top'):
    if view not in ('top','wrist'): raise ValueError('invalid video view')
    source=_run_video(folder,view+'_rgb.mp4'); web=_run_video(folder,view+'_rgb_web.mp4')
    if not source.is_file(): raise FileNotFoundError('video not found')
    if web.is_file(): return web
    try:
        data=json.loads(_run_video(folder,'result.json').read_text(encoding='utf-8'))
        actual=float(data.get(view+'_video_actual_fps') or 0.)
    except (OSError,ValueError,TypeError,AttributeError): actual=0.
    if not math.isfinite(actual) or not .1<=actual<=240.: actual=0.
    import cv2
    capture=cv2.VideoCapture(str(source))
    try: nominal=float(capture.get(cv2.CAP_PROP_FPS))
    finally: capture.release()
    correct=actual>0 and math.isfinite(nominal) and nominal>0 and abs(nominal-actual)>2.
    if _is_h264(source) and not correct: return source
    ffmpeg=_ffmpeg_path()
    if not ffmpeg: raise RuntimeError('未找到 ffmpeg，无法转换录像；请安装 ffmpeg 或 imageio-ffmpeg。')
    temp=folder/(view+'_rgb_web.'+uuid.uuid4().hex+'.tmp.mp4')
    try:
        filters=['-vf',f'setpts={nominal/actual:.12g}*PTS'] if correct else []
        result=subprocess.run([ffmpeg,'-nostdin','-y','-i',str(source),'-an',*filters,'-c:v','libx264',
            '-pix_fmt','yuv420p','-bf','0','-g','30','-fps_mode','passthrough','-movflags','+faststart',str(temp)],
            capture_output=True,timeout=600,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode or not temp.is_file() or not temp.stat().st_size:
            raise RuntimeError('录像转码失败：请检查 ffmpeg 是否支持 libx264 及原始录像是否完整。')
        os.replace(temp,web)
        return web
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f'录像转码失败：{exc}') from exc
    finally:
        temp.unlink(missing_ok=True)


def _list_runs(root, *, include_missing=False):
    root=Path(root).resolve()
    if not root.is_dir(): return []
    entries=[]
    for item in root.iterdir():
        try:
            folder=_run_dir(root,item.name)
            video=_run_video(folder,'top_rgb.mp4')
            if not folder.is_dir(): continue
            has_video=video.is_file()
            if not has_video and not include_missing: continue
            stamp=video.stat().st_mtime if has_video else folder.stat().st_mtime
            result_path=_run_video(folder,'result.json')
            try:
                data=json.loads(result_path.read_text(encoding='utf-8'))
                if not isinstance(data,dict): data={}
            except (OSError,ValueError): data={}
            action=data.get('action') or ('track-only' if data.get('track_only') is True else
                'dynamic-grasp' if data.get('track_only') is False else 'track-preview' if 'frames' in data else '未知')
            size=sum(p.stat().st_size for p in folder.iterdir() if p.is_file() and not p.is_symlink())
            entries.append((stamp,folder.name,{'run_id':folder.name,'action':action,'status':data.get('status','未知'),
                'time':time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(stamp)),
                'max_tracking_error_rad':data.get('max_tracking_error_rad'),
                'closed_gripper_width_m':data.get('closed_gripper_width_m'),
                'final_gripper_width_m':data.get('final_gripper_width_m'),
                'has_video':has_video,'has_wrist_video':_run_video(folder,'wrist_rgb.mp4').is_file(),
                'top_video_first_mono_s':data.get('top_video_first_mono_s'),
                'wrist_video_first_mono_s':data.get('wrist_video_first_mono_s'),
                'artifact_dir':str(folder),'size_mb':round(size/(1024*1024),3)}))
        except (OSError,ValueError): continue
    entries.sort(key=lambda e:(e[0],e[1]),reverse=True)
    return [entry[2] for entry in entries]


def _catalog_path(root):
    path=Path(root).resolve()/'_catalog.json'
    _reject_link(path)
    return path


def _load_catalog(root):
    path=_catalog_path(root)
    if not path.exists(): return {}
    try:
        data=json.loads(path.read_text(encoding='utf-8'))
        if not isinstance(data,dict): raise ValueError('not an object')
        return data
    except (OSError,ValueError) as exc:
        raise RuntimeError(f'录像目录元数据无法读取，未进行覆盖：{exc}') from exc


def _write_catalog(root, catalog):
    root=Path(root).resolve(); root.mkdir(parents=True,exist_ok=True)
    path=_catalog_path(root); temp=root/('_catalog.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('x',encoding='utf-8') as f:
            json.dump(catalog,f,ensure_ascii=False,indent=2,allow_nan=False)
            f.flush(); os.fsync(f.fileno())
        os.replace(temp,path)
    finally: temp.unlink(missing_ok=True)


def _metadata(value, current=None, *, add_tags=False):
    if not isinstance(value,dict) or set(value)-{'category','tags','starred','note'}:
        raise ValueError('invalid metadata')
    result={**_DEFAULT_META,**(current or {})}
    if 'category' in value:
        category=value['category']
        if not isinstance(category,str) or not category.strip() or len(category)>80: raise ValueError('invalid category')
        result['category']=category.strip()
    if 'note' in value:
        note=value['note']
        if not isinstance(note,str) or len(note)>2000: raise ValueError('invalid note')
        result['note']=note
    if 'starred' in value:
        if type(value['starred']) is not bool: raise ValueError('invalid starred')
        result['starred']=value['starred']
    if 'tags' in value:
        tags=value['tags']
        if not isinstance(tags,list) or len(tags)>50 or any(not isinstance(t,str) or not t.strip() or len(t)>80 for t in tags):
            raise ValueError('invalid tags')
        combined=(result['tags'] if add_tags else [])+[t.strip() for t in tags]
        result['tags']=list(dict.fromkeys(combined))
        if len(result['tags'])>50: raise ValueError('too many tags')
    return result


class _ThreadOutput:
    def __init__(self, owner, fallback, log):
        self.owner, self.fallback, self.log = owner, fallback, log
    def write(self, text):
        if threading.get_ident() == self.owner:
            self.log(text)
            return len(text)
        return self.fallback.write(text)
    def flush(self):
        self.fallback.flush()
    def __getattr__(self, name):
        return getattr(self.fallback, name)


class Console:
    def __init__(self, cfg, *, mock=False, output_root=OUTPUT_ROOT):
        self.mock = mock
        self._mock_dir = tempfile.TemporaryDirectory(prefix='nero_console_mock_') if mock else None
        self.cfg = dataclasses.replace(cfg, estop_file=str(Path(self._mock_dir.name)/'estop.lock')) if mock else cfg
        self.output_root = Path(self._mock_dir.name)/'outputs' if mock else Path(output_root)
        self.token = secrets.token_urlsafe(32)
        self.lock = threading.RLock()
        self.video_lock = threading.Lock()
        self.catalog_lock = threading.RLock()
        self.active_run_id = None
        self.task = None
        self.phase = None
        self.preview = None
        self.preview_dir = None
        self.monitor = None
        self.history = []
        self.logs = ''
        self.pending = None
        self.pending_event = None
        self.pending_approved = False
        self.estop = EstopLatch(self.cfg.estop_file)
        self.estop_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.driver_lock = threading.RLock()
        self.driver_thread = None
        self.driver_task = None
        self.driver_stop_event = threading.Event()
        self.driver_release_event = threading.Event()
        self.driver_auto_release = True
        self.driver_started_at = None
        self.driver_status = {
            'task': None,
            'active': False,
            'serial': getattr(self.cfg, 'driver_can_serial', None),
            'mode': None,
            'auto_release_on_grasp': True,
            'elapsed_s': 0.0,
            'error': None,
            'last_result': None,
        }
        self.dynamic_jpeg = None
        self.dynamic_status = None
        self.wrist_jpeg = None
        self.wrist_fusion_active = False
        self.dual_camera_status = {name:{'active':False,'fps':0.,'usb_type':None,'center_depth_mm':None,'error':None} for name in ('top','wrist')}

    def log(self, text):
        with self.lock:
            self.logs = (self.logs + str(text))[-50000:]
            for line in str(text).splitlines():
                if line.startswith('Phase '): self.phase = line

    def status(self):
        with self.driver_lock:
            elapsed = (
                round(time.monotonic() - self.driver_started_at, 2)
                if self.driver_task is not None and self.driver_started_at is not None
                else float(self.driver_status.get('elapsed_s') or 0.0)
            )
            driver = {
                **self.driver_status,
                'task': self.driver_task,
                'active': self.driver_task is not None,
                'auto_release_on_grasp': self.driver_auto_release,
                'elapsed_s': elapsed,
            }
        with self.lock:
            return {'task': self.task, 'phase': self.phase, 'estop_latched': self.estop.latched,
                    'preview': self.preview, 'monitor': self.monitor, 'history': list(self.history),
                    'preview_revision': self.preview_dir.name if self.preview_dir else None,
                    'dynamic_status': self.dynamic_status,
                    'dual_camera_status': {name:dict(value) for name,value in self.dual_camera_status.items()},
                    'wrist_calibration_reviewed':self.cfg.wrist_calibration_reviewed,
                    'wrist_fusion_active':self.wrist_fusion_active,
                    'wrist_frame_available':self.wrist_jpeg is not None,
                    'driver': driver,
                    'logs': self.logs, 'pending': dict(self.pending) if self.pending else None,
                    'mock': self.mock}

    def trigger(self):
        # No task lock: interrupt active workers (both arms) or outstanding confirmation.
        with self.estop_lock:
            self.estop.trigger()
        self.stop_event.set()
        self.driver_stop_event.set()
        with self.lock:
            if self.pending_event: self.pending_event.set()
        self.log('\n软急停已锁存；物理停止尚需现场确认。\n')

    def reset(self):
        with self.lock, self.driver_lock:
            if self.task or self.driver_task: raise RuntimeError('任务运行中，禁止解除软急停')
            with self.estop_lock:
                self.estop.reset()

    def confirm(self, challenge):
        with self.lock:
            if not self.pending or not hmac.compare_digest(self.pending['id'], str(challenge)):
                raise RuntimeError('确认已失效')
            if self.estop.latched: raise RuntimeError('软急停已锁存')
            self.pending_approved = True
            self.pending_event.set()

    def operator_confirmation(self, summary):
        with self.lock:
            if self.estop.latched: raise RuntimeError('软急停已锁存')
            event = threading.Event()
            self.pending = {'id': secrets.token_urlsafe(18), 'summary': summary}
            self.pending_event = event
            self.pending_approved = False
        self.log('\n等待操作员确认实际目标参数。\n')
        event.wait(120)
        with self.lock:
            approved = self.pending_approved and not self.estop.latched
            self.pending = self.pending_event = None
            self.pending_approved = False
        if not approved: raise RuntimeError('操作员未确认或确认超时')
        return True

    def cancel_confirmation(self, challenge):
        with self.lock:
            if not self.pending or not hmac.compare_digest(self.pending['id'], str(challenge)):
                raise RuntimeError('确认已失效')
            self.pending_event.set()

    def start(self, action, payload):
        with self.lock:
            if self.task: raise RuntimeError('已有任务运行中')
            if action in MOTION and self.estop.latched: raise RuntimeError('软急停已锁存')
            if action in {'hover', 'grasp'} and (not self.preview or not self.preview.get('executable')):
                raise ValueError('需要先完成可执行的预览')
            if action == 'go-ready' and type(payload.get('open_gripper', True)) is not bool:
                raise ValueError('open_gripper 必须为布尔值')
            if action in DYNAMIC:
                if type(payload.get('use_wrist_fusion',False)) is not bool: raise ValueError('invalid wrist fusion flag')
                if type(payload.get('record_clean_demo',False)) is not bool: raise ValueError('invalid clean recording flag')
                if payload.get('record_clean_demo',False) and not payload.get('use_wrist_fusion',False): raise ValueError('clean recording requires wrist fusion')
                if payload.get('use_wrist_fusion',False) and (not self.cfg.wrist_calibration_reviewed or self.cfg.T_flange_wrist is None): raise ValueError('reviewed wrist calibration required')
                duration = payload.get('duration_s', 15.)
                velocity = payload.get('max_vel_rad_s', .80)
                lead = payload.get('lead_time_s', .14)
                if (isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or not 0 < duration <= 120 or
                    isinstance(velocity, bool) or not isinstance(velocity, (int, float)) or not math.isfinite(velocity) or not .12 <= velocity <= 2.50 or
                    isinstance(lead, bool) or not isinstance(lead, (int, float)) or not math.isfinite(lead) or not 0 <= lead <= .60):
                    raise ValueError('无效的动态持续时间或速度')
                from ..dynamic_grasp import DynamicGraspConfig
                DynamicGraspConfig(max_vel_rad_s=velocity,lead_time_s=lead, **{key:payload[key] for key in ('speed_percent','max_accel_rad_s2') if key in payload})
                self.stop_event.clear()
                self.dynamic_jpeg = self.dynamic_status = self.wrist_jpeg = None
            if action == DUAL_PREVIEW:
                self.stop_event.clear(); self.dynamic_jpeg=self.wrist_jpeg=None
                self.dynamic_status=None
                self.dual_camera_status={name:{'active':False,'fps':0.,'usb_type':None,'center_depth_mm':None,'error':None} for name in ('top','wrist')}
            if action == 'preview':
                self.preview = self.preview_dir = None
            stamp = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
            self.task = action
            self.wrist_fusion_active = action in DYNAMIC and payload.get('use_wrist_fusion',False)
            self.phase = action
            self.active_run_id = ('dyn_'+stamp if action in DYNAMIC else 'day2_console_'+stamp if action=='preview' else
                                  self.preview_dir.name if action in ('hover','grasp') and self.preview_dir else None)
            threading.Thread(target=self._worker, args=(action, payload, stamp), daemon=True).start()

    def stop_dynamic(self):
        with self.lock:
            if self.task not in DYNAMIC | {DUAL_PREVIEW}: raise RuntimeError('没有动态任务运行')
            self.stop_event.set()
            if self.pending_event: self.pending_event.set()

    def dynamic_frame(self, jpeg, status):
        with self.lock:
            self.dynamic_jpeg = jpeg
            self.dynamic_status = status
            active_task = self.task
        phase = str((status or {}).get('phase') or '').upper()
        if active_task == 'dynamic-grasp' and phase in ('CLOSE', 'LIFT'):
            with self.driver_lock:
                if self.driver_auto_release and self.driver_task == 'driver-wave' and not self.driver_release_event.is_set():
                    self.driver_release_event.set()
                    self.log(f'[driver] 老臂进入 {phase} 阶段，触发驱动臂平滑刹停并自动松爪\n')

    def start_driver(self, payload):
        from ..driver_arm import DriverWaveConfig
        if self.estop.latched:
            raise RuntimeError('软急停已锁存')
        auto_release = payload.get('auto_release_on_grasp', True)
        if type(auto_release) is not bool:
            raise ValueError('auto_release_on_grasp 必须为布尔值')
        wave_kwargs = {
            'mode': payload.get('mode', 'push_sweep'),
            'amp_deg': float(payload.get('amp_deg', 20.0)),
            'j4_amp_deg': float(payload.get('j4_amp_deg', payload.get('push_deg', 8.0))),
            'freq_hz': float(payload.get('freq_hz', 0.35)),
            'duration_s': float(payload.get('duration_s', 30.0)),
            'min_z_m': float(payload.get('min_z_m', 0.05)),
            'close_gripper': bool(payload.get('close_gripper', False)),
            'release_on_exit': bool(payload.get('release_on_exit', False)),
        }
        if payload.get('can_serial') is not None:
            wave_kwargs['can_serial'] = payload['can_serial']
        wave_cfg = DriverWaveConfig(**wave_kwargs)
        stamp = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
        serial = wave_cfg.can_serial or getattr(self.cfg, 'driver_can_serial', None)
        with self.driver_lock:
            if self.driver_task is not None:
                raise RuntimeError('驱动臂已有任务运行中')
            self.driver_stop_event.clear()
            self.driver_release_event.clear()
            self.driver_auto_release = auto_release
            self.driver_task = 'driver-wave'
            self.driver_started_at = time.monotonic()
            self.driver_status = {
                'task': 'driver-wave',
                'active': True,
                'serial': serial,
                'mode': wave_cfg.mode,
                'auto_release_on_grasp': auto_release,
                'elapsed_s': 0.0,
                'error': None,
                'last_result': self.driver_status.get('last_result'),
            }
            self.driver_thread = threading.Thread(
                target=self._driver_wave_worker,
                args=(wave_cfg, stamp),
                daemon=True,
            )
            self.driver_thread.start()

    def stop_driver(self):
        with self.driver_lock:
            if self.driver_task != 'driver-wave':
                raise RuntimeError('没有驱动臂摆动任务运行')
            self.driver_stop_event.set()

    def driver_gripper(self, payload):
        if self.estop.latched:
            raise RuntimeError('软急停已锁存')
        action = payload.get('action')
        if action not in ('open', 'close'):
            raise ValueError('action 必须为 open 或 close')
        force_n = float(payload.get('force_n', 1.2))
        if not math.isfinite(force_n) or not 0.5 <= force_n <= 1.5:
            raise ValueError('force_n 必须在 [0.5, 1.5] 之间')
        can_serial = payload.get('can_serial')
        stamp = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
        serial = can_serial or getattr(self.cfg, 'driver_can_serial', None)
        with self.driver_lock:
            if self.driver_task is not None:
                raise RuntimeError('驱动臂已有任务运行中')
            self.driver_stop_event.clear()
            self.driver_task = 'driver-gripper'
            self.driver_started_at = time.monotonic()
            self.driver_status = {
                'task': 'driver-gripper',
                'active': True,
                'serial': serial,
                'mode': action,
                'auto_release_on_grasp': self.driver_auto_release,
                'elapsed_s': 0.0,
                'error': None,
                'last_result': self.driver_status.get('last_result'),
            }
            self.driver_thread = threading.Thread(
                target=self._driver_gripper_worker,
                args=(action, force_n, can_serial, stamp),
                daemon=True,
            )
            self.driver_thread.start()

    def _driver_wave_worker(self, wave_cfg, stamp):
        from ..driver_arm import run_driver_wave
        from ..robot import MockNeroBackend
        original_out, original_err = sys.stdout, sys.stderr
        sys.stdout = _ThreadOutput(threading.get_ident(), original_out, self.log)
        sys.stderr = _ThreadOutput(threading.get_ident(), original_err, self.log)
        folder = self.output_root / ('driver_' + stamp)
        stop_ev = self.driver_stop_event
        backend_factory = None
        if self.mock:
            class _MockConsoleDriverBackend(MockNeroBackend):
                def send_move_js(self, q_rad):
                    super().send_move_js(q_rad)
                    stop_ev.wait(0.01)
            backend_factory = lambda c, read_only=True: _MockConsoleDriverBackend()
        try:
            self.log(f'\n[driver:{stamp}] driver-wave ({wave_cfg.mode}) 开始\n')
            result = run_driver_wave(
                self.cfg,
                folder,
                wave_cfg=wave_cfg,
                mock=self.mock,
                claim_idle_ethernet=True,
                confirm_fn=lambda _: True,
                stop_event=self.driver_stop_event,
                release_event=self.driver_release_event,
                backend_factory=backend_factory,
            )
            with self.driver_lock:
                elapsed = round(time.monotonic() - self.driver_started_at, 2) if self.driver_started_at else 0.0
                self.driver_status.update(
                    active=False,
                    task=None,
                    elapsed_s=elapsed,
                    error=None,
                    last_result=result,
                )
            self.log(f'[driver:{stamp}] 完成 ({result.get("status")})\n')
        except BaseException as exc:
            err = f'{type(exc).__name__}: {exc}'
            with self.driver_lock:
                elapsed = round(time.monotonic() - self.driver_started_at, 2) if self.driver_started_at else 0.0
                self.driver_status.update(
                    active=False,
                    task=None,
                    elapsed_s=elapsed,
                    error=err,
                )
            self.log(traceback.format_exc())
        finally:
            if sys.stdout is not original_out: sys.stdout = original_out
            if sys.stderr is not original_err: sys.stderr = original_err
            with self.driver_lock:
                self.driver_task = None
                self.driver_status['active'] = False
                self.driver_status['task'] = None

    def _driver_gripper_worker(self, action, force_n, can_serial, stamp):
        from ..driver_arm import set_driver_gripper
        original_out, original_err = sys.stdout, sys.stderr
        sys.stdout = _ThreadOutput(threading.get_ident(), original_out, self.log)
        sys.stderr = _ThreadOutput(threading.get_ident(), original_err, self.log)
        try:
            self.log(f'\n[driver:{stamp}] driver-gripper ({action}) 开始\n')
            result = set_driver_gripper(
                self.cfg,
                action,
                can_serial=can_serial,
                force_n=force_n,
                claim_idle_ethernet=True,
                mock=self.mock,
            )
            with self.driver_lock:
                elapsed = round(time.monotonic() - self.driver_started_at, 2) if self.driver_started_at else 0.0
                self.driver_status.update(
                    active=False,
                    task=None,
                    elapsed_s=elapsed,
                    error=None,
                    last_result=result,
                )
            self.log(f'[driver:{stamp}] 夹爪 {action} 完成\n')
        except BaseException as exc:
            err = f'{type(exc).__name__}: {exc}'
            with self.driver_lock:
                elapsed = round(time.monotonic() - self.driver_started_at, 2) if self.driver_started_at else 0.0
                self.driver_status.update(
                    active=False,
                    task=None,
                    elapsed_s=elapsed,
                    error=err,
                )
            self.log(traceback.format_exc())
        finally:
            if sys.stdout is not original_out: sys.stdout = original_out
            if sys.stderr is not original_err: sys.stderr = original_err
            with self.driver_lock:
                self.driver_task = None
                self.driver_status['active'] = False
                self.driver_status['task'] = None

    def wrist_frame(self, jpeg):
        with self.lock: self.wrist_jpeg=jpeg

    def _worker(self, action, payload, stamp):
        original_out, original_err = sys.stdout, sys.stderr
        sys.stdout = _ThreadOutput(threading.get_ident(), original_out, self.log)
        sys.stderr = _ThreadOutput(threading.get_ident(), original_err, self.log)
        entry = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'id': stamp, 'action': action,
                 'result': 'error', 'closed_width_mm': None, 'max_tracking_error_rad': None, 'artifact_dir': None}
        try:
            self.log(f'\n[{stamp}] {action} 开始\n')
            if action==DUAL_PREVIEW:
                result=self._dual_camera_preview()
            elif self.mock:
                result = self._mock_action(action, payload, stamp)
            else:
                result = self._real_action(action, payload, stamp)
            if isinstance(result, dict):
                entry['top_wrist_diff_mm'] = result.get('top_wrist_diff_mm')
                entry['artifact_dir'] = result.get('run_dir') or result.get('artifact_dir')
                width = result.get('closed_gripper_width_m')
                if width is not None: entry['closed_width_mm'] = float(width)*1000
                errors = [float(v) for k, v in result.items() if k.endswith('max_err_rad') or k == 'max_tracking_error_rad' if v is not None]
                if errors: entry['max_tracking_error_rad'] = max(errors)
            entry['result'] = result.get('status', 'completed') if isinstance(result, dict) else 'completed'
            self.log(f'[{stamp}] 完成\n')
        except BaseException as exc:
            entry['error'] = f'{type(exc).__name__}: {exc}'
            self.log(traceback.format_exc())
        finally:
            if sys.stdout is not original_out: sys.stdout = original_out
            if sys.stderr is not original_err: sys.stderr = original_err
            with self.lock:
                self.history.append(entry)
                self.task = None
                self.wrist_fusion_active = False
                self.phase = None
                self.active_run_id = None

    def _dual_camera_preview(self):
        import cv2
        import numpy as np
        rig=None; started=time.monotonic(); counter=0; last_seq={}
        try:
            if not self.mock:
                from ..cameras import DualCameraRig, TopD436Camera, create_wrist_camera
                rig=DualCameraRig(TopD436Camera(self.cfg),create_wrist_camera(self.cfg))
                rig.start()
            while not self.stop_event.is_set():
                counter+=1; now=time.monotonic()
                if self.mock:
                    frames={}
                    for name in ('top','wrist'):
                        image=np.full((480,640,3), (225,235,245) if name=='top' else (240,230,220),np.uint8)
                        depth=np.full((480,640),350. if name=='top' else 180.,np.float32)
                        frames[name]=(image,depth,'MOCK',counter,10.)
                else:
                    with rig.lock: snapshot=dict(rig.frames)
                    stats=rig.stats(); frames={}
                    for name in ('top','wrist'):
                        info=stats[name]
                        if info['error']: raise RuntimeError(f'{name}: {info["error"]}')
                        if info['timeout'] and now-started>3.: raise RuntimeError(f'{name}: 相机帧超时')
                        frame=snapshot.get(name)
                        if frame is not None and not info['timeout']:
                            frames[name]=(frame.bgr,frame.depth_mm,frame.usb_type,frame.frame_seq,info['fps'])
                for name,(bgr,depth,usb,seq,fps) in frames.items():
                    if last_seq.get(name)==seq: continue
                    last_seq[name]=seq; image=np.asarray(bgr).copy(); depth=np.asarray(depth)
                    h,w=image.shape[:2]; cy,cx=depth.shape[0]//2,depth.shape[1]//2
                    sample=depth[max(0,cy-5):cy+5,max(0,cx-5):cx+5]
                    valid=sample[np.isfinite(sample)&(sample>0)]
                    center=float(np.median(valid)) if valid.size else None
                    ok,jpeg=cv2.imencode('.jpg',image)
                    if not ok: raise RuntimeError(f'{name}: JPEG 编码失败')
                    state={'active':True,'fps':float(fps),'usb_type':str(usb),'center_depth_mm':center,'error':None}
                    with self.lock:
                        if name=='top': self.dynamic_jpeg=jpeg.tobytes()
                        else: self.wrist_jpeg=jpeg.tobytes()
                        self.dual_camera_status[name]=state
                self.stop_event.wait(.1 if self.mock else .03)
            return {'status':'stopped','tx_frames':0}
        except Exception as exc:
            with self.lock:
                for state in self.dual_camera_status.values(): state['error']=str(exc)
            raise
        finally:
            try:
                if rig is not None: rig.close()
            finally:
                with self.lock:
                    for state in self.dual_camera_status.values(): state['active']=False
                    self.dynamic_jpeg=self.wrist_jpeg=None

    def catalog_list(self, scope):
        if scope not in ('active','trash'): raise ValueError('invalid scope')
        with self.catalog_lock:
            catalog=_load_catalog(self.output_root)
            active=_list_runs(self.output_root)
            trash=_list_runs(_system_dir(self.output_root,'_trash'),include_missing=True)
            for row in active+trash:
                row.update(_metadata({},catalog.get(row['run_id'])))
            counts={}
            for row in active: counts[row['category']]=counts.get(row['category'],0)+1
            categories=sorted(set(_CATEGORIES)|{r['category'] for r in active+trash})
            return {'runs':active if scope=='active' else trash,'scope':scope,
                    'counts':{'all':len(active),'starred':sum(r['starred'] for r in active),
                              'trash':len(trash),'categories':counts},'categories':categories}

    def catalog_batch(self, action, ids, meta=None, *, add_tags=False, scope='active'):
        if action not in ('set_meta','trash','restore','purge'): raise ValueError('invalid action')
        if scope not in ('active','trash'): raise ValueError('invalid scope')
        if not isinstance(ids,list) or not ids or len(ids)>2000 or any(not isinstance(x,str) for x in ids) or len(ids)!=len({x.casefold() for x in ids}):
            raise ValueError('invalid run ids')
        root=Path(self.output_root).resolve()
        for run_id in ids: _run_dir(root,run_id)
        with self.catalog_lock, self.video_lock:
            trash=_system_dir(root,'_trash',create=action in ('trash','restore','purge'))
            catalog=_load_catalog(root)
            paths=[]
            for run_id in ids:
                active=_run_dir(root,run_id); discarded=_run_dir(trash,run_id)
                source=discarded if action in ('restore','purge') or (action=='set_meta' and scope=='trash') else active
                destination=active if action=='restore' else discarded
                if not source.is_dir() or (source==active and not _run_video(source,'top_rgb.mp4').is_file()):
                    raise FileNotFoundError(f'录像不存在：{run_id}')
                if action in ('trash','restore') and destination.exists(): raise RuntimeError(f'目标目录已存在：{run_id}')
                paths.append((run_id,source,destination))
            if action=='set_meta':
                # Validate the entire batch before changing the persistent file.
                updates={run_id:_metadata(meta,catalog.get(run_id),add_tags=add_tags) for run_id,_,_ in paths}
                catalog.update(updates); _write_catalog(root,catalog)
            elif action=='trash':
                with self.lock:
                    if self.task and (self.active_run_id is None or self.active_run_id.casefold() in {x.casefold() for x in ids}):
                        raise RuntimeError('运行中的任务目录不能移入回收站')
                    for _,source,destination in paths: os.rename(source,destination)
            elif action=='restore':
                for _,source,destination in paths: os.rename(source,destination)
            else:
                for run_id,source,_ in paths:
                    shutil.rmtree(source)
                    if not _run_dir(root,run_id).exists(): catalog.pop(run_id,None)
                _write_catalog(root,catalog)
        return {'ok':True,'count':len(ids)}

    def export_runs(self, ids):
        if not isinstance(ids,list) or not ids or len(ids)>2000 or any(not isinstance(x,str) for x in ids) or len(ids)!=len({x.casefold() for x in ids}):
            raise ValueError('invalid run ids')
        root=Path(self.output_root).resolve()
        with self.catalog_lock:
            catalog=_load_catalog(root); files=[]; summary=[]
            indexed={row['run_id']:row for row in _list_runs(root)}
            with self.lock:
                if self.task and (self.active_run_id is None or self.active_run_id.casefold() in {x.casefold() for x in ids}):
                    raise RuntimeError('运行中的任务目录不能导出')
            for run_id in ids:
                folder=_run_dir(root,run_id)
                if not folder.is_dir() or run_id not in indexed: raise FileNotFoundError(f'录像不存在：{run_id}')
                sources=[]
                for name in ('top_rgb.mp4','result.json','trajectory.jsonl'):
                    source=_run_video(folder,name)
                    if not source.is_file(): raise RuntimeError(f'{run_id} 缺少 {name}，无法完整导出')
                    sources.append(source)
                wrist=_run_video(folder,'wrist_rgb.mp4')
                if wrist.is_file(): sources.append(wrist)
                files.append((run_id,sources)); summary.append({**indexed[run_id],**_metadata({},catalog.get(run_id))})
            exports=_system_dir(root,'_exports',create=True)
            name='curated_'+time.strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]+'.zip'
            temp=exports/('.'+uuid.uuid4().hex+'.tmp')
            try:
                with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_DEFLATED,allowZip64=True) as archive:
                    for run_id,sources in files:
                        for source in sources: archive.write(source,f'{run_id}/{source.name}')
                    archive.writestr('catalog_summary.json',json.dumps(summary,ensure_ascii=False,indent=2))
                os.replace(temp,exports/name)
            finally: temp.unlink(missing_ok=True)
        return {'ok':True,'download_url':'/api/exports/'+name,'filename':name}

    def reveal_run(self, run_id, *, scope='active', view='top'):
        if scope not in ('active','trash'): raise ValueError('invalid scope')
        if view not in ('top','wrist'): raise ValueError('invalid view')
        with self.catalog_lock:
            root=self.output_root if scope=='active' else _system_dir(self.output_root,'_trash')
            folder=_run_dir(root,run_id)
            if not folder.is_dir(): raise FileNotFoundError(f'录像目录不存在：{run_id}')
            preferred=_run_video(folder,'wrist_rgb.mp4' if view=='wrist' else 'top_rgb.mp4')
            fallback=_run_video(folder,'top_rgb.mp4')
            target=preferred if preferred.is_file() else (fallback if fallback.is_file() else folder)
            select_file=target.is_file()
        _reveal_path(target,select_file=select_file)
        return {'ok':True,'path':str(target)}

    def _real_action(self, action, payload, stamp):
        from ..static_grasp import preview_grasp, run_static_grasp, go_ready
        if action == 'track-preview':
            from ..dynamic_grasp import track_preview
            folder = self.output_root / ('dyn_' + stamp)
            result = track_preview(self.cfg, folder, duration_s=payload.get('duration_s',15.),
                                   stop_event=self.stop_event, frame_callback=self.dynamic_frame,lead_time_s=payload.get('lead_time_s',.14),
                                   use_wrist_fusion=payload.get('use_wrist_fusion',False), wrist_frame_callback=self.wrist_frame,
                                   **({'wrist_video_path':folder/'wrist_rgb.mp4'} if payload.get('use_wrist_fusion',False) else {}))
            return {**result, 'artifact_dir': str(folder)}
        if action in {'track-only', 'dynamic-grasp'}:
            from ..dynamic_grasp import DynamicGraspConfig, run_dynamic_grasp
            folder = self.output_root / ('dyn_' + stamp)
            return run_dynamic_grasp(self.cfg, folder, track_only=action=='track-only',
                duration_s=payload.get('duration_s',15.),
                dyn_cfg=DynamicGraspConfig(max_vel_rad_s=payload.get('max_vel_rad_s',.80),lead_time_s=payload.get('lead_time_s',.14),
                    use_wrist_fusion=payload.get('use_wrist_fusion',False),
                    **{key:payload[key] for key in ('speed_percent','max_accel_rad_s2') if key in payload}),
                claim_idle_ethernet=True, confirm_fn=self.operator_confirmation, record_clean_demo=payload.get('record_clean_demo',False),
                stop_event=self.stop_event, frame_callback=self.dynamic_frame, wrist_frame_callback=self.wrist_frame,
                **({'wrist_video_path':folder/'wrist_rgb.mp4'} if payload.get('use_wrist_fusion',False) else {}))
        if action == 'preview':
            folder = self.output_root / ('day2_console_' + stamp)
            try:
                report = preview_grasp(self.cfg, folder)
            except Exception as exc:
                if (folder/'target_preview.jpg').is_file():
                    report = {'executable': False, 'planning_error': [str(exc)]}
                    if (folder/'plan.json').is_file():
                        try:
                            report = json.loads((folder/'plan.json').read_text(encoding='utf-8'))
                        except (ValueError, OSError):
                            pass
                    # A failed preview must never become executable.
                    report['executable'] = False
                    with self.lock:
                        self.preview = report
                        self.preview_dir = folder
                raise
            with self.lock:
                self.preview, self.preview_dir = report, folder
            return {'artifact_dir': str(folder)}
        if action in {'hover', 'grasp'}:
            return run_static_grasp(self.cfg, self.preview_dir/'plan.json', hover_only=action=='hover',
                                    claim_idle_ethernet=True, confirm_fn=self.operator_confirmation)
        if action == 'go-ready':
            return go_ready(self.cfg, open_gripper=payload.get('open_gripper', True),
                            claim_idle_ethernet=True, confirm_fn=self.operator_confirmation)
        if action == 'monitor':
            from ..robot import RealNeroBackend
            from ..operations import read_initial
            backend = RealNeroBackend(self.cfg, read_only=True)
            try:
                backend.connect()
                state = read_initial(backend)
                if backend.tx_frames: raise RuntimeError('read-only CAN transmission violation')
                with self.lock: self.monitor = dataclasses.asdict(state)
            finally: backend.close()
            return {}
        raise ValueError('unknown action')

    def _mock_action(self, action, payload, stamp):
        if action in DYNAMIC:
            if action in MOTION:
                self.operator_confirmation(json.dumps({'mock': True, 'action': action,
                    'duration_s':payload.get('duration_s',15.), 'max_vel_rad_s':payload.get('max_vel_rad_s',.80),
                    'lead_time_s':payload.get('lead_time_s',.14)},ensure_ascii=False))
            return self._mock_dynamic(action,payload,stamp)
        if action == 'preview':
            import cv2
            import numpy as np
            folder = self.output_root / ('day2_console_' + stamp)
            folder.mkdir(parents=True)
            image = np.zeros((360, 640, 3), dtype=np.uint8)
            cv2.putText(image, 'MOCK PREVIEW', (100, 180), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 220, 200), 3)
            cv2.imwrite(str(folder/'target_preview.jpg'), image)
            report = {'executable': True, 'target': {'clamped_grasp_xyz_m': [-.3,.2,.01], 'point_count': 500},
                      'waypoints': {'grasp': {'position_error_m': .001, 'orientation_error_deg': .5}}}
            (folder/'plan.json').write_text(json.dumps(report), encoding='utf-8')
            with self.lock: self.preview, self.preview_dir = report, folder
            return {'artifact_dir': str(folder)}
        if action in MOTION:
            self.operator_confirmation(json.dumps({'mock': True, 'action': action, 'target': self.preview,
                                                   'ready_pose_q_rad': self.cfg.ready_pose_q_rad,
                                                   'open_gripper': payload.get('open_gripper', True)}, ensure_ascii=False))
            if self.estop.latched: raise RuntimeError('软急停已锁存')
            return {'status': 'completed', 'closed_gripper_width_m': .012 if action == 'grasp' else None,
                    'max_tracking_error_rad': .002}
        if action == 'monitor':
            with self.lock: self.monitor = {'q_rad': self.cfg.ready_pose_q_rad, 'tcp_pose_m_rad': [-.38,.283,.386,0,0,0],
                'gripper_width_m': .07, 'arm_status': 'MOCK', 'ctrl_mode': 'MOCK'}
            return {}
        raise ValueError('unknown action')

    def _mock_dynamic(self, action, payload, stamp):
        import cv2
        import numpy as np
        folder = self.output_root / ('dyn_' + stamp)
        folder.mkdir(parents=True)
        writer = cv2.VideoWriter(str(folder/'top_rgb.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), 10., (640,360))
        if not writer.isOpened(): raise RuntimeError('mock video writer failed')
        wrist_writer=cv2.VideoWriter(str(folder/'wrist_rgb.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10.,(640,360)) if payload.get('use_wrist_fusion',False) else None
        if wrist_writer is not None and not wrist_writer.isOpened():
            writer.release(); raise RuntimeError('mock wrist video writer failed')
        clean=payload.get('record_clean_demo',False)
        raw_writers=[cv2.VideoWriter(str(folder/f'raw_{name}_rgb.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10.,(640,360)) for name in ('top','wrist')] if clean else []
        if any(not w.isOpened() for w in raw_writers): raise RuntimeError('mock raw video writer failed')
        raw_times=[]
        end=time.monotonic()+payload.get('duration_s',15.); start=time.monotonic(); n=0
        phases=['TRACK','DESCEND','CLOSE','LIFT'] if action=='dynamic-grasp' else ['TRACK']
        result={'status':'completed','mock':True,'artifact_dir':str(folder)}
        try:
            with (folder/'trajectory.jsonl').open('w',encoding='utf-8') as f:
                while time.monotonic()<end and not self.stop_event.is_set():
                    if self.estop.latched: raise RuntimeError('estop latched')
                    elapsed=time.monotonic()-start
                    phase=phases[min(int(elapsed),len(phases)-1)]
                    x=-.31+.025*math.sin(elapsed*2); v=.05*math.cos(elapsed*2)
                    tcp=[-.30,.20,.09]; raw=[x,.22,.006]
                    snap={'phase':phase,'detected':True,'raw_target_xyz':[x,.22,.006],
                          'detection_source':'union' if self.wrist_fusion_active else 'top',
                          'top_raw_xy':[x,.22], 'wrist_raw_xy':[x,.22] if self.wrist_fusion_active else None,
                          'top_wrist_diff_mm':0. if self.wrist_fusion_active else None,
                          'pred_target_xyz':[x+v*payload.get('lead_time_s',.14),.22,.006],'target_changed':n==0,
                          'cable_vel_xy':[v,0.], 'speed_m_s':abs(v), 'grasp_yaw':0.,
                          'tcp_xyz':tcp,'raw_xy_err_m':math.hypot(tcp[0]-raw[0],tcp[1]-raw[1]),
                          'dist_3d_m':math.dist(tcp,raw),'yaw_err_deg':0.,
                          'window_ready':False,'cmd_q_rad':list(self.cfg.ready_pose_q_rad),'meas_q_rad':list(self.cfg.ready_pose_q_rad),'meas_tcp':None,
                          't_mono_ns':time.perf_counter_ns(), **{f'raw_{camera}_frame_idx':n if clean else None for camera in ('top','wrist')},
                          **{f'raw_{camera}_frame_mono_ns':None for camera in ('top','wrist')},
                          'gripper_width_m':None,'t_wall_ns':time.time_ns(),'mock':True}
                    image=np.zeros((360,640,3),np.uint8); center=(int(320+(x+.31)*3000),180)
                    cv2.line(image,(center[0]-60,180),(center[0]+60,180),(0,220,0),12)
                    if clean:
                        stamp_ns=time.perf_counter_ns(); raw_times.append(stamp_ns)
                        for raw_writer in raw_writers: raw_writer.write(image)
                        snap.update(raw_top_frame_mono_ns=stamp_ns,raw_wrist_frame_mono_ns=stamp_ns,t_mono_ns=time.perf_counter_ns())
                    f.write(json.dumps(snap)+'\n'); f.flush()
                    writer.write(image); ok,jpeg=cv2.imencode('.jpg',image)
                    if ok: self.dynamic_frame(jpeg.tobytes(),snap)
                    if self.wrist_fusion_active:
                        wrist=image.copy()
                        cv2.drawMarker(wrist,(320,180),(0,0,255),cv2.MARKER_CROSS,14,2)
                        if wrist_writer is not None: wrist_writer.write(wrist)
                        ok,wrist_jpeg=cv2.imencode('.jpg',wrist)
                        if ok: self.wrist_frame(wrist_jpeg.tobytes())
                    n+=1; self.stop_event.wait(.1)
            if self.stop_event.is_set(): result['status']='stopped'
            return result
        except BaseException as exc:
            result.update(status='error',error=str(exc)); raise
        finally:
            writer.release()
            if wrist_writer is not None: wrist_writer.release()
            for raw_writer in raw_writers: raw_writer.release()
            if clean:
                for camera in ('top','wrist'):
                    (folder/f'raw_{camera}_frame_mono_ns.json').write_text(json.dumps(raw_times),encoding='utf-8')
                    result[f'raw_{camera}_video_frames']=len(raw_times)
                    result[f'raw_{camera}_video_actual_fps']=(len(raw_times)-1)*1e9/(raw_times[-1]-raw_times[0]) if len(raw_times)>1 else None
            (folder/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')


def _json_default(value):
    if hasattr(value, 'item') and callable(value.item):
        return value.item()
    raise TypeError(f'Object of type {value.__class__.__name__} is not JSON serializable')


def make_server(console, port=8789, host='127.0.0.1'):
    if host != '127.0.0.1': raise ValueError('only 127.0.0.1 is permitted')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def respond(self, status, body, content_type='application/json; charset=utf-8'):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=_json_default).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            try:
                self.end_headers(); self.wfile.write(data)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError): pass
        def host_ok(self):
            return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'
        def video(self, run_id, scope, view):
            try:
                if scope not in ('active','trash'): raise ValueError('invalid scope')
                with console.catalog_lock, console.video_lock:
                    root=console.output_root if scope=='active' else _system_dir(console.output_root,'_trash')
                    folder=_run_dir(root,unquote(run_id))
                    video=_browser_video(folder,view)
                    stream=video.open('rb')
                with stream:
                    size=os.fstat(stream.fileno()).st_size
                    start,end=0,size-1
                    header=self.headers.get('Range')
                    if header:
                        match=re.fullmatch(r'bytes=(\d*)-(\d*)',header.strip())
                        if not match or not (match[1] or match[2]) or not size:
                            return self.bad_range(size)
                        if not match[1]:
                            count=int(match[2])
                            if count<=0: return self.bad_range(size)
                            start=max(0,size-count)
                        else:
                            start=int(match[1]); end=min(int(match[2]),size-1) if match[2] else size-1
                        if start>=size or start>end: return self.bad_range(size)
                    self.send_response(206 if header else 200)
                    self.send_header('Content-Type','video/mp4')
                    self.send_header('Accept-Ranges','bytes')
                    self.send_header('Content-Length',str(max(0,end-start+1)))
                    self.send_header('Cache-Control','no-store')
                    self.send_header('X-Content-Type-Options','nosniff')
                    if header: self.send_header('Content-Range',f'bytes {start}-{end}/{size}')
                    self.end_headers()
                    stream.seek(start); remaining=max(0,end-start+1)
                    while remaining:
                        chunk=stream.read(min(1024*256,remaining))
                        if not chunk: break
                        self.wfile.write(chunk); remaining-=len(chunk)
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError): pass
            except ValueError as exc: self.respond(400,{'error':str(exc)})
            except FileNotFoundError: self.respond(404,{'error':'video not found'})
            except (OSError,RuntimeError) as exc: self.respond(503,{'error':str(exc)})
        def bad_range(self, size):
            self.send_response(416)
            self.send_header('Accept-Ranges','bytes')
            self.send_header('Content-Range',f'bytes */{size}')
            self.send_header('Content-Length','0')
            self.end_headers()
        def do_GET(self):
            if not self.host_ok(): return self.respond(403, {'error':'invalid host'})
            parsed=urlsplit(self.path); path=parsed.path
            query=parse_qs(parsed.query,keep_blank_values=True)
            if path == '/':
                page = (Path(__file__).parent/'static'/'index.html').read_text(encoding='utf-8')
                return self.respond(200, page.replace('__TOKEN_JSON__', json.dumps(console.token)).encode('utf-8'), 'text/html; charset=utf-8')
            if path == '/api/status': return self.respond(200, console.status())
            if path == '/api/runs':
                try: return self.respond(200, console.catalog_list(query.get('scope',['active'])[0]))
                except ValueError as exc: return self.respond(400,{'error':str(exc)})
                except (OSError,RuntimeError) as exc: return self.respond(503,{'error':str(exc)})
            if path.startswith('/api/runs/') and path.endswith('/video'):
                return self.video(path[len('/api/runs/'):-len('/video')],query.get('scope',['active'])[0],query.get('view',['top'])[0])
            if path.startswith('/api/exports/'):
                name=unquote(path[len('/api/exports/'):])
                if not _EXPORT_NAME.fullmatch(name): return self.respond(400,{'error':'invalid export name'})
                try:
                    folder=_system_dir(console.output_root,'_exports'); file=_run_video(folder,name)
                    with file.open('rb') as stream:
                        self.send_response(200); self.send_header('Content-Type','application/zip')
                        self.send_header('Content-Length',str(os.fstat(stream.fileno()).st_size))
                        self.send_header('Content-Disposition',f'attachment; filename="{name}"')
                        self.send_header('X-Content-Type-Options','nosniff'); self.end_headers()
                        while chunk:=stream.read(256*1024): self.wfile.write(chunk)
                    return
                except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError): return
                except FileNotFoundError: return self.respond(404,{'error':'export not found'})
                except (ValueError,OSError) as exc: return self.respond(400,{'error':str(exc)})
            if path == '/api/dynamic-image':
                with console.lock: frame = console.dynamic_jpeg
                if frame: return self.respond(200, frame, 'image/jpeg')
            if path == '/api/wrist-image':
                with console.lock: frame = console.wrist_jpeg
                if frame: return self.respond(200, frame, 'image/jpeg')
            if path == '/api/preview-image':
                with console.lock: folder = console.preview_dir
                if folder and (folder/'target_preview.jpg').is_file():
                    return self.respond(200, (folder/'target_preview.jpg').read_bytes(), 'image/jpeg')
            self.respond(404, {'error':'not found'})
        def do_POST(self):
            origin = f'http://127.0.0.1:{self.server.server_port}'
            token = self.headers.get('X-Console-Token', '')
            if not self.host_ok() or self.headers.get('Origin') != origin or not hmac.compare_digest(token, console.token):
                return self.respond(403, {'error':'invalid host, origin or token'})
            try:
                n = int(self.headers.get('Content-Length', '0'))
                if n < 0 or n > 16384: raise ValueError('invalid body length')
                body = json.loads(self.rfile.read(n) or b'{}')
                if not isinstance(body, dict): raise ValueError('body must be an object')
                parsed=urlsplit(self.path); path=parsed.path
                if path == '/api/runs/batch':
                    return self.respond(200,console.catalog_batch(body.get('action'),body.get('run_ids'),body.get('meta'),add_tags=True,scope=body.get('scope','active')))
                if path == '/api/runs/export':
                    return self.respond(200,console.export_runs(body.get('run_ids')))
                match=re.fullmatch(r'/api/runs/([^/]+)/reveal',path)
                if match:
                    run_id=unquote(match[1])
                    qs=parse_qs(parsed.query,keep_blank_values=True)
                    scope=qs.get('scope',['active'])[0]
                    view=body.get('view',qs.get('view',['top'])[0])
                    return self.respond(200,console.reveal_run(run_id,scope=scope,view=view))
                match=re.fullmatch(r'/api/runs/([^/]+)/(meta|trash|restore|purge)',path)
                if match:
                    run_id=unquote(match[1]); action=match[2]
                    meta=body.get('meta',body) if action=='meta' else None
                    scope=parse_qs(parsed.query,keep_blank_values=True).get('scope',['active'])[0]
                    return self.respond(200,console.catalog_batch('set_meta' if action=='meta' else action,[run_id],meta,scope=scope))
                if path == '/api/estop/trigger':
                    console.trigger(); return self.respond(200, {'ok':True})
                if path == '/api/driver/stop':
                    console.stop_driver(); return self.respond(200, {'ok':True})
                if path in {'/api/estop/reset', '/api/confirm', '/api/driver/start', '/api/driver/gripper'} or path in {'/api/'+x for x in MOTION}:
                    if body.get('confirm') != 'YES': return self.respond(400, {'error':'confirm YES required'})
                if path == '/api/driver/start':
                    console.start_driver(body); return self.respond(202, {'ok':True})
                if path == '/api/driver/gripper':
                    console.driver_gripper(body); return self.respond(202, {'ok':True})
                if path == '/api/estop/reset': console.reset(); return self.respond(200, {'ok':True})
                if path == '/api/confirm': console.confirm(body.get('id')); return self.respond(200, {'ok':True})
                if path == '/api/cancel-confirm': console.cancel_confirmation(body.get('id')); return self.respond(200, {'ok':True})
                if path == '/api/stop-dynamic': console.stop_dynamic(); return self.respond(200, {'ok':True})
                action = path.removeprefix('/api/')
                if path != '/api/'+action or action not in {'preview','monitor',DUAL_PREVIEW,*MOTION,*DYNAMIC}:
                    return self.respond(404, {'error':'not found'})
                console.start(action, body)
                return self.respond(202, {'ok':True})
            except ValueError as exc: return self.respond(400, {'error':str(exc)})
            except FileNotFoundError as exc: return self.respond(404, {'error':str(exc)})
            except RuntimeError as exc: return self.respond(409, {'error':str(exc)})
            except OSError as exc: return self.respond(409, {'error':str(exc)})
            except Exception as exc: return self.respond(500, {'error':str(exc)})
    return ThreadingHTTPServer((host, port), Handler)


def main():
    parser = argparse.ArgumentParser(description='Loopback-only local operator console')
    parser.add_argument('--port', type=int, default=8789)
    parser.add_argument('--mock', action='store_true')
    args = parser.parse_args()
    if not 1 <= args.port <= 65535: parser.error('invalid port')
    console = Console(load_config(), mock=args.mock)
    server = make_server(console, args.port)
    print(f'Console: http://127.0.0.1:{server.server_port}/' + (' (MOCK)' if args.mock else ''), flush=True)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close()
