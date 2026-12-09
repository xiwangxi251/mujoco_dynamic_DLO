"""Local-only dashboard. No robot command or CAN transmit path is exposed."""
import argparse
from collections import deque
import dataclasses
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import signal
import threading
import time
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from ..config import load_config
from ..safety import EstopLatch

WORKSPACE = Path(__file__).resolve().parents[6]
ARTIFACT_ROOTS = tuple(WORKSPACE / 'outputs' / 'tmp' / ('real_nero_stage' + name)
                       for name in ('2', '3', '3_offline', '4'))
INDEX = Path(__file__).parent / 'static' / 'index.html'


def center_depth(depth):
    h, w = depth.shape[:2]
    area = depth[max(0, h//2-10):h//2+10, max(0, w//2-10):w//2+10]
    valid = area[np.isfinite(area) & (area > 0)]
    return float(np.median(valid)) if valid.size else None


def resolve_artifact(value, roots=ARTIFACT_ROOTS):
    # Resolve symlinks and reject both relative paths and directories.
    path = Path(value)
    if not path.is_absolute():
        raise ValueError('absolute path required')
    path = path.resolve()
    if not any(path.is_relative_to(root.resolve()) for root in roots):
        raise ValueError('outside artifact whitelist')
    if path.suffix.lower() not in ('.json', '.jpg', '.jpeg', '.png') or not path.is_file():
        raise ValueError('unsupported or missing artifact')
    return path


class Dashboard:
    def __init__(self, cfg, mode, allow_usb2_fallback=False, roots=ARTIFACT_ROOTS):
        self.cfg, self.mode, self.allow = cfg, mode, allow_usb2_fallback
        self.roots = roots
        self.latch = EstopLatch(cfg.estop_file)
        self.lock = threading.RLock()
        self.estop_lock = threading.Lock()
        self.robot = self.rig = None
        self.connected = False
        self.error = None
        self.history = deque(maxlen=150)
        self.frames = {}
        self.stop_event = threading.Event()
        self.worker = None

    def acquire(self):
        if self.mode != 'live':
            raise ValueError('hardware available only in live mode')
        with self.lock:
            if self.connected:
                return
            if self.robot is not None or self.rig is not None:
                raise RuntimeError('previous hardware release failed; restart only after resolving it')
            from ..robot import RealNeroBackend
            from ..cameras import TopD436Camera, create_wrist_camera, DualCameraRig
            # This is the sole backend construction path, always read-only.
            self.robot = RealNeroBackend(self.cfg, read_only=True)
            try:
                self.robot.connect()
                self.rig = DualCameraRig(TopD436Camera(self.cfg, self.allow), create_wrist_camera(self.cfg, self.allow))
                self.rig.start()
                self.connected = True
                self.error = None
            except Exception as exc:
                self.error = str(exc)
                try:
                    self._release_locked()
                except Exception as cleanup:
                    self.error += '; release: ' + str(cleanup)
                raise

    def _release_locked(self):
        self.connected = False
        self.frames.clear()
        failures = []
        for name in ('rig', 'robot'):
            obj = getattr(self, name)
            if obj is not None:
                try:
                    obj.close()
                    setattr(self, name, None)
                except Exception as exc:
                    failures.append(name + ': ' + str(exc))
        if failures:
            self.error = '; '.join(failures)
            raise RuntimeError(self.error)

    def release(self):
        if self.mode != 'live':
            raise ValueError('hardware available only in live mode')
        with self.lock:
            self._release_locked()

    def start(self):
        if self.mode == 'live':
            try:
                self.acquire()
            except Exception:
                pass  # Serve an actionable error and allow an explicit retry.
        self.worker = threading.Thread(target=self._run, daemon=True)
        self.worker.start()

    def close(self):
        self.stop_event.set()
        if self.worker:
            self.worker.join()
        if self.mode == 'live':
            with self.lock:
                self._release_locked()

    def _run(self):
        while not self.stop_event.wait(1/15):
            try:
                self.sample()
            except Exception as exc:
                with self.lock:
                    self.error = str(exc)

    def sample(self):
        with self.lock:
            robot, cams, skew = None, {}, None
            if self.mode == 'mock':
                t = time.monotonic()
                q = [0.4*math.sin(t*.45+i*.4) for i in range(7)]
                robot = dict(q_rad=q, tcp_pose_m_rad=[.35,.02,.3,0.,0.,0.],
                             flange_pose_m_rad=[.35,.02,.28,0.,0.,0.], tcp_pose_source='mock',
                             gripper_width_m=.04+.02*math.sin(t), ctrl_mode='MOCK', arm_status='MOCK',
                             motion_status=0, comm_errors=[False]*7, limit_errors=[False]*7, feedback_hz=15.)
                for i, name in enumerate(('top', 'wrist')):
                    image = np.zeros((360, 480, 3), np.uint8)
                    image[:] = (35+25*i, 40, 35)
                    cv2.circle(image, (int(240+90*math.sin(t+i)),180), 65, (110,200,240), -1)
                    cv2.putText(image, 'MOCK '+name, (18,35), cv2.FONT_HERSHEY_SIMPLEX, .8, (255,255,255), 2)
                    depth = np.full((360,480), 450+80*math.sin(t+i), np.float32)
                    self.frames[name] = (image, depth)
                    cams[name] = dict(fps=15., resolution=[480,360], usb_type='mock', center_depth_mm=center_depth(depth), seq_gaps=0, timeout=False)
                skew = 0.
            elif self.connected:
                state = self.robot.state()
                if state is not None and 0 <= (time.perf_counter_ns()-state.host_mono_ns)/1e9 <= self.cfg.feedback_timeout_s:
                    robot = dataclasses.asdict(state)
                stats = self.rig.stats()
                with self.rig.lock:
                    frames = dict(self.rig.frames)
                # Never display a timed-out frame as current.
                for name in ('top','wrist'):
                    f = frames.get(name)
                    info = dict(stats.get(name, {}))
                    if f is not None and not info.get('timeout', True):
                        self.frames[name] = (f.bgr.copy(), f.depth_mm.copy())
                        info.update(resolution=[int(f.bgr.shape[1]),int(f.bgr.shape[0])], usb_type=f.usb_type, center_depth_mm=center_depth(f.depth_mm))
                    else:
                        self.frames.pop(name, None)
                    cams[name] = info
                if len(frames)==2 and all(not cams[n].get('timeout', True) for n in ('top','wrist')):
                    skew = abs(frames['top'].host_mono_ns-frames['wrist'].host_mono_ns)/1e6
            if robot:
                robot['q_deg'] = [math.degrees(q) for q in robot['q_rad']]
                robot['gripper_width_mm'] = robot['gripper_width_m']*1000
            self.current = dict(mode=self.mode, hardware_connected=self.connected, error=self.error,
                                estop_latched=self.latch.latched, robot=robot, cameras=cams, skew_ms=skew)
            if robot or skew is not None:
                self.history.append(dict(time=time.time(), q_deg=robot['q_deg'] if robot else None,
                                         gripper_width_mm=robot['gripper_width_mm'] if robot else None, skew_ms=skew))

    def state(self):
        with self.lock:
            current = dict(getattr(self, 'current', dict(mode=self.mode, hardware_connected=self.connected,
                           error=self.error, robot=None, cameras={}, skew_ms=None)))
            current.update(estop_latched=self.latch.latched, hardware_connected=self.connected, error=self.error,
                           history=list(self.history))
            return current

    def jpeg(self, camera, kind):
        with self.lock:
            frame = self.frames.get(camera)
            if frame is None:
                return None
            image, depth = frame
            if kind == 'depth':
                valid = np.where(np.isfinite(depth) & (depth > 0), depth, 0)
                colored = cv2.applyColorMap(np.clip(valid/2000*255,0,255).astype(np.uint8), cv2.COLORMAP_TURBO)
                colored[valid == 0] = 0
                d = center_depth(depth)
                cv2.putText(colored, 'center 20x20: '+(f'{d:.0f} mm' if d is not None else 'N/A'), (12,30), cv2.FONT_HERSHEY_SIMPLEX, .6, (255,255,255), 2)
                image = colored
            ok, encoded = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return encoded.tobytes() if ok else None

    def artifacts(self):
        entries = []
        for root in self.roots:
            if not root.is_dir():
                continue
            for path in root.rglob('*'):
                try:
                    resolved = resolve_artifact(str(path), self.roots)
                    entries.append(dict(path=str(resolved), stage=root.name, name=path.name))
                except (ValueError, OSError):
                    continue
        return sorted(entries, key=lambda x:x['path'], reverse=True)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, address, dashboard):
        if address[0] != '127.0.0.1':
            raise ValueError('loopback only')
        self.dashboard = dashboard
        super().__init__(address, Handler)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_bytes(self, status, data, mime):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(data)

    def json(self, status, value):
        self.send_bytes(status, json.dumps(value, ensure_ascii=False, allow_nan=False).encode(), 'application/json; charset=utf-8')

    def do_GET(self):
        if self.headers.get('Host', '') != f'127.0.0.1:{self.server.server_port}':
            return self.json(403, {'error':'local host required'})
        url = urlsplit(self.path)
        parts = url.path.strip('/').split('/')
        d = self.server.dashboard
        try:
            if url.path == '/':
                return self.send_bytes(200, INDEX.read_bytes(), 'text/html; charset=utf-8')
            if url.path == '/api/state':
                return self.json(200, d.state())
            if url.path == '/api/artifacts':
                return self.json(200, d.artifacts())
            if url.path == '/api/artifact_file':
                value = parse_qs(url.query).get('path', [''])[0]
                p = resolve_artifact(value, d.roots)
                return self.send_bytes(200, p.read_bytes(), 'application/json; charset=utf-8' if p.suffix.lower()=='.json' else 'image/jpeg' if p.suffix.lower() in ('.jpg','.jpeg') else 'image/png')
            if len(parts)==4 and parts[:2]==['api','frame'] and parts[2] in ('top','wrist') and parts[3] in ('rgb.jpg','depth.jpg'):
                data = d.jpeg(parts[2], parts[3][:-4])
                return self.send_bytes(200, data, 'image/jpeg') if data else self.json(503, {'error':'frame unavailable'})
            if len(parts)==3 and parts[0]=='stream' and parts[1] in ('top','wrist') and parts[2] in ('rgb','depth'):
                self.send_response(200)
                self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
                self.send_header('Cache-Control','no-store')
                self.end_headers()
                while not d.stop_event.is_set():
                    data = d.jpeg(parts[1], parts[2])
                    if data:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+str(len(data)).encode()+b'\r\n\r\n'+data+b'\r\n')
                    time.sleep(1/15)
                return
            self.json(404, {'error':'not found'})
        except (BrokenPipeError, ConnectionResetError):
            return
        except (ValueError, OSError):
            self.json(403, {'error':'artifact unavailable or forbidden'})

    def do_POST(self):
        # Defend local endpoints against cross-origin browser requests and DNS rebinding.
        host = self.headers.get('Host','')
        origin = self.headers.get('Origin')
        expected = f'127.0.0.1:{self.server.server_port}'
        if host != expected or (origin and origin != 'http://'+expected):
            return self.json(403, {'error':'local origin required'})
        try:
            length = int(self.headers.get('Content-Length','0'))
            if length < 0 or length > 4096: raise ValueError('invalid body')
            data = json.loads(self.rfile.read(length)) if length else {}
            d = self.server.dashboard
            if self.path == '/api/estop/trigger':
                with d.estop_lock:
                    d.latch.trigger()
            elif self.path == '/api/estop/reset':
                if not isinstance(data,dict) or data.get('confirm') != 'YES':
                    return self.json(400, {'error':'confirmation YES required'})
                with d.estop_lock:
                    d.latch.reset()
            elif self.path == '/api/hardware/release':
                d.release()
            elif self.path == '/api/hardware/acquire':
                d.acquire()
            else:
                return self.json(404, {'error':'not found'})
            self.json(200, {'ok':True, 'estop_latched':d.latch.latched})
        except (ValueError, json.JSONDecodeError) as exc:
            self.json(400, {'error':str(exc)})
        except Exception as exc:
            self.json(500, {'error':str(exc)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('mock','replay-only','live'), default='replay-only')
    parser.add_argument('--port', type=int, default=8788)
    parser.add_argument('--config')
    parser.add_argument('--allow-usb2-fallback', action='store_true')
    args = parser.parse_args()
    cfg = load_config(args.config)
    d = Dashboard(cfg, args.mode, args.allow_usb2_fallback)
    server = Server(('127.0.0.1', args.port), d)
    if hasattr(signal, 'SIGBREAK'):
        def interrupt(_signum, _frame):
            raise KeyboardInterrupt
        signal.signal(signal.SIGBREAK, interrupt)
    try:
        d.start()
        print(f'http://127.0.0.1:{server.server_port}/ ({args.mode})', flush=True)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        d.close()
