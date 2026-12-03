"""Local operator console. Mock mode never constructs camera or robot backends."""
import argparse
import dataclasses
import hmac
import json
import secrets
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from ..config import load_config
from ..safety import EstopLatch

OUTPUT_ROOT = Path('C:/Users/27642/Desktop/mujoco/outputs/tmp/real_nero_stage4')
MOTION = {'hover', 'grasp', 'go-ready'}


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

    def log(self, text):
        with self.lock:
            self.logs = (self.logs + str(text))[-50000:]
            for line in str(text).splitlines():
                if line.startswith('Phase '): self.phase = line

    def status(self):
        with self.lock:
            return {'task': self.task, 'phase': self.phase, 'estop_latched': self.estop.latched,
                    'preview': self.preview, 'monitor': self.monitor, 'history': list(self.history),
                    'preview_revision': self.preview_dir.name if self.preview_dir else None,
                    'logs': self.logs, 'pending': dict(self.pending) if self.pending else None,
                    'mock': self.mock}

    def trigger(self):
        # No task lock: interrupt an active worker or outstanding confirmation.
        with self.estop_lock:
            self.estop.trigger()
        with self.lock:
            if self.pending_event: self.pending_event.set()
        self.log('\n软急停已锁存；物理停止尚需现场确认。\n')

    def reset(self):
        with self.lock:
            if self.task: raise RuntimeError('任务运行中，禁止解除软急停')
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
            if action == 'preview':
                self.preview = self.preview_dir = None
            self.task = action
            self.phase = action
            threading.Thread(target=self._worker, args=(action, payload), daemon=True).start()

    def _worker(self, action, payload):
        original_out, original_err = sys.stdout, sys.stderr
        sys.stdout = _ThreadOutput(threading.get_ident(), original_out, self.log)
        sys.stderr = _ThreadOutput(threading.get_ident(), original_err, self.log)
        stamp = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
        entry = {'time': time.strftime('%Y-%m-%d %H:%M:%S'), 'id': stamp, 'action': action,
                 'result': 'error', 'closed_width_mm': None, 'max_tracking_error_rad': None, 'artifact_dir': None}
        try:
            self.log(f'\n[{stamp}] {action} 开始\n')
            if self.mock:
                result = self._mock_action(action, payload, stamp)
            else:
                result = self._real_action(action, payload, stamp)
            if isinstance(result, dict):
                entry['artifact_dir'] = result.get('run_dir') or result.get('artifact_dir')
                width = result.get('closed_gripper_width_m')
                if width is not None: entry['closed_width_mm'] = float(width)*1000
                errors = [float(v) for k, v in result.items() if k.endswith('max_err_rad') or k == 'max_tracking_error_rad' if v is not None]
                if errors: entry['max_tracking_error_rad'] = max(errors)
            entry['result'] = 'completed'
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
                self.phase = None

    def _real_action(self, action, payload, stamp):
        from ..static_grasp import preview_grasp, run_static_grasp, go_ready
        if action == 'preview':
            folder = self.output_root / ('day2_console_' + stamp)
            try:
                report = preview_grasp(self.cfg, folder)
            except Exception:
                if (folder/'plan.json').exists():
                    with self.lock:
                        self.preview = json.loads((folder/'plan.json').read_text(encoding='utf-8'))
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


def make_server(console, port=8789, host='127.0.0.1'):
    if host != '127.0.0.1': raise ValueError('only 127.0.0.1 is permitted')
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def respond(self, status, body, content_type='application/json; charset=utf-8'):
            data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers(); self.wfile.write(data)
        def host_ok(self):
            return self.headers.get('Host') == f'127.0.0.1:{self.server.server_port}'
        def do_GET(self):
            if not self.host_ok(): return self.respond(403, {'error':'invalid host'})
            path = urlsplit(self.path).path
            if path == '/':
                page = (Path(__file__).parent/'static'/'index.html').read_text(encoding='utf-8')
                return self.respond(200, page.replace('__TOKEN_JSON__', json.dumps(console.token)).encode('utf-8'), 'text/html; charset=utf-8')
            if path == '/api/status': return self.respond(200, console.status())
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
                path = urlsplit(self.path).path
                if path == '/api/estop/trigger':
                    console.trigger(); return self.respond(200, {'ok':True})
                if path in {'/api/estop/reset', '/api/confirm'} or path in {'/api/'+x for x in MOTION}:
                    if body.get('confirm') != 'YES': return self.respond(400, {'error':'confirm YES required'})
                if path == '/api/estop/reset': console.reset(); return self.respond(200, {'ok':True})
                if path == '/api/confirm': console.confirm(body.get('id')); return self.respond(200, {'ok':True})
                if path == '/api/cancel-confirm': console.cancel_confirmation(body.get('id')); return self.respond(200, {'ok':True})
                action = path.removeprefix('/api/')
                if path != '/api/'+action or action not in {'preview','monitor',*MOTION}:
                    return self.respond(404, {'error':'not found'})
                console.start(action, body)
                return self.respond(202, {'ok':True})
            except ValueError as exc: return self.respond(400, {'error':str(exc)})
            except RuntimeError as exc: return self.respond(409, {'error':str(exc)})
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
