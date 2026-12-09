import json
import threading
import time
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest

from panda_cable_grasp.real_nero.dashboard.server import Dashboard, Server


@pytest.fixture
def app(tmp_path):
    root = tmp_path / 'real_nero_stage2'
    root.mkdir()
    (root / 'receipt.json').write_text('{"result":"completed"}', encoding='utf8')
    d = Dashboard(SimpleNamespace(estop_file=str(tmp_path / 'estop')), 'mock', roots=(root,))
    d.sample()
    server = Server(('127.0.0.1', 0), d)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield d, f'http://127.0.0.1:{server.server_port}', root
    d.stop_event.set()
    server.shutdown()
    server.server_close()
    thread.join()


def get(base, path):
    with urlopen(base + path, timeout=3) as response:
        return response.status, response.read()


def post(base, path, payload=None):
    req = Request(base+path, data=json.dumps(payload or {}).encode(), headers={'Content-Type':'application/json'}, method='POST')
    with urlopen(req, timeout=3) as response:
        return json.load(response)


def test_state_and_frames(app):
    _, base, _ = app
    _, body = get(base, '/api/state')
    state = json.loads(body)
    assert state['mode'] == 'mock' and len(state['robot']['q_rad']) == 7
    assert len(state['robot']['q_deg']) == 7 and state['history']
    assert set(state['cameras']) == {'top', 'wrist'}
    for path in ('/api/frame/top/rgb.jpg', '/api/frame/wrist/depth.jpg'):
        status, data = get(base, path)
        assert status == 200 and cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) is not None


def test_estop_confirmation_and_origin(app):
    d, base, _ = app
    assert post(base, '/api/estop/trigger')['estop_latched']
    with pytest.raises(HTTPError) as exc:
        post(base, '/api/estop/reset', {'confirm':'yes'})
    assert exc.value.code == 400 and d.latch.latched
    req = Request(base+'/api/estop/reset', data=b'{"confirm":"YES"}', headers={'Origin':'http://evil.example'}, method='POST')
    with pytest.raises(HTTPError) as exc:
        urlopen(req)
    assert exc.value.code == 403 and d.latch.latched
    assert not post(base, '/api/estop/reset', {'confirm':'YES'})['estop_latched']


def test_artifacts_are_whitelisted(app, tmp_path):
    _, base, root = app
    items = json.loads(get(base, '/api/artifacts')[1])
    assert len(items) == 1 and items[0]['name'] == 'receipt.json'
    assert json.loads(get(base, '/api/artifact_file?path='+quote(str(root/'receipt.json')))[1])['result'] == 'completed'
    outside = tmp_path/'secret.json'
    outside.write_text('{}')
    for path in (str(outside), str(root/'..'/'secret.json'), 'receipt.json'):
        with pytest.raises(HTTPError) as exc:
            get(base, '/api/artifact_file?path='+quote(path))
        assert exc.value.code == 403


def test_live_always_read_only_and_no_command(monkeypatch, tmp_path):
    from panda_cable_grasp.real_nero import robot, cameras
    calls = []
    class Robot:
        def __init__(self, cfg, read_only): calls.append(('construct', read_only))
        def connect(self): calls.append(('connect',))
        def close(self): calls.append(('close',))
    class Rig:
        def __init__(self, *args): pass
        def start(self): calls.append(('rig_start',))
        def close(self): calls.append(('rig_close',))
    monkeypatch.setattr(robot, 'RealNeroBackend', Robot)
    monkeypatch.setattr(cameras, 'TopD436Camera', lambda *a: object())
    monkeypatch.setattr(cameras, 'create_wrist_camera', lambda *a: object())
    monkeypatch.setattr(cameras, 'DualCameraRig', Rig)
    d = Dashboard(SimpleNamespace(estop_file=str(tmp_path/'estop'), read_only=False), 'live')
    d.acquire()
    assert d.connected and calls[0] == ('construct', True)
    d.release()
    assert not d.connected and calls == [('construct', True), ('connect',), ('rig_start',), ('rig_close',), ('close',)]


def test_replay_does_not_acquire(app, tmp_path):
    d = Dashboard(SimpleNamespace(estop_file=str(tmp_path/'estop')), 'replay-only')
    d.sample()
    assert d.state()['robot'] is None
    with pytest.raises(ValueError): d.acquire()
    assert d.jpeg('top', 'rgb') is None
