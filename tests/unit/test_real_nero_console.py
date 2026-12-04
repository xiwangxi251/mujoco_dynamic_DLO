import dataclasses
import threading
import time
from pathlib import Path

import pytest
import requests

from panda_cable_grasp.real_nero.config import load_config
from panda_cable_grasp.real_nero.console.server import Console, make_server


@pytest.fixture
def console_server(tmp_path):
    console = Console(load_config(), mock=True, output_root=tmp_path)
    server = make_server(console, 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    yield console, base
    server.shutdown(); server.server_close(); thread.join(timeout=2)
    console._mock_dir.cleanup()


def headers(console, base):
    return {'Origin': base, 'X-Console-Token': console.token}


def post(console, base, path, data=None, extra=None):
    h = headers(console, base); h.update(extra or {})
    return requests.post(base+'/api/'+path, json=data or {}, headers=h, timeout=3)


def wait_for(console, predicate):
    end = time.monotonic()+5
    while time.monotonic()<end:
        state = console.status()
        if predicate(state): return state
        time.sleep(.01)
    pytest.fail(f'timed out: {console.status()}')


def test_authentication_and_loopback(console_server):
    console, base = console_server
    assert requests.get(base+'/',timeout=3).status_code == 200
    assert console.token in requests.get(base+'/',timeout=3).text
    for extra in ({'Host':'evil.example'}, {'Origin':'http://evil.example'},
                  {'Origin':'null'}, {'X-Console-Token':'wrong'}):
        assert post(console,base,'estop/trigger',extra=extra).status_code==403
    assert not console.estop.latched
    assert requests.get(base+'/',headers={'Host':'evil.example'},timeout=3).status_code==403
    with pytest.raises(ValueError): make_server(console, 0, host='0.0.0.0')


def test_confirmation_required_before_action(console_server):
    console, base = console_server
    console.estop.trigger()
    for route in ('hover','grasp','go-ready','estop/reset','confirm'):
        assert post(console,base,route).status_code == 400
    assert console.estop.latched and console.status()['task'] is None


def test_mock_workflow_status_and_history(console_server):
    console, base = console_server
    assert post(console,base,'preview').status_code==202
    state=wait_for(console,lambda s:s['task'] is None and bool(s['history']))
    assert state['preview']['executable'] is True
    assert requests.get(base+'/api/preview-image?v=1',timeout=3).status_code==200
    for route in ('grasp','go-ready'):
        assert post(console,base,route,{'confirm':'YES'}).status_code==202
        state=wait_for(console,lambda s:s['pending'] is not None)
        assert post(console,base,'confirm',{'confirm':'YES','id':state['pending']['id']}).status_code==200
        wait_for(console,lambda s:s['task'] is None)
    state=requests.get(base+'/api/status',timeout=3).json()
    assert [x['action'] for x in state['history']] == ['preview','grasp','go-ready']
    assert all(x['result']=='completed' for x in state['history'])
    assert state['history'][1]['closed_width_mm']==12
    assert state['history'][1]['max_tracking_error_rad']==.002


def test_serialization_and_estop_during_task(console_server, monkeypatch):
    console, base = console_server
    entered=threading.Event(); release=threading.Event()
    def blocked(action, payload, stamp):
        entered.set(); release.wait(3); return {}
    monkeypatch.setattr(console,'_mock_action',blocked)
    assert post(console,base,'monitor').status_code==202
    assert entered.wait(2)
    assert post(console,base,'preview').status_code==409
    assert post(console,base,'estop/reset',{'confirm':'YES'}).status_code==409
    assert post(console,base,'estop/trigger').status_code==200
    assert Path(console.cfg.estop_file).exists()
    release.set(); wait_for(console,lambda s:s['task'] is None)
    for route in ('hover','grasp','go-ready'):
        assert post(console,base,route,{'confirm':'YES'}).status_code==409
    assert post(console,base,'estop/reset',{'confirm':'YES'}).status_code==200
    assert not console.estop.latched


def test_estop_cancels_pending_confirmation(console_server):
    console, base = console_server
    assert post(console,base,'go-ready',{'confirm':'YES'}).status_code==202
    state=wait_for(console,lambda s:s['pending'] is not None)
    assert post(console,base,'estop/trigger').status_code==200
    wait_for(console,lambda s:s['task'] is None)
    assert post(console,base,'confirm',{'confirm':'YES','id':state['pending']['id']}).status_code==409
    assert console.status()['history'][-1]['result']=='error'


def test_confirm_callback_refusal_never_constructs_write_backend(monkeypatch, tmp_path):
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    cfg=dataclasses.replace(load_config(), estop_file=str(tmp_path/'stop'))
    state=dataclasses.replace(MockNeroBackend().state(), q_rad=cfg.ready_pose_q_rad, motion_status=0)
    calls=[]
    class Fake:
        def __init__(self, cfg, read_only): calls.append(read_only)
        def connect(self): pass
        def close(self): pass
    monkeypatch.setattr(sg,'RealNeroBackend',Fake)
    monkeypatch.setattr(sg,'read_initial',lambda _:dataclasses.replace(state,host_mono_ns=time.perf_counter_ns()))
    with pytest.raises(RuntimeError,match='did not confirm'):
        sg.go_ready(cfg,confirm_fn=lambda summary: False)
    assert calls == [True]


def test_grasp_callback_exception_never_constructs_write_backend(monkeypatch, tmp_path):
    import json
    from panda_cable_grasp.real_nero import static_grasp as sg
    from panda_cable_grasp.real_nero.robot import MockNeroBackend
    cfg=dataclasses.replace(load_config(), estop_file=str(tmp_path/'stop'))
    state=dataclasses.replace(MockNeroBackend().state(), q_rad=cfg.ready_pose_q_rad, motion_status=0)
    calls=[]
    class Fake:
        def __init__(self, cfg, read_only): calls.append(read_only)
        def connect(self): pass
        def close(self): pass
    monkeypatch.setattr(sg,'RealNeroBackend',Fake)
    monkeypatch.setattr(sg,'read_initial',lambda _:state)
    original_path=Path
    monkeypatch.setattr(sg,'Path',lambda p: tmp_path if str(p)=='C:/Users/27642/Desktop/mujoco/outputs/tmp/real_nero_stage4' else original_path(p))
    plan=tmp_path/'plan.json'
    wp={name:{'tcp_xyz_m':[-.3,.2,.1]} for name in ('pre_grasp','grasp','lift')}
    plan.write_text(json.dumps({'executable':True,'target':{'clamped_grasp_xyz_m':[-.3,.2,.01]},'waypoints':wp}))
    def refuse(_): raise RuntimeError('cancelled')
    with pytest.raises(RuntimeError,match='cancelled'):
        sg.run_static_grasp(cfg,plan,confirm_fn=refuse)
    assert calls == [True]


def test_mouse_confirm_and_failed_preview_visible(console_server, monkeypatch):
    from panda_cable_grasp.real_nero import static_grasp
    console, base = console_server
    html=requests.get(base+'/',timeout=3).text
    assert 'confirmAccept' in html and 'safeCheck' in html and 'prompt(' not in html
    assert 'id="dynVelocity" type="range" min="0.15" max="2.50" step="0.05" value="0.80"' in html
    assert 'id="dynLead" type="range" min="0.00" max="0.60" step="0.05" value="0.05"' in html
    assert 'dynAccelValue' in html and 'dynSpeedValue' in html and '高速档：请远离工作区并备好实体急停' in html
    def failed(cfg, folder):
        folder.mkdir(parents=True)
        (folder/'target_preview.jpg').write_bytes(b'jpeg test')
        raise ValueError('IK unreachable')
    monkeypatch.setattr(static_grasp,'preview_grasp',failed)
    console.mock=False
    assert post(console,base,'preview').status_code==202
    state=wait_for(console,lambda s:s['task'] is None and bool(s['history']))
    assert state['preview']['executable'] is False and 'IK unreachable' in state['preview']['planning_error'][0]
    assert requests.get(base+'/api/preview-image',timeout=3).content==b'jpeg test'
    assert post(console,base,'grasp',{'confirm':'YES'}).status_code==400


@pytest.mark.parametrize('action', ['track-preview','track-only','dynamic-grasp'])
def test_mock_dynamic_actions_and_soft_stop(console_server, action):
    console, base = console_server
    payload={'duration_s':.3,'max_vel_rad_s':.22}
    if action!='track-preview': payload['confirm']='YES'
    assert post(console,base,action,payload).status_code==202
    if action!='track-preview':
        state=wait_for(console,lambda s:s['pending'] is not None)
        assert post(console,base,'confirm',{'confirm':'YES','id':state['pending']['id']}).status_code==200
    wait_for(console,lambda s:s['dynamic_status'] is not None)
    assert requests.get(base+'/api/dynamic-image',timeout=3).status_code==200
    assert post(console,base,'stop-dynamic').status_code==200
    state=wait_for(console,lambda s:s['task'] is None)
    assert state['history'][-1]['result']=='stopped' and not state['estop_latched']


@pytest.mark.parametrize('action',['track-only','dynamic-grasp'])
def test_real_console_dynamic_routing_requires_confirmation(console_server, monkeypatch, action):
    from panda_cable_grasp.real_nero import dynamic_grasp
    console,base=console_server
    console.mock=False
    calls=[]
    def fake_run(cfg,out,**kwargs):
        calls.append((out,kwargs))
        kwargs['confirm_fn']('{"actual_target":"mock"}')
        return {'status':'completed','tx_frames':0}
    monkeypatch.setattr(dynamic_grasp,'run_dynamic_grasp',fake_run)
    assert post(console,base,action,{}).status_code==400
    assert post(console,base,action,{'confirm':'YES','max_vel_rad_s':2.51}).status_code==400
    assert post(console,base,action,{'confirm':'YES','lead_time_s':.61}).status_code==400
    assert post(console,base,action,{'confirm':'YES','max_vel_rad_s':2.50,'lead_time_s':.45,'speed_percent':88,'max_accel_rad_s2':4.,'duration_s':1.}).status_code==202
    state=wait_for(console,lambda s:s['pending'] is not None)
    assert calls[0][1]['track_only']==(action=='track-only')
    assert calls[0][1]['dyn_cfg'].max_vel_rad_s==2.50
    assert calls[0][1]['dyn_cfg'].lead_time_s==.45
    assert calls[0][1]['dyn_cfg'].speed_percent==88 and calls[0][1]['dyn_cfg'].max_accel_rad_s2==4.
    assert post(console,base,'confirm',{'confirm':'YES','id':state['pending']['id']}).status_code==200
    wait_for(console,lambda s:s['task'] is None)


def test_preview_routes_lead_time_without_hardware(console_server,monkeypatch):
    from panda_cable_grasp.real_nero import dynamic_grasp
    console,base=console_server; console.mock=False; calls=[]
    def fake_preview(cfg,folder,**kwargs):
        calls.append(kwargs)
        return {'status':'completed','tx_frames':0}
    monkeypatch.setattr(dynamic_grasp,'track_preview',fake_preview)
    assert post(console,base,'track-preview',{'lead_time_s':0.}).status_code==202
    wait_for(console,lambda s:s['task'] is None)
    assert calls[0]['lead_time_s']==0.
