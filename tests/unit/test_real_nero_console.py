import dataclasses
import json
import os
import shutil
import subprocess
import io
import zipfile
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
    assert "media-src 'self'" in requests.get(base+'/',timeout=3).headers['Content-Security-Policy']
    with pytest.raises(ValueError): make_server(console, 0, host='0.0.0.0')


def test_workbench_exposes_modes_resizers_and_global_safety(console_server):
    console,base=console_server
    page=requests.get(base+'/',timeout=3).text
    assert console.token in page
    for mode in ('dynamic','static','cameras','library'):
        assert f'data-mode="{mode}"' in page
    for identifier in ('controlResize','drawerResize','toggleDrawer','ready','dynamicStop','stop','runsPane','replayVideo'):
        assert f'id="{identifier}"' in page
    assert "localStorage.setItem" in page and 'padding:10px 12px 28px' in page


def test_session_history_and_friendly_error_ui(console_server):
    _,base=console_server
    page=requests.get(base+'/',timeout=3).text
    for item in ('复制编号','回放','复制排错信息','展开技术详情','formatFriendlyError',
                 'errorClose','errorRun','historyRun','user-select:text',"execCommand('copy')"):
        assert item in page


def test_friendly_error_parser_and_inline_javascript(tmp_path):
    import shutil
    import subprocess
    node=shutil.which('node')
    if not node: pytest.skip('Node.js unavailable')
    html=(Path(__file__).resolve().parents[2]/'src/panda_cable_grasp/real_nero/console/static/index.html').read_text(encoding='utf-8')
    script=html.split('<script>',1)[1].split('</script>',1)[0].replace('__TOKEN_JSON__','"test-token"')
    js=tmp_path/'console.js'; js.write_text(script,encoding='utf-8')
    subprocess.run([node,'--check',str(js)],check=True,capture_output=True,text=True)
    parser=script[script.index('function formatFriendlyError('):script.index('async function copyText(')]
    checks=r'''
const assert=require('assert');
const cases=[
 ['estop latched','软急停已锁存'], ['软急停','软急停已锁存'],
 ['fresh stationary joint feedback required: max_joint_delta=0.012','机械臂未完全静止或反馈未刷新'],
 ['physical joint limit violated: joint=7, q_rad=1.72','关节接近或超出配置限位'],
 ['joint margin: joint=2, q_rad=-0.4','关节接近或超出配置限位'],
 ['trajectory FK outside workspace','目标或轨迹超出工作区范围'],
 ['track-only below hover height','悬停追踪高度过低触发保护'],
 ['dynamic grasp tracking timed out','追踪超时（未在时限内满足下抓条件）'],
 ['CAN control required','机械臂未处于可接管模式'], ['Ethernet handoff','机械臂未处于可接管模式'],
 ['D436 not found','相机连接或取流异常'], ['D405 not found','相机连接或取流异常'],
 ['unknown issue','任务执行异常']];
for (const [error,title] of cases) assert.strictEqual(formatFriendlyError(error,'',{}).title,title);
assert.match(formatFriendlyError(cases[2][0],'',{}).detail,/0\.012/);
assert.match(formatFriendlyError(cases[3][0],'',{}).detail,/7.*1\.72/);
assert.strictEqual(formatFriendlyError('unknown issue','trace',{}).raw,'unknown issue\n\ntrace');
'''
    parser_file=tmp_path/'parser.js'; parser_file.write_text(parser+checks,encoding='utf-8')
    subprocess.run([node,str(parser_file)],check=True,capture_output=True,text=True)


def test_mock_dual_camera_preview_is_read_only_and_stops(console_server,monkeypatch):
    from panda_cable_grasp.real_nero import cameras,robot
    console,base=console_server
    def forbidden(*args,**kwargs): pytest.fail('mock preview must not construct hardware')
    monkeypatch.setattr(cameras,'TopD436Camera',forbidden)
    monkeypatch.setattr(cameras,'create_wrist_camera',forbidden)
    monkeypatch.setattr(robot,'RealNeroBackend',forbidden)
    console.dynamic_status={'detected':True,'speed_m_s':99.}
    assert post(console,base,'dual-camera-preview').status_code==202
    state=wait_for(console,lambda s:all(s['dual_camera_status'][k]['active'] for k in ('top','wrist')))
    assert state['pending'] is None and state['task']=='dual-camera-preview' and state['dynamic_status'] is None
    assert state['dual_camera_status']['top']['center_depth_mm']==pytest.approx(350.)
    assert state['dual_camera_status']['wrist']['center_depth_mm']==pytest.approx(180.)
    for route in ('dynamic-image','wrist-image'):
        response=requests.get(base+'/api/'+route,timeout=3)
        assert response.status_code==200 and response.headers['Content-Type']=='image/jpeg' and response.content[:2]==b'\xff\xd8'
    assert post(console,base,'track-preview',{'duration_s':1}).status_code==409
    assert post(console,base,'stop-dynamic').status_code==200
    state=wait_for(console,lambda s:s['task'] is None)
    assert all(not state['dual_camera_status'][k]['active'] for k in ('top','wrist'))
    assert requests.get(base+'/api/wrist-image',timeout=3).status_code==404
    assert state['history'][-1]['result']=='stopped' and not console.output_root.exists()


@pytest.mark.parametrize('action',['track-only','track-preview'])
def test_mock_dynamic_wrist_fusion(console_server,monkeypatch,action):
    from panda_cable_grasp.real_nero import cameras,robot
    console,base=console_server
    def forbidden(*args,**kwargs): pytest.fail('mock fusion must not construct hardware')
    monkeypatch.setattr(cameras,'TopD436Camera',forbidden)
    monkeypatch.setattr(cameras,'create_wrist_camera',forbidden)
    monkeypatch.setattr(robot,'RealNeroBackend',forbidden)
    assert post(console,base,action,{'confirm':'YES','duration_s':2,'use_wrist_fusion':True}).status_code==202
    if action=='track-only':
        state=wait_for(console,lambda s:s['pending'] is not None)
        assert post(console,base,'confirm',{'confirm':'YES','id':state['pending']['id']}).status_code==200
    state=wait_for(console,lambda s:s['wrist_frame_available'] and s['dynamic_status'] is not None)
    assert state['wrist_calibration_reviewed'] and state['wrist_fusion_active']
    if action=='track-preview': assert state['pending'] is None
    assert state['dynamic_status']['detection_source']=='union'
    assert requests.get(base+'/api/wrist-image',timeout=3).status_code==200
    assert requests.get(base+'/api/dynamic-image',timeout=3).status_code==200
    assert post(console,base,'stop-dynamic').status_code==200
    state=wait_for(console,lambda s:s['task'] is None)
    folder=Path(state['history'][-1]['artifact_dir'])
    assert (folder/'wrist_rgb.mp4').is_file()


def test_dual_preview_real_path_uses_injected_rig_and_closes(console_server,monkeypatch):
    import numpy as np
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero import cameras,robot
    console,base=console_server; console.mock=False; events=[]
    monkeypatch.setattr(robot,'RealNeroBackend',lambda *args,**kwargs:pytest.fail('robot must not be constructed'))
    monkeypatch.setattr(cameras,'TopD436Camera',lambda cfg:'fake_top')
    monkeypatch.setattr(cameras,'create_wrist_camera',lambda cfg:'fake_wrist')
    class Rig:
        def __init__(self,top,wrist):
            assert (top,wrist)==('fake_top','fake_wrist'); self.lock=threading.Lock()
            def frame(depth,usb): return SimpleNamespace(bgr=np.zeros((480,640,3),np.uint8),
                depth_mm=np.full((480,640),depth,np.float32),usb_type=usb,frame_seq=1)
            self.frames={'top':frame(300.,'3.2'),'wrist':frame(150.,'3.2')}
        def start(self): events.append('start')
        def stats(self): return {n:{'fps':30.,'timeout':False,'error':None} for n in ('top','wrist')}
        def close(self): events.append('close')
    monkeypatch.setattr(cameras,'DualCameraRig',Rig)
    assert post(console,base,'dual-camera-preview').status_code==202
    state=wait_for(console,lambda s:all(s['dual_camera_status'][n]['active'] for n in ('top','wrist')))
    assert state['dual_camera_status']['wrist']['center_depth_mm']==pytest.approx(150.)
    assert state['dual_camera_status']['top']['fps']==30.
    assert post(console,base,'stop-dynamic').status_code==200
    wait_for(console,lambda s:s['task'] is None)
    assert events==['start','close']


def test_history_runs_and_range_requests(console_server, tmp_path):
    console,base=console_server; console.output_root=tmp_path
    for name in ('dyn_old','dyn_new','dyn_missing'):
        folder=tmp_path/name; folder.mkdir(); (folder/'top_rgb.mp4').write_bytes(b'original')
        (folder/'top_rgb_web.mp4').write_bytes(b'0123456789')
    (tmp_path/'dyn_new'/'result.json').write_text(json.dumps({'status':'completed','track_only':True,
        'max_tracking_error_rad':.02,'closed_gripper_width_m':.01,'final_gripper_width_m':.02}),encoding='utf-8')
    (tmp_path/'dyn_missing'/'result.json').write_text('{bad',encoding='utf-8')
    os.utime(tmp_path/'dyn_new'/'top_rgb.mp4',(2000000000,2000000000))
    rows=requests.get(base+'/api/runs',timeout=3).json()['runs']
    assert len(rows)==3 and rows[0]['run_id']=='dyn_new' and rows[0]['action']=='track-only'
    assert rows[0]['status']=='completed' and rows[0]['closed_gripper_width_m']==.01
    assert next(row for row in rows if row['run_id']=='dyn_missing')['status']=='未知'
    url=base+'/api/runs/dyn_new/video'
    full=requests.get(url,timeout=3)
    assert full.status_code==200 and full.headers['Accept-Ranges']=='bytes' and full.content==b'0123456789'
    for header,expected,content in [('bytes=2-5','bytes 2-5/10',b'2345'),('bytes=7-','bytes 7-9/10',b'789'),('bytes=-3','bytes 7-9/10',b'789')]:
        response=requests.get(url,headers={'Range':header},timeout=3)
        assert response.status_code==206 and response.headers['Content-Range']==expected
        assert int(response.headers['Content-Length'])==len(content) and response.content==content
    response=requests.get(url,headers={'Range':'bytes=20-30'},timeout=3)
    assert response.status_code==416 and response.headers['Content-Range']=='bytes */10'
    for name in ('..%2fsecret','%2e%2e%5csecret','dyn_.._escape','%2fetc'):
        assert requests.get(base+'/api/runs/'+name+'/video',timeout=3).status_code in (400,403,404)
    assert requests.get(url,headers={'Host':'evil.example'},timeout=3).status_code==403


def test_wrist_video_catalog_range_and_export(console_server,tmp_path):
    import zipfile
    console,base=console_server; console.output_root=tmp_path
    folder=make_recording(tmp_path,'dyn_dual')
    (folder/'wrist_rgb.mp4').write_bytes(b'wrist original')
    (folder/'wrist_rgb_web.mp4').write_bytes(b'0123456789')
    runs=requests.get(base+'/api/runs',timeout=3).json()['runs']
    assert runs[0]['has_wrist_video'] is True
    url=base+'/api/runs/dyn_dual/video?view=wrist'
    response=requests.get(url,headers={'Range':'bytes=2-5'},timeout=3)
    assert response.status_code==206 and response.headers['Content-Range']=='bytes 2-5/10' and response.content==b'2345'
    assert requests.get(base+'/api/runs/dyn_dual/video?view=other',timeout=3).status_code==400
    result=post(console,base,'runs/export',{'run_ids':['dyn_dual']}).json()
    archive_bytes=requests.get(base+result['download_url'],timeout=3).content
    import io
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        assert archive.read('dyn_dual/wrist_rgb.mp4')==b'wrist original'
        assert 'dyn_dual/wrist_rgb_web.mp4' not in archive.namelist()


def test_wrist_transcode_corrects_recorded_frame_rate(console_server,tmp_path):
    import cv2
    import numpy as np
    console,base=console_server; console.output_root=tmp_path
    folder=tmp_path/'dyn_timing'; folder.mkdir()
    source=folder/'wrist_rgb.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),30.,(64,48))
    assert writer.isOpened()
    for i in range(30): writer.write(np.full((48,64,3),i,np.uint8))
    writer.release(); original=source.read_bytes()
    (folder/'result.json').write_text(json.dumps({'wrist_video_actual_fps':15.}),encoding='utf-8')
    response=requests.get(base+'/api/runs/dyn_timing/video?view=wrist',timeout=30)
    assert response.status_code==200 and source.read_bytes()==original
    probe=shutil.which('ffprobe')
    if probe:
        cmd=[probe,'-v','error','-show_entries','format=duration','-of','json',str(folder/'wrist_rgb_web.mp4')]
        duration=float(json.loads(subprocess.check_output(cmd))['format']['duration'])
        assert duration==pytest.approx(2.,abs=.15)


def test_browser_video_transcodes_without_touching_original(console_server,tmp_path):
    import cv2
    import numpy as np
    console,base=console_server; console.output_root=tmp_path
    folder=tmp_path/'dyn_sample'; folder.mkdir(); source=folder/'top_rgb.mp4'
    writer=cv2.VideoWriter(str(source),cv2.VideoWriter_fourcc(*'mp4v'),10.,(64,48))
    assert writer.isOpened()
    for frame in range(12): writer.write(np.full((48,64,3),frame*15,np.uint8))
    writer.release(); original=source.read_bytes()
    response=requests.get(base+'/api/runs/dyn_sample/video',headers={'Range':'bytes=0-31'},timeout=30)
    assert response.status_code==206 and response.headers['Content-Range'].startswith('bytes 0-31/')
    web=folder/'top_rgb_web.mp4'; assert web.exists() and source.read_bytes()==original
    capture=cv2.VideoCapture(str(web)); ok,image=capture.read(); capture.release()
    assert ok and image.shape[:2]==(48,64)
    ffprobe=shutil.which('ffprobe')
    if ffprobe:
        probe=subprocess.run([ffprobe,'-v','error','-select_streams','v:0','-show_entries',
            'stream=codec_name,codec_tag_string,has_b_frames','-of','json',str(web)],capture_output=True,text=True,check=True)
        stream=json.loads(probe.stdout)['streams'][0]
        assert stream['codec_name']=='h264' and stream['codec_tag_string']=='avc1' and stream['has_b_frames']==0


def test_video_missing_ffmpeg_returns_json(console_server,tmp_path,monkeypatch):
    from panda_cable_grasp.real_nero.console import server
    console,base=console_server; console.output_root=tmp_path
    folder=tmp_path/'dyn_no_ffmpeg'; folder.mkdir(); (folder/'top_rgb.mp4').write_bytes(b'not h264')
    monkeypatch.setattr(server,'_is_h264',lambda _:False)
    monkeypatch.setattr(server,'_ffmpeg_path',lambda:None)
    response=requests.get(base+'/api/runs/dyn_no_ffmpeg/video',timeout=3)
    assert response.status_code==503 and 'ffmpeg' in response.json()['error']


def make_recording(root,run_id):
    folder=root/run_id; folder.mkdir(parents=True)
    (folder/'top_rgb.mp4').write_bytes(b'original video')
    (folder/'top_rgb_web.mp4').write_bytes(b'browser copy')
    (folder/'result.json').write_text('{"status":"completed","track_only":true}',encoding='utf-8')
    (folder/'trajectory.jsonl').write_text('{"phase":"TRACK"}\n',encoding='utf-8')
    return folder


def test_catalog_metadata_persists_and_counts(console_server,tmp_path):
    console,base=console_server; console.output_root=tmp_path
    folder=make_recording(tmp_path,'dyn_a'); before={p.name:p.read_bytes() for p in folder.iterdir()}
    meta={'category':'精选/论文','tags':['自主机械蛇','贴边蹲守'],'starred':True,'note':'保留抓点'}
    assert post(console,base,'runs/dyn_a/meta',meta).status_code==200
    restarted=Console(load_config(),mock=False,output_root=tmp_path)
    data=restarted.catalog_list('active'); row=data['runs'][0]
    assert all(row[k]==v for k,v in meta.items())
    assert data['counts']['starred']==1 and data['counts']['categories']['精选/论文']==1
    assert row['size_mb']>=0 and '精选/论文' in data['categories']
    assert {p.name:p.read_bytes() for p in folder.iterdir()}==before
    assert post(console,base,'runs/dyn_a/meta',{'category':'自定义'}).status_code==200
    assert restarted.catalog_list('active')['runs'][0]['tags']==meta['tags']


def test_catalog_batch_trash_restore_purge_and_running_guard(console_server,tmp_path):
    console,base=console_server; console.output_root=tmp_path
    a=make_recording(tmp_path,'dyn_a'); b=make_recording(tmp_path,'dyn_b')
    assert post(console,base,'runs/dyn_a/meta',{'tags':['旧标签']}).status_code==200
    batch={'action':'set_meta','run_ids':['dyn_a','dyn_b'],'meta':{'category':'失败分析','tags':['新标签'],'starred':True}}
    assert post(console,base,'runs/batch',batch).status_code==200
    runs=requests.get(base+'/api/runs',timeout=3).json()['runs']; by_id={r['run_id']:r for r in runs}
    assert by_id['dyn_a']['tags']==['旧标签','新标签'] and by_id['dyn_b']['starred'] is True
    with console.lock: console.task='dynamic-grasp'; console.active_run_id='dyn_a'
    assert post(console,base,'runs/batch',{'action':'trash','run_ids':['dyn_b','dyn_a']}).status_code==409
    assert a.exists() and b.exists()
    with console.lock: console.task=None; console.active_run_id=None
    assert post(console,base,'runs/batch',{'action':'trash','run_ids':['dyn_a','dyn_b']}).status_code==200
    assert not a.exists() and not b.exists()
    listed=requests.get(base+'/api/runs?scope=trash',timeout=3).json()
    assert len(listed['runs'])==2 and listed['counts']['trash']==2
    assert post(console,base,'runs/dyn_a/meta?scope=trash',{'note':'回收站复核'}).status_code==200
    assert requests.get(base+'/api/runs/dyn_a/video?scope=trash',headers={'Range':'bytes=0-3'},timeout=3).content==b'brow'
    assert post(console,base,'runs/dyn_a/restore').status_code==200 and a.exists()
    assert post(console,base,'runs/dyn_a/purge').status_code==404 and a.exists()
    (tmp_path/'_trash'/'dyn_b'/'top_rgb.mp4').unlink()
    assert requests.get(base+'/api/runs?scope=trash',timeout=3).json()['runs'][0]['has_video'] is False
    assert post(console,base,'runs/batch',{'action':'purge','run_ids':['dyn_b']}).status_code==200
    assert not (tmp_path/'_trash'/'dyn_b').exists() and a.exists()
    restored=requests.get(base+'/api/runs',timeout=3).json()['runs'][0]
    assert restored['category']=='失败分析' and restored['note']=='回收站复核'


def test_export_preserves_originals_and_downloads_zip(console_server,tmp_path):
    console,base=console_server; console.output_root=tmp_path
    a=make_recording(tmp_path,'dyn_a'); make_recording(tmp_path,'dyn_b')
    assert post(console,base,'runs/dyn_a/meta',{'category':'精选/论文','note':'保留'}).status_code==200
    response=post(console,base,'runs/export',{'run_ids':['dyn_a','dyn_b']})
    assert response.status_code==200
    download=requests.get(base+response.json()['download_url'],timeout=3)
    assert download.status_code==200 and download.headers['Content-Type']=='application/zip'
    with zipfile.ZipFile(io.BytesIO(download.content)) as archive:
        assert set(archive.namelist())=={'catalog_summary.json',*[f'{r}/{n}' for r in ('dyn_a','dyn_b') for n in ('top_rgb.mp4','result.json','trajectory.jsonl')]}
        assert archive.read('dyn_a/top_rgb.mp4')==a.joinpath('top_rgb.mp4').read_bytes()
        assert json.loads(archive.read('catalog_summary.json'))[0]['note']=='保留'
    a.joinpath('trajectory.jsonl').unlink()
    response=post(console,base,'runs/export',{'run_ids':['dyn_a']})
    assert response.status_code==409 and 'trajectory.jsonl' in response.json()['error']
    assert requests.get(base+'/api/exports/..%2fsecret.zip',timeout=3).status_code in (400,403,404)


def test_catalog_rejects_unauthorized_and_invalid_ids(console_server,tmp_path):
    console,base=console_server; console.output_root=tmp_path; folder=make_recording(tmp_path,'dyn_safe')
    for extra in ({'Host':'evil.example'},{'Origin':'http://evil.example'},{'X-Console-Token':'wrong'}):
        assert post(console,base,'runs/dyn_safe/trash',extra=extra).status_code==403
    assert requests.post(base+'/api/runs/dyn_safe/trash',json={},headers={'Origin':base},timeout=3).status_code==403
    for bad in ('..%2fsecret','dyn_.._escape','_trash','%5csecret','dyn_safe.'):
        assert post(console,base,'runs/'+bad+'/trash').status_code in (400,403,404)
        assert post(console,base,'runs/batch',{'action':'purge','run_ids':[bad]}).status_code in (400,403,404)
    assert folder.exists()


def test_catalog_does_not_move_real_active_mock_run(console_server,tmp_path):
    console,base=console_server; console.output_root=tmp_path
    assert post(console,base,'track-preview',{'duration_s':3.}).status_code==202
    wait_for(console,lambda s:s['dynamic_status'] is not None)
    with console.lock: run_id=console.active_run_id
    assert run_id and (tmp_path/run_id/'top_rgb.mp4').exists()
    assert post(console,base,'runs/'+run_id+'/trash').status_code==409
    assert post(console,base,'runs/batch',{'action':'trash','run_ids':[run_id.upper()]}).status_code in (400,409)
    assert post(console,base,'runs/export',{'run_ids':[run_id]}).status_code==409
    assert post(console,base,'stop-dynamic').status_code==200
    wait_for(console,lambda s:s['task'] is None)
    assert (tmp_path/run_id/'top_rgb.mp4').exists()


def test_catalog_lists_more_than_forty_and_rejects_corrupt_catalog(console_server,tmp_path):
    console,base=console_server; console.output_root=tmp_path
    for i in range(45):
        folder=tmp_path/f'dyn_{i:03d}'; folder.mkdir(); (folder/'top_rgb.mp4').write_bytes(b'video')
    system=tmp_path/'_ignored'; system.mkdir(); (system/'top_rgb.mp4').write_bytes(b'video')
    data=requests.get(base+'/api/runs',timeout=3).json()
    assert len(data['runs'])==45 and data['counts']['all']==45
    catalog=tmp_path/'_catalog.json'; catalog.write_text('{broken',encoding='utf-8')
    assert post(console,base,'runs/dyn_000/meta',{'starred':True}).status_code==409
    assert catalog.read_text(encoding='utf-8')=='{broken'


def test_catalog_rejects_linked_run_and_trash(console_server,tmp_path):
    console,base=console_server; console.output_root=tmp_path
    outside=tmp_path/'elsewhere'; outside.mkdir(); (outside/'top_rgb.mp4').write_bytes(b'original')
    link=tmp_path/'dyn_link'
    try: link.symlink_to(outside,target_is_directory=True)
    except OSError: pytest.skip('directory symlinks unavailable')
    assert post(console,base,'runs/dyn_link/trash').status_code==400
    assert requests.get(base+'/api/runs/dyn_link/video',timeout=3).status_code==400
    assert (outside/'top_rgb.mp4').read_bytes()==b'original'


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
    assert 'id="dynLead" type="range" min="0.00" max="0.60" step="0.01" value="0.14"' in html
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


def test_mock_clean_demo_request_and_artifacts(console_server,monkeypatch):
    from panda_cable_grasp.real_nero import cameras,robot
    console,base=console_server
    def forbidden(*args,**kwargs): pytest.fail('mock must not construct hardware')
    monkeypatch.setattr(cameras,'TopD436Camera',forbidden)
    monkeypatch.setattr(cameras,'create_wrist_camera',forbidden)
    monkeypatch.setattr(robot,'RealNeroBackend',forbidden)
    assert post(console,base,'dynamic-grasp',{'confirm':'YES','record_clean_demo':True}).status_code == 400
    assert post(console,base,'dynamic-grasp',{'confirm':'YES','duration_s':.35,'use_wrist_fusion':True,'record_clean_demo':True}).status_code == 202
    state=wait_for(console,lambda s:s['pending'] is not None)
    assert post(console,base,'confirm',{'confirm':'YES','id':state['pending']['id']}).status_code == 200
    state=wait_for(console,lambda s:s['task'] is None)
    folder=Path(state['history'][-1]['artifact_dir'])
    result=json.loads((folder/'result.json').read_text())
    for camera in ('top','wrist'):
        assert (folder/f'raw_{camera}_rgb.mp4').is_file()
        times=json.loads((folder/f'raw_{camera}_frame_mono_ns.json').read_text())
        assert len(times)==result[f'raw_{camera}_video_frames'] > 0


def test_clean_demo_real_action_forwards_flag_without_hardware(console_server,monkeypatch):
    from panda_cable_grasp.real_nero import dynamic_grasp
    console,_=console_server
    seen={}
    def fake(cfg,out,**kwargs):
        seen.update(kwargs)
        return {'status':'completed'}
    monkeypatch.setattr(dynamic_grasp,'run_dynamic_grasp',fake)
    console._real_action('dynamic-grasp',{'use_wrist_fusion':True,'record_clean_demo':True},'synthetic')
    assert seen['record_clean_demo'] is True
    assert seen['dyn_cfg'].use_wrist_fusion is True


def test_console_driver_ui_and_endpoints_mock(console_server):
    console, base = console_server
    page = requests.get(base + '/', timeout=3).text
    for identifier in ('driverMode', 'driverAmp', 'driverJ4Amp', 'driverFreq', 'driverDuration',
                       'driverAutoRelease', 'driverReleaseOnExit', 'driverStart', 'driverStop',
                       'driverGripClose', 'driverGripOpen', 'driverBadge'):
        assert f'id="{identifier}"' in page

    # confirm: 'YES' required on start and gripper.
    assert post(console, base, 'driver/start', {'mode': 'push_sweep'}).status_code == 400
    assert post(console, base, 'driver/gripper', {'action': 'close'}).status_code == 400

    # Gripper close / open in mock mode.
    assert post(console, base, 'driver/gripper', {'action': 'close', 'confirm': 'YES'}).status_code == 202
    state = wait_for(console, lambda s: not s['driver']['active'] and s['driver']['last_result'] is not None)
    assert state['driver']['last_result']['action'] == 'close'
    assert state['driver']['last_result']['gripper_width_m'] == pytest.approx(0.0)

    # Start wave and stop smoothly via /api/driver/stop without latching estop.
    assert post(console, base, 'driver/start', {
        'mode': 'multi_freq', 'amp_deg': 16, 'j4_amp_deg': 8,
        'freq_hz': 0.35, 'duration_s': 10.0, 'confirm': 'YES',
    }).status_code == 202
    state = wait_for(console, lambda s: s['driver']['active'] and s['driver']['task'] == 'driver-wave')
    assert state['driver']['mode'] == 'multi_freq'
    assert post(console, base, 'driver/stop').status_code == 200
    state = wait_for(console, lambda s: not s['driver']['active'])
    assert state['driver']['error'] is None
    assert state['driver']['last_result']['status'] == 'stopped_early'
    assert not state['estop_latched']


def test_console_concurrent_arms_estop_and_auto_release(console_server):
    console, base = console_server

    # 1. Concurrent run + auto_release_on_grasp triggered when dynamic-grasp hits CLOSE.
    assert post(console, base, 'driver/start', {
        'mode': 'push_sweep', 'amp_deg': 20, 'j4_amp_deg': 8,
        'freq_hz': 0.35, 'duration_s': 12.0, 'auto_release_on_grasp': True, 'confirm': 'YES',
    }).status_code == 202
    wait_for(console, lambda s: s['driver']['active'])

    assert post(console, base, 'dynamic-grasp', {
        'confirm': 'YES', 'duration_s': 3.5,
    }).status_code == 202
    pending = wait_for(console, lambda s: s['pending'] is not None)
    assert post(console, base, 'confirm', {'confirm': 'YES', 'id': pending['pending']['id']}).status_code == 200

    both = wait_for(console, lambda s: s['task'] == 'dynamic-grasp' and s['driver']['active'])
    assert both['task'] == 'dynamic-grasp' and both['driver']['active']

    # Once dynamic-grasp enters CLOSE (~2s elapsed in mock), driver auto-releases and stops early.
    done = wait_for(console, lambda s: not s['driver']['active'] and s['task'] is None)
    assert done['driver']['last_result']['released_by_event'] is True
    assert done['driver']['last_result']['final_state']['gripper_width_m'] == pytest.approx(console.cfg.open_width_m)

    # 2. Global estop simultaneously aborts both driver and main arm.
    assert post(console, base, 'driver/start', {
        'mode': 'push_sweep', 'duration_s': 10.0, 'confirm': 'YES',
    }).status_code == 202
    assert post(console, base, 'track-only', {
        'confirm': 'YES', 'duration_s': 10.0,
    }).status_code == 202
    pending2 = wait_for(console, lambda s: s['pending'] is not None)
    assert post(console, base, 'confirm', {'confirm': 'YES', 'id': pending2['pending']['id']}).status_code == 200
    wait_for(console, lambda s: s['task'] == 'track-only' and s['driver']['active'])

    assert post(console, base, 'estop/trigger').status_code == 200
    stopped = wait_for(console, lambda s: not s['driver']['active'] and s['task'] is None)
    assert stopped['estop_latched'] is True
    assert console.stop_event.is_set() and console.driver_stop_event.is_set()


def test_console_reveal_run_in_explorer(console_server, monkeypatch):
    from panda_cable_grasp.real_nero.console import server as srv
    console, base = console_server
    run_dir = console.output_root / 'dyn_20261216_142500_abcd1234'
    run_dir.mkdir(parents=True)
    top_mp4 = run_dir / 'top_rgb.mp4'
    wrist_mp4 = run_dir / 'wrist_rgb.mp4'
    top_mp4.write_bytes(b'ftyp')
    wrist_mp4.write_bytes(b'ftyp')

    opened = []
    monkeypatch.setattr(srv, '_reveal_path', lambda path, select_file=False: opened.append((Path(path), select_file)))

    html = requests.get(base + '/', timeout=3).text
    assert 'id="replayReveal"' in html and '在资源管理器中打开' in html

    r1 = post(console, base, f'runs/{run_dir.name}/reveal?scope=active', {'view': 'top'})
    assert r1.status_code == 200 and Path(r1.json()['path']) == top_mp4
    r2 = post(console, base, f'runs/{run_dir.name}/reveal?scope=active', {'view': 'wrist'})
    assert r2.status_code == 200 and Path(r2.json()['path']) == wrist_mp4
    assert opened == [(top_mp4, True), (wrist_mp4, True)]

    # Reject invalid run_id / missing folder / bad scope.
    assert post(console, base, 'runs/..%2Fescape/reveal?scope=active', {}).status_code == 400
    assert post(console, base, 'runs/dyn_missing/reveal?scope=active', {}).status_code == 404
    assert post(console, base, f'runs/{run_dir.name}/reveal?scope=bad', {}).status_code == 400
