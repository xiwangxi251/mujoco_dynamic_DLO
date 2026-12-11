import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from panda_cable_grasp.real_nero.demo_export import export_real_demos_to_dp
from panda_cable_grasp.real_nero.tracker_dynamic import _AsyncVideoWriter
from panda_cable_grasp.diffusion_policy.config import DiffusionPolicyConfig
from panda_cable_grasp.diffusion_policy.dataset import DiffusionEpisodeDataset


def test_raw_writer_and_export_causal_dataset(tmp_path):
    run = tmp_path/'dyn_synthetic'
    run.mkdir()
    start = 1_000_000_000
    stamps = [start+i*30_000_000 for i in range(12)]
    for camera in ('top','wrist'):
        writer = _AsyncVideoWriter(run/f'raw_{camera}_rgb.mp4', timestamps_path=run/f'raw_{camera}_frame_mono_ns.json')
        for i, stamp in enumerate(stamps):
            # Uniform images make any red marker or contour easily detectable.
            frame = np.full((48,64,3), 15+i*12, dtype=np.uint8)
            writer.write_raw(frame,stamp)
        writer.close()
        assert json.loads((run/f'raw_{camera}_frame_mono_ns.json').read_text()) == stamps
        cap=cv2.VideoCapture(str(run/f'raw_{camera}_rgb.mp4'))
        count=0
        while True:
            ok,frame=cap.read()
            if not ok: break
            assert np.max(np.ptp(frame.astype(int),axis=2)) < 8
            count+=1
        cap.release()
        assert count == len(stamps)
    rows=[]
    for i in range(16):
        rows.append({'t_mono_ns':start+i*20_000_000+10_000_000, 'meas_q_rad':[0.]*7,
                     'cmd_q_rad':[0.01*i]*7, 'phase':'CLOSE' if i>=8 else 'TRACK', 'pre_close':i==7})
    (run/'trajectory.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows),encoding='utf-8')
    (run/'result.json').write_text('{"status":"completed"}',encoding='utf-8')
    out=tmp_path/'export'
    result=export_real_demos_to_dp([run,tmp_path/'missing'],out)
    assert len(result['episodes']) == 1 and len(result['skipped']) == 1
    with np.load(out/'episode_0000.npz') as ep:
        t=ep['sample_mono_ns']
        for key in ('control_mono_ns','raw_top_frame_mono_ns','raw_wrist_frame_mono_ns'):
            assert np.all(ep[key] <= t)
        assert np.all(np.diff(t)==40_000_000)
        assert np.all(ep['applied_actions'][:3,7] == pytest.approx(.05))
        assert np.all(ep['applied_actions'][-3:,7] == 0)
        for camera in ('top','wrist'):
            idx=ep[f'raw_{camera}_frame_idx']
            assert np.array_equal(idx,np.searchsorted(stamps,t,side='right')-1)
        steps=len(t)
        selected_top=ep['raw_top_frame_idx'].copy()
    cap=cv2.VideoCapture(str(out/'episode_0000_opst.mp4'))
    decoded=[]
    while True:
        ok, frame=cap.read()
        if not ok: break
        decoded.append(float(frame.mean()))
    cap.release()
    assert len(decoded)==steps
    cap=cv2.VideoCapture(str(run/'raw_top_rgb.mp4'))
    source_means=[]
    while True:
        ok, frame=cap.read()
        if not ok: break
        source_means.append(float(frame.mean()))
    cap.release()
    assert np.allclose(decoded, np.asarray(source_means)[selected_top], atol=5)
    dataset=DiffusionEpisodeDataset([out],config=DiffusionPolicyConfig())
    assert len(dataset)==steps
    sample=dataset[0]
    assert set(('opst_cam','wrist_cam','state','action')) <= set(sample)
    assert sample['opst_cam'].shape[-3:] == (3,120,160)
    assert sample['wrist_cam'].shape[-3:] == (3,120,160)
    assert sample['state'].shape[-1] == 6 and sample['action'].shape[-1] == 7
    for key in ('opst_cam','wrist_cam','state','action'):
        assert sample[key].isfinite().all()
        assert float(sample[key].min()) >= -1.0001 and float(sample[key].max()) <= 1.0001
    assert dataset.records[0].action[0,-1] == 1
    assert dataset.records[0].action[-1,-1] == -1


def test_console_clean_option_is_preserved():
    html=(Path(__file__).resolve().parents[2]/'src/panda_cable_grasp/real_nero/console/static/index.html').read_text(encoding='utf-8')
    assert 'recordCleanDemo' in html and 'record_clean_demo' in html
    assert '需开启双摄融合' in html


def test_clean_recording_wrist_tracker_is_unmarked(tmp_path):
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.tracker_dynamic import DynamicCableTracker
    class Camera:
        n=0
        def start(self): pass
        def read(self):
            if self.n == 4:
                tracker._stop.set()
                return None
            self.n += 1
            return SimpleNamespace(bgr=np.full((48,64,3),50,np.uint8),host_mono_ns=self.n*33_000_000)
        def close(self): pass
    tracker=DynamicCableTracker(load_config(),camera=object(),wrist_camera=Camera(),use_wrist_fusion=True,
        wrist_video_path=tmp_path/'overlay.mp4',raw_wrist_video_path=tmp_path/'raw_wrist_rgb.mp4')
    mask=np.zeros((48,64),np.uint8); mask[10:30,10:30]=255
    tracker._cache_wrist_overlay({'mask':mask,'pixel_xy':(20,20)},0)
    tracker._run_wrist()
    assert tracker.wrist_error is None
    assert tracker.video_stats()['raw_wrist_video_frames']==4
    assert len(json.loads((tmp_path/'raw_wrist_frame_mono_ns.json').read_text()))==4
    cap=cv2.VideoCapture(str(tmp_path/'raw_wrist_rgb.mp4'))
    ok,frame=cap.read(); cap.release()
    assert ok and np.max(np.ptp(frame.astype(int),axis=2))<8
    assert tracker.snapshot()['raw_wrist_frame_idx']==3


def test_export_cli_routes_arguments(monkeypatch, capsys, tmp_path):
    import sys
    from panda_cable_grasp.real_nero import cli, demo_export
    calls=[]
    monkeypatch.setattr(demo_export,'export_real_demos_to_dp',lambda runs,out,target_hz: calls.append((runs,out,target_hz)) or {'episodes':[]})
    monkeypatch.setattr(sys,'argv',['nero','export-dp-dataset','run1','run2','--out',str(tmp_path),'--target-hz','20'])
    cli.main()
    assert calls == [(['run1','run2'],str(tmp_path),20.)]
    assert 'episodes' in capsys.readouterr().out


def test_clean_top_tracker_saves_before_render(tmp_path):
    from types import SimpleNamespace
    from panda_cable_grasp.real_nero.config import load_config
    from panda_cable_grasp.real_nero.tracker_dynamic import DynamicCableTracker
    class Camera:
        n=0
        def start(self): pass
        def read(self):
            if self.n == 4:
                tracker._stop.set()
                return None
            self.n+=1
            return SimpleNamespace(bgr=np.full((48,64,3),55,np.uint8),host_mono_ns=self.n*33_000_000)
        def close(self): pass
    tracker=DynamicCableTracker(load_config(),camera=Camera(),raw_top_video_path=tmp_path/'raw_top_rgb.mp4')
    tracker._detect_green_views=lambda frame,hint:(None,None)
    def render(frame,*args):
        image=frame.bgr.copy()
        cv2.drawMarker(image,(20,20),(0,0,255),cv2.MARKER_CROSS,14,2)
        return image
    tracker._render=render
    tracker._run()
    assert tracker.error is None
    assert tracker.video_stats()['raw_top_video_frames']==4
    times=json.loads((tmp_path/'raw_top_frame_mono_ns.json').read_text())
    assert len(times)==4 and tracker.snapshot()['raw_top_frame_mono_ns']==times[-1]
    cap=cv2.VideoCapture(str(tmp_path/'raw_top_rgb.mp4'))
    ok,frame=cap.read(); cap.release()
    assert ok and np.max(np.ptp(frame.astype(int),axis=2))<8
