"""Threaded RGB-D tracking with bounded prediction, independently testable offline."""
import math
import inspect
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .cameras import TopD436Camera
from .perception_static import detect_cable, PerceptionError
from .static_grasp import _project_base_point


class DynamicCableTracker:
    def __init__(self, cfg, *, camera=None, lead_time_s=.05, detector=detect_cable,
                 frame_callback=None, video_path=None, alpha=.65, velocity_alpha=.35):
        if isinstance(lead_time_s,bool) or not isinstance(lead_time_s,(int,float)) or not math.isfinite(lead_time_s) or not 0 <= lead_time_s <= .60 or not 0 < alpha <= 1 or not 0 < velocity_alpha <= 1:
            raise ValueError('invalid filter parameters')
        self.cfg, self.camera, self.detector = cfg, camera or TopD436Camera(cfg), detector
        self.lead_time_s, self.alpha, self.velocity_alpha = lead_time_s, alpha, velocity_alpha
        self.frame_callback, self.video_path = frame_callback, Path(video_path) if video_path else None
        self._lock = threading.Lock(); self._stop = threading.Event(); self._thread = None
        self._snapshot = {'detected': False, 'lost_frames': 0, 'target_changed': False}
        self._jpeg = None; self._filt = None; self._vel = np.zeros(2); self._yaw = None
        self._last_t = None; self._last_raw = None; self.phase = 'TRACKING'; self.control_status = {}; self.error = None; self.frame_count = 0
        self._jump_count=0; self._jump_anchor=None
        try:
            params=inspect.signature(detector).parameters
            self._supports_hint=('hint_xy' in params and params['hint_xy'].kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD,inspect.Parameter.KEYWORD_ONLY) or
                                 any(p.kind==inspect.Parameter.VAR_KEYWORD for p in params.values()))
        except (TypeError,ValueError): self._supports_hint=False

    def _expected_xy(self, now):
        if self._filt is None or self._last_t is None: return None
        dt=max(0.,min(.5,now-self._last_t))
        offset=self._vel*dt
        distance=np.linalg.norm(offset)
        if distance>.10: offset=offset*(.10/distance)
        return self._filt+offset

    def _tracking_hint(self, now):
        with self._lock:
            return None if self._filt is None else self._filt.copy()

    def _cap_occlusion(self, point):
        offset=point-self._last_raw
        distance=np.linalg.norm(offset)
        return self._last_raw+offset*(.04/distance) if distance>.04 else point.copy()

    def update(self, result, timestamp_s):
        """Apply one observed result, or None for a lost frame."""
        now = float(timestamp_s)
        if not math.isfinite(now): raise ValueError('invalid timestamp')
        # Dynamic grasp must not treat the generic foreground fallback as cable.
        if result is not None and result.get('segmentation') != 'green': result = None
        with self._lock:
            prev = self._snapshot
            if result is None:
                self._jump_count=0; self._jump_anchor=None
                self._snapshot = {**prev, 'detected':False, 'lost_frames':prev.get('lost_frames',0)+1,
                                  'target_changed':False, 'occlusion_extrapolated':False, 'timestamp_s':now}
                return dict(self._snapshot)
            raw = np.asarray(result['point_xyz_m'], dtype=float)
            yaw = float(result['grasp_yaw'])
            if raw.shape != (3,) or not np.isfinite(raw).all() or not math.isfinite(yaw):
                raise ValueError('invalid detection')
            dt = now-self._last_t if self._last_t is not None else None
            expected=self._expected_xy(now)
            if expected is not None and dt is not None and 0<dt<=.5 and np.linalg.norm(raw[:2]-expected)>.06:
                if self._jump_anchor is None or np.linalg.norm(raw[:2]-self._jump_anchor)>.04:
                    self._jump_anchor=raw[:2].copy(); self._jump_count=1
                else: self._jump_count+=1
                if self._jump_count<=8:
                    self._filt=self._cap_occlusion(expected); self._vel*=.95; self._last_t=now
                    offset=self._vel*self.lead_time_s
                    norm=np.linalg.norm(offset)
                    if norm>.10: offset*=.10/norm
                    pred=self._cap_occlusion(self._filt+offset)
                    self._snapshot={**prev,'timestamp_s':now,'detected':True,'lost_frames':0,
                        'target_changed':False,'occlusion_extrapolated':True,'in_annulus':False,
                        'raw_xy':raw[:2].tolist(),'raw_target_xyz':raw.tolist(),
                        'filt_xy':self._filt.tolist(),'pred_xy':pred.tolist(),'vel_xy':self._vel.tolist(),
                        'speed_m_s':float(np.linalg.norm(self._vel)),'pixel_xy':list(result['pixel_xy']),
                        'point_count':result['point_count']}
                    return dict(self._snapshot)
            persistent_jump=self._jump_count>8
            self._jump_count=0; self._jump_anchor=None
            changed = persistent_jump or self._last_raw is None or np.linalg.norm(raw[:2]-self._last_raw) > .06
            if changed or dt is None or not 0 < dt <= .5:
                self._filt = raw[:2].copy(); self._vel = np.zeros(2)
            else:
                old = self._filt.copy()
                self._filt += self.alpha*(raw[:2]-self._filt)
                instant = (self._filt-old)/dt
                self._vel += self.velocity_alpha*(instant-self._vel)
            if self._yaw is not None:
                yaw += round((self._yaw-yaw)/math.pi)*math.pi
            self._yaw = yaw
            offset = self._vel*self.lead_time_s
            norm = np.linalg.norm(offset)
            if norm > .10: offset *= .10/norm
            pred = self._filt+offset
            lo, hi = np.asarray(self.cfg.workspace_min_m), np.asarray(self.cfg.workspace_max_m)
            radius = np.linalg.norm(self._filt)
            inside = bool(.280 <= radius <= .560 and np.all(self._filt >= lo[:2]+.02) and np.all(self._filt <= hi[:2]-.02))
            self._snapshot = {'timestamp_s':now, 'detected':True, 'lost_frames':0, 'target_changed':bool(changed),
                'occlusion_extrapolated':False,
                'raw_xy':raw[:2].tolist(), 'raw_target_xyz':raw.tolist(), 'filt_xy':self._filt.tolist(),
                'vel_xy':self._vel.tolist(), 'speed_m_s':float(np.linalg.norm(self._vel)), 'pred_xy':pred.tolist(),
                'grasp_yaw':yaw, 'in_annulus':inside, 'pixel_xy':list(result['pixel_xy']),
                'point_count':result['point_count']}
            self._last_t = now; self._last_raw = raw[:2].copy()
            return dict(self._snapshot)

    def snapshot(self):
        with self._lock: return dict(self._snapshot)

    def latest_jpeg(self):
        with self._lock: return self._jpeg

    def _render(self, frame, result, snap, fps):
        image = frame.bgr.copy()
        z = float(self.cfg.table_z_m)+.006
        def project(xy, zz=z): return _project_base_point([*xy,zz], self.cfg.T_base_cam, frame.intrinsics)
        lo, hi = self.cfg.workspace_min_m, self.cfg.workspace_max_m
        ws_pts = [project(c, float(self.cfg.table_z_m)) for c in (
            (lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]
        if all(p is not None for p in ws_pts):
            cv2.polylines(image, [np.array(ws_pts, dtype=np.int32)], True, (130, 150, 165), 1, cv2.LINE_AA)
        for radius, color in ((.280, (60, 190, 130)), (.560, (60, 190, 130))):
            arc = []
            for ang in np.linspace(math.pi*0.45, math.pi*1.25, 36):
                x, y = radius*math.cos(ang), radius*math.sin(ang)
                if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1]:
                    p = project((x, y), float(self.cfg.table_z_m))
                    if p is not None: arc.append(p)
            if len(arc) >= 2:
                cv2.polylines(image, [np.array(arc, dtype=np.int32)], False, color, 1, cv2.LINE_AA)
        if result is not None:
            contours, _ = cv2.findContours(result['mask'], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image, contours, -1, (0, 225, 255), 2)
            raw_px = tuple(int(x) for x in result['pixel_xy'])
            cv2.drawMarker(image, raw_px, (0,0,255), cv2.MARKER_CROSS, 14, 2)
            tcp = snap.get('tcp_xyz')
            distance = snap.get('raw_xy_err_m')
            if tcp is not None and distance is not None:
                tcp_array = np.asarray(tcp, dtype=float)
                if tcp_array.shape == (3,) and np.isfinite(tcp_array).all() and math.isfinite(float(distance)):
                    tcp_px = project(tcp_array[:2], float(tcp_array[2]))
                    if tcp_px is not None:
                        cv2.circle(image, tcp_px, 7, (255, 0, 220), 2, cv2.LINE_AA)
                        cv2.line(image, tcp_px, raw_px, (255, 0, 220), 2, cv2.LINE_AA)
                        midpoint = ((tcp_px[0]+raw_px[0])//2, (tcp_px[1]+raw_px[1])//2)
                        cv2.putText(image, f'd={float(distance)*100:.1f}cm', midpoint,
                                    cv2.FONT_HERSHEY_SIMPLEX, .48, (255, 0, 220), 2, cv2.LINE_AA)
            pred_px = project(snap['pred_xy'])
            if pred_px: cv2.drawMarker(image, pred_px, (255,255,0), cv2.MARKER_CROSS, 14, 2)
            end = project(np.asarray(snap['raw_xy']) + np.asarray(snap['vel_xy'])*.3)
            if end: cv2.arrowedLine(image, raw_px, end, (0,255,255), 2, tipLength=.25)
            yaw=snap['grasp_yaw']; axis=np.array([math.cos(yaw),math.sin(yaw)])*.035
            a,b=project(np.asarray(snap['raw_xy'])-axis),project(np.asarray(snap['raw_xy'])+axis)
            if a and b: cv2.line(image,a,b,(0,255,0),2)
        h_bar = min(34, image.shape[0])
        overlay = image[:h_bar, :].copy()
        overlay[:] = (14, 20, 28)
        cv2.addWeighted(overlay, 0.72, image[:h_bar, :], 0.28, 0, image[:h_bar, :])
        in_ann = bool(snap.get('in_annulus', False))
        spd_cm = float(snap.get('speed_m_s', 0.0)) * 100.0
        text = f'{fps:.1f} FPS | SPD {spd_cm:.1f} cm/s | ANNULUS {"IN" if in_ann else "OUT"} | {self.phase}'
        color = (120, 245, 175) if in_ann else (120, 205, 255)
        cv2.putText(image,text,(10,23),cv2.FONT_HERSHEY_SIMPLEX,.52,color,1,cv2.LINE_AA)
        return image

    def start(self):
        if self._thread is not None: raise RuntimeError('tracker already started')
        self._thread = threading.Thread(target=self._run, daemon=True); self._thread.start()

    def _run(self):
        writer=None; previous=None
        try:
            self.camera.start()
            # Discard brief RealSense AE/AWB warmup frames when running real hardware.
            if self.camera.__class__.__name__ == 'TopD436Camera':
                for _ in range(10):
                    if self._stop.is_set(): break
                    self.camera.read()
            while not self._stop.is_set():
                frame=self.camera.read()
                if frame is None:
                    self.update(None,time.perf_counter()); self._stop.wait(.005); continue
                t=frame.host_mono_ns/1e9
                try:
                    hint=self._tracking_hint(t) if self._supports_hint else None
                    kwargs={'hint_xy':hint} if hint is not None else {}
                    result=self.detector(frame.bgr, frame.depth_mm, frame.intrinsics, self.cfg.T_base_cam,
                        self.cfg.workspace_min_m,self.cfg.workspace_max_m,self.cfg.table_z_m,**kwargs)
                    if result['segmentation'] != 'green' or result['point_count'] > 12000: result=None
                except PerceptionError: result=None
                fps=1/(t-previous) if previous is not None and t>previous else 0.; previous=t
                snap={**self.update(result,t), 'fps':round(fps,1), 'phase':self.phase, **self.control_status}
                image=self._render(frame,result,snap,fps)
                if self.video_path:
                    if writer is None:
                        self.video_path.parent.mkdir(parents=True,exist_ok=True)
                        writer=cv2.VideoWriter(str(self.video_path),cv2.VideoWriter_fourcc(*'mp4v'),30.,(image.shape[1],image.shape[0]))
                        if not writer.isOpened(): raise RuntimeError('video writer failed')
                    writer.write(image)
                ok, jpeg=cv2.imencode('.jpg',image)
                if ok:
                    data=jpeg.tobytes()
                    with self._lock:
                        self._jpeg=data
                        self.frame_count += 1
                    if self.frame_callback: self.frame_callback(data, snap)
        except Exception as exc:
            self.error=f'{type(exc).__name__}: {exc}'
            self.update(None,time.perf_counter())
        finally:
            if writer is not None: writer.release()
            self.camera.close()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6.)
            if self._thread.is_alive(): raise RuntimeError('camera thread did not stop')
