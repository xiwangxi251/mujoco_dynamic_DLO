"""Threaded RGB-D tracking with bounded prediction, independently testable offline."""
import math
import json
import inspect
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import queue

from .cameras import TopD436Camera, create_wrist_camera
from .perception_static import detect_cable, extract_green_table_points, detect_cable_from_views, PerceptionError
from .static_grasp import _project_base_point


class _AsyncVideoWriter:
    """Bounded, ordered recording with backpressure and explicit failures."""
    def __init__(self,path, *, timestamps_path=None):
        self.path=Path(path); self.queue=queue.Queue(maxsize=120); self.error=None
        self.count=0; self.first=None; self.last=None
        self.timestamps_path=timestamps_path; self.timestamps=[]
        self.thread=threading.Thread(target=self._run,daemon=True); self.thread.start()

    def _run(self):
        writer=None
        try:
            while True:
                item=self.queue.get()
                if item is None: break
                frame,stamp=item
                if writer is None:
                    self.path.parent.mkdir(parents=True,exist_ok=True)
                    writer=cv2.VideoWriter(str(self.path),cv2.VideoWriter_fourcc(*'mp4v'),30.,(frame.shape[1],frame.shape[0]))
                    if not writer.isOpened(): raise RuntimeError('video writer failed')
                writer.write(frame)
                self.count+=1
                if self.first is None: self.first=stamp
                self.last=stamp
                if self.timestamps_path is not None: self.timestamps.append(int(stamp))
        except Exception as exc: self.error=exc
        finally:
            if writer is not None: writer.release()

    def _put(self,item):
        deadline=time.monotonic()+3.
        while True:
            if self.error: raise RuntimeError(f'video writer failed: {self.error}') from self.error
            if not self.thread.is_alive(): raise RuntimeError('video writer stopped unexpectedly')
            if time.monotonic()>=deadline: raise RuntimeError('video writer queue remained full')
            try: self.queue.put(item,timeout=.1); return
            except queue.Full: continue

    def write(self,frame,stamp): self._put((frame.copy(),float(stamp)))
    def write_raw(self, frame, stamp):
        if self.error: raise RuntimeError(f'video writer failed: {self.error}') from self.error
        try: self.queue.put_nowait((frame.copy(), int(stamp)))
        except queue.Full: pass  # Drop rather than stall the camera/control path.

    def close(self):
        self._put(None); self.thread.join(timeout=30.)
        if self.thread.is_alive(): raise RuntimeError('video writer did not finish')
        if self.error: raise RuntimeError(f'video writer failed: {self.error}') from self.error
        if self.timestamps_path is not None:
            Path(self.timestamps_path).write_text(json.dumps(self.timestamps), encoding='utf-8')
    def stats(self):
        duration=(self.last-self.first)/(1e9 if self.timestamps_path is not None else 1.) if self.count>1 else 0.
        return {'frames':self.count,'duration_s':duration,'actual_fps':(self.count-1)/duration if duration>0 else None,
                'first_mono_s':self.first/1e9 if self.first is not None and self.timestamps_path is not None else self.first}


class DynamicCableTracker:
    def __init__(self, cfg, *, camera=None, lead_time_s=.14, detector=detect_cable,
                 frame_callback=None, video_path=None, alpha=.65, velocity_alpha=.35,
                 wrist_camera=None, use_wrist_fusion=False, wrist_frame_callback=None, wrist_video_path=None,
                 raw_top_video_path=None, raw_wrist_video_path=None):
        if isinstance(lead_time_s,bool) or not isinstance(lead_time_s,(int,float)) or not math.isfinite(lead_time_s) or not 0 <= lead_time_s <= .60 or not 0 < alpha <= 1 or not 0 < velocity_alpha <= 1:
            raise ValueError('invalid filter parameters')
        self.cfg, self.camera, self.detector = cfg, camera or TopD436Camera(cfg), detector
        self.lead_time_s, self.alpha, self.velocity_alpha = lead_time_s, alpha, velocity_alpha
        self.frame_callback, self.video_path = frame_callback, Path(video_path) if video_path else None
        self.wrist_video_path=Path(wrist_video_path) if wrist_video_path else None
        self._top_writer=None; self._wrist_writer=None
        self.raw_top_video_path=Path(raw_top_video_path) if raw_top_video_path else None
        self.raw_wrist_video_path=Path(raw_wrist_video_path) if raw_wrist_video_path else None
        self._raw_top_writer=None; self._raw_wrist_writer=None
        self._lock = threading.Lock(); self._stop = threading.Event(); self._thread = None
        self._snapshot = {'detected': False, 'lost_frames': 0, 'target_changed': False,
                          'detection_source':'none', 'top_raw_xy':None, 'wrist_raw_xy':None, 'top_wrist_diff_mm':None}
        self._jpeg = None; self._filt = None; self._vel = np.zeros(2); self._yaw = None
        self._last_t = None; self._last_raw = None; self.phase = 'TRACKING'; self.control_status = {}; self.error = None; self.frame_count = 0
        self._jump_count=0; self._jump_anchor=None
        if type(use_wrist_fusion) is not bool: raise ValueError('invalid wrist fusion flag')
        if use_wrist_fusion and (not cfg.wrist_calibration_reviewed or cfg.T_flange_wrist is None): raise ValueError('reviewed wrist calibration required')
        self.use_wrist_fusion=use_wrist_fusion; self.wrist_camera=wrist_camera; self.wrist_frame_callback=wrist_frame_callback
        self._wrist_frame=None; self._wrist_thread=None; self._robot_pose=None; self.wrist_error=None
        self._wrist_overlay=None; self._wrist_overlay_timestamp=-1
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

    def update_robot_pose(self, flange_pose_m_rad, tcp_xyz=None, mono_ns=None):
        pose=np.asarray(flange_pose_m_rad,dtype=float)
        tcp=None if tcp_xyz is None else np.asarray(tcp_xyz,dtype=float)
        if pose.shape!=(6,) or not np.isfinite(pose).all() or (tcp is not None and (tcp.shape!=(3,) or not np.isfinite(tcp).all())):
            raise ValueError('invalid robot pose')
        stamp=time.perf_counter_ns() if mono_ns is None else int(mono_ns)
        with self._lock: self._robot_pose=(pose.copy(),None if tcp is None else tcp.copy(),stamp)

    def _wrist_transform(self, frame_ns, now_ns):
        from scipy.spatial.transform import Rotation
        with self._lock: pose=self._robot_pose
        if pose is None or self.cfg.T_flange_wrist is None: return None,None
        flange,tcp,stamp=pose
        if not 0<=now_ns-stamp<=150_000_000 or abs(frame_ns-stamp)>150_000_000: return None,None
        transform=np.eye(4); transform[:3,:3]=Rotation.from_euler('xyz',flange[3:]).as_matrix(); transform[:3,3]=flange[:3]
        return transform@np.asarray(self.cfg.T_flange_wrist,dtype=float),tcp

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
        if result is not None:
            result=dict(result)
            top,wrist=result.get('top_raw_xy'),result.get('wrist_raw_xy')
            result['top_wrist_diff_mm']=float(np.linalg.norm(np.asarray(top)-np.asarray(wrist))*1000.) if top is not None and wrist is not None else None
        with self._lock:
            prev = self._snapshot
            if result is None:
                self._jump_count=0; self._jump_anchor=None
                self._snapshot = {**prev, 'detected':False, 'lost_frames':prev.get('lost_frames',0)+1,
                                  'target_changed':False, 'occlusion_extrapolated':False, 'detection_source':'none','top_raw_xy':None,'wrist_raw_xy':None,'top_wrist_diff_mm':None,'timestamp_s':now}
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
                        'detection_source':'extrapolated','top_raw_xy':result.get('top_raw_xy'),'wrist_raw_xy':result.get('wrist_raw_xy'),'top_wrist_diff_mm':result.get('top_wrist_diff_mm'),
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
            if norm > .06: offset *= .06/norm
            pred = self._filt+offset
            lo, hi = np.asarray(self.cfg.workspace_min_m), np.asarray(self.cfg.workspace_max_m)
            radius = np.linalg.norm(self._filt)
            inside = bool(.280 <= radius <= .560 and np.all(self._filt >= lo[:2]+.02) and np.all(self._filt <= hi[:2]-.02))
            self._snapshot = {'timestamp_s':now, 'detected':True, 'lost_frames':0, 'target_changed':bool(changed),
                'occlusion_extrapolated':False,
                'detection_source':result.get('detection_source','top'),'top_raw_xy':result.get('top_raw_xy',raw[:2].tolist()),'wrist_raw_xy':result.get('wrist_raw_xy'),'top_wrist_diff_mm':result.get('top_wrist_diff_mm'),
                'raw_xy':raw[:2].tolist(), 'raw_target_xyz':raw.tolist(), 'filt_xy':self._filt.tolist(),
                'vel_xy':self._vel.tolist(), 'speed_m_s':float(np.linalg.norm(self._vel)), 'pred_xy':pred.tolist(),
                'grasp_yaw':yaw, 'in_annulus':inside, 'pixel_xy':list(result['pixel_xy']),
                'point_count':result['point_count']}
            self._last_t = now; self._last_raw = raw[:2].copy()
            return dict(self._snapshot)

    def snapshot(self):
        with self._lock: snap=dict(self._snapshot)
        for name in ('top','wrist'):
            writer=getattr(self, f'_raw_{name}_writer')
            stamps=writer.timestamps if writer is not None else []
            snap[f'raw_{name}_frame_idx']=len(stamps)-1 if stamps else None
            snap[f'raw_{name}_frame_mono_ns']=stamps[-1] if stamps else None
        return snap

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
        if result is not None and snap.get('detected'):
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
            pred_px = project(snap['pred_xy'])
            if pred_px: cv2.drawMarker(image, pred_px, (255,255,0), cv2.MARKER_CROSS, 14, 2)
            end = project(np.asarray(snap['raw_xy']) + np.asarray(snap['vel_xy'])*.3)
            if end: cv2.arrowedLine(image, raw_px, end, (0,255,255), 2, tipLength=.25)
            yaw=snap['grasp_yaw']; axis=np.array([math.cos(yaw),math.sin(yaw)])*.035
            a,b=project(np.asarray(snap['raw_xy'])-axis),project(np.asarray(snap['raw_xy'])+axis)
            if a and b: cv2.line(image,a,b,(0,255,0),2)
        top_xy, wrist_xy = snap.get('top_raw_xy'), snap.get('wrist_raw_xy')
        diff_mm = None
        if top_xy is not None and wrist_xy is not None:
            top_xy, wrist_xy = np.asarray(top_xy,dtype=float), np.asarray(wrist_xy,dtype=float)
            if top_xy.shape == (2,) and wrist_xy.shape == (2,) and np.isfinite(top_xy).all() and np.isfinite(wrist_xy).all():
                diff_mm = float(np.linalg.norm(top_xy-wrist_xy)*1000.)
                wrist_px = project(wrist_xy)
                if wrist_px is not None: cv2.circle(image,wrist_px,9,(255,255,0),2,cv2.LINE_AA)
        return image

    def start(self):
        if self._thread is not None: raise RuntimeError('tracker already started')
        if self.use_wrist_fusion:
            if self.wrist_camera is None: self.wrist_camera=create_wrist_camera(self.cfg)
            self._wrist_thread=threading.Thread(target=self._run_wrist,daemon=True); self._wrist_thread.start()
        self._thread = threading.Thread(target=self._run, daemon=True); self._thread.start()

    def _run_wrist(self):
        try:
            self.wrist_camera.start()
            while not self._stop.is_set():
                frame=self.wrist_camera.read()
                if frame is not None:
                    if self.raw_wrist_video_path:
                        if self._raw_wrist_writer is None: self._raw_wrist_writer=_AsyncVideoWriter(self.raw_wrist_video_path, timestamps_path=self.raw_wrist_video_path.parent/'raw_wrist_frame_mono_ns.json')
                        self._raw_wrist_writer.write_raw(frame.bgr, frame.host_mono_ns)
                    with self._lock:
                        self._wrist_frame=frame
                        overlay=self._wrist_overlay
                    if self.wrist_video_path:
                        if self._wrist_writer is None: self._wrist_writer=_AsyncVideoWriter(self.wrist_video_path)
                        image=self._render_wrist_recording(frame,overlay)
                        self._wrist_writer.write(image,frame.host_mono_ns/1e9)
        except Exception as exc: self.wrist_error=f'{type(exc).__name__}: {exc}'
        finally:
            try:
                if self._wrist_writer is not None: self._wrist_writer.close()
                if self._raw_wrist_writer is not None: self._raw_wrist_writer.close()
            except Exception as exc: self.wrist_error=f'{type(exc).__name__}: {exc}'
            self.wrist_camera.close()

    def _cache_wrist_overlay(self, display, stamp):
        overlay=None if display is None else {'mask':np.asarray(display['mask'],dtype=np.uint8).copy(),
            'pixel_xy':tuple(int(v) for v in display['pixel_xy']),'timestamp_ns':int(stamp)}
        with self._lock:
            if stamp>=self._wrist_overlay_timestamp:
                self._wrist_overlay=overlay
                self._wrist_overlay_timestamp=stamp

    @staticmethod
    def _render_wrist_recording(frame,overlay):
        image=frame.bgr.copy()
        if (overlay is not None and 0<=frame.host_mono_ns-overlay['timestamp_ns']<=150_000_000
                and overlay['mask'].shape==image.shape[:2]):
            contours,_=cv2.findContours(overlay['mask'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(image,contours,-1,(0,225,255),2)
            cv2.drawMarker(image,overlay['pixel_xy'],(0,0,255),cv2.MARKER_CROSS,14,2)
        return image

    def _detect_green_views(self, frame, hint):
        """Extract each available view once; never inspect background pixels."""
        views=[]; displays={}; wrist_frame=None; transform=None
        sources=[('top',frame,self.cfg.T_base_cam,12000,1)]
        if self.use_wrist_fusion:
            with self._lock: wrist_frame=self._wrist_frame
            now_ns=time.perf_counter_ns()
            if wrist_frame is not None and 0<=now_ns-wrist_frame.host_mono_ns<=150_000_000:
                transform,_=self._wrist_transform(wrist_frame.host_mono_ns,now_ns)
                if transform is not None: sources.append(('wrist',wrist_frame,transform,220000,2))
            else:
                wrist_frame=None
        for name,source,pose,limit,stride in sources:
            try:
                points,mask,center=extract_green_table_points(source.bgr,source.depth_mm,source.intrinsics,pose,
                    self.cfg.workspace_min_m,self.cfg.workspace_max_m,self.cfg.table_z_m,max_points=limit,stride=stride)
                if len(points)<math.ceil(30/(stride*stride)): continue
                views.append({'name':name,'pts':points,'center':center,'mask':mask})
                if stride>1:
                    mask=cv2.resize(mask[::stride,::stride],None,fx=stride,fy=stride,interpolation=cv2.INTER_NEAREST)[:source.bgr.shape[0],:source.bgr.shape[1]]
                moments=cv2.moments(mask,binaryImage=True)
                if moments['m00']:
                    pixel=(int(moments['m10']/moments['m00']),int(moments['m01']/moments['m00']))
                    displays[name]={'mask':mask,'pixel_xy':pixel}
            except PerceptionError:
                continue
        if wrist_frame is not None:
            self._cache_wrist_overlay(displays.get('wrist'),wrist_frame.host_mono_ns)
        if wrist_frame is not None and self.wrist_frame_callback is not None:
            image=wrist_frame.bgr.copy(); display=displays.get('wrist')
            if display is not None:
                contours,_=cv2.findContours(display['mask'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(image,contours,-1,(0,225,255),2)
                cv2.drawMarker(image,display['pixel_xy'],(0,0,255),cv2.MARKER_CROSS,14,2)
            ok,jpeg=cv2.imencode('.jpg',image)
            if ok: self.wrist_frame_callback(jpeg.tobytes())
        try:
            result=detect_cable_from_views(views,self.cfg.workspace_min_m,self.cfg.workspace_max_m,self.cfg.table_z_m,hint_xy=hint)
            display=displays.get('top')
            result['pixel_xy']=list(display['pixel_xy']) if display else [-1,-1]
        except PerceptionError:
            result=None
        return result,displays.get('top')

    def _run(self):
        previous=None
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
                if self.raw_top_video_path:
                    if self._raw_top_writer is None: self._raw_top_writer=_AsyncVideoWriter(self.raw_top_video_path, timestamps_path=self.raw_top_video_path.parent/'raw_top_frame_mono_ns.json')
                    self._raw_top_writer.write_raw(frame.bgr, frame.host_mono_ns)
                t=frame.host_mono_ns/1e9
                hint=self._tracking_hint(t)
                if self.detector is detect_cable:
                    result,top_result=self._detect_green_views(frame,hint)
                else:
                    try:
                        kwargs={'hint_xy':hint} if self._supports_hint and hint is not None else {}
                        result=self.detector(frame.bgr, frame.depth_mm, frame.intrinsics, self.cfg.T_base_cam,
                            self.cfg.workspace_min_m,self.cfg.workspace_max_m,self.cfg.table_z_m,**kwargs)
                        if result['segmentation'] != 'green' or result['point_count'] > 12000: result=None
                    except PerceptionError: result=None
                    top_result=result
                    if self.use_wrist_fusion:
                        with self._lock: wrist_frame=self._wrist_frame
                        wrist_result=None; tcp=None; transform=None; now_ns=time.perf_counter_ns()
                        if wrist_frame is not None and 0<=now_ns-wrist_frame.host_mono_ns<=150_000_000:
                            transform,tcp=self._wrist_transform(wrist_frame.host_mono_ns,now_ns)
                            if transform is not None:
                                try:
                                    wrist_result=self.detector(wrist_frame.bgr,wrist_frame.depth_mm,wrist_frame.intrinsics,transform,
                                        self.cfg.workspace_min_m,self.cfg.workspace_max_m,self.cfg.table_z_m,**kwargs)
                                    if wrist_result['segmentation']!='green' or wrist_result['point_count']>220000: wrist_result=None
                                except PerceptionError: wrist_result=None
                            self._cache_wrist_overlay(wrist_result,wrist_frame.host_mono_ns)
                            if self.wrist_frame_callback is not None:
                                wrist_image=wrist_frame.bgr.copy()
                                if wrist_result is not None:
                                    contours,_=cv2.findContours(wrist_result['mask'],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                                    cv2.drawContours(wrist_image,contours,-1,(0,225,255),2)
                                    cv2.drawMarker(wrist_image,tuple(wrist_result['pixel_xy']),(0,0,255),cv2.MARKER_CROSS,14,2)
                                ok,wrist_jpeg=cv2.imencode('.jpg',wrist_image)
                                if ok: self.wrist_frame_callback(wrist_jpeg.tobytes())
                        if wrist_frame is not None and transform is not None:
                            views=[]
                            for name,source,pose,limit in (('top',frame,self.cfg.T_base_cam,12000),('wrist',wrist_frame,transform,220000)):
                                try:
                                    stride=2 if name=='wrist' else 1
                                    kwargs_extract={'max_points':limit}
                                    if stride>1: kwargs_extract['stride']=stride
                                    points,mask,center=extract_green_table_points(source.bgr,source.depth_mm,source.intrinsics,pose,
                                        self.cfg.workspace_min_m,self.cfg.workspace_max_m,self.cfg.table_z_m,**kwargs_extract)
                                    if len(points)>=math.ceil(30/(stride*stride)): views.append({'name':name,'pts':points,'center':center,'mask':mask})
                                except PerceptionError: pass
                            try:
                                result=detect_cable_from_views(views,self.cfg.workspace_min_m,self.cfg.workspace_max_m,self.cfg.table_z_m,hint_xy=hint)
                                display=top_result or wrist_result
                                result['pixel_xy']=display['pixel_xy'] if display is not None else [0,0]
                                result['mask']=display['mask'] if display is not None else np.zeros(frame.bgr.shape[:2],np.uint8)
                            except PerceptionError: result=None
                fps=1/(t-previous) if previous is not None and t>previous else 0.; previous=t
                snap={**self.update(result,t), 'fps':round(fps,1), 'phase':self.phase, **self.control_status}
                image=self._render(frame,top_result,snap,fps)
                if self.video_path:
                    if self._top_writer is None: self._top_writer=_AsyncVideoWriter(self.video_path)
                    self._top_writer.write(image,t)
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
            try:
                if self._top_writer is not None: self._top_writer.close()
                if self._raw_top_writer is not None: self._raw_top_writer.close()
            except Exception as exc: self.error=f'{type(exc).__name__}: {exc}'
            self.camera.close()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6.)
            if self._thread.is_alive(): raise RuntimeError('camera thread did not stop')
        if self._wrist_thread is not None:
            self._wrist_thread.join(timeout=3.)
            if self._wrist_thread.is_alive(): raise RuntimeError('wrist camera thread did not stop')
        if self.error and 'video writer' in self.error: raise RuntimeError(self.error)
        if self.wrist_error and 'video writer' in self.wrist_error: raise RuntimeError(self.wrist_error)

    def video_stats(self):
        top=self._top_writer.stats() if self._top_writer else None
        wrist=self._wrist_writer.stats() if self._wrist_writer else None
        return {f'{name}_video_{key}':value for name,stats in (('top',top),('wrist',wrist),('raw_top',self._raw_top_writer.stats() if self._raw_top_writer else None),('raw_wrist',self._raw_wrist_writer.stats() if self._raw_wrist_writer else None))
                if stats for key,value in stats.items()}
