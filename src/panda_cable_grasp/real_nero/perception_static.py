"""Offline RGB-D cable candidate extraction; outputs require human review."""
import cv2
import numpy as np
from collections import OrderedDict
import threading


class PerceptionError(ValueError):
    pass


_ray_cache=OrderedDict()
_ray_cache_lock=threading.Lock()


def _camera_rays_formula(xs, ys, intrinsics):
    """Vectorized RealSense deprojection at unit optical-axis depth."""
    model = str(intrinsics.get('model', 'none')).split('.')[-1]
    if model not in ('none', 'inverse_brown_conrady', 'brown_conrady'):
        raise PerceptionError(f'unsupported camera distortion {model}')
    fx, fy = float(intrinsics['fx']), float(intrinsics['fy'])
    coeffs = np.asarray(intrinsics.get('coeffs', [0]*5)[:5], dtype=float)
    if (fx <= 0 or fy <= 0 or not np.isfinite([fx, fy, intrinsics['cx'], intrinsics['cy']]).all()
            or coeffs.shape != (5,) or not np.isfinite(coeffs).all()):
        raise PerceptionError('invalid camera intrinsics')
    xo = (xs.astype(float) - float(intrinsics['cx'])) / fx
    yo = (ys.astype(float) - float(intrinsics['cy'])) / fy
    x, y = xo.copy(), yo.copy()
    if model != 'none':
        k1, k2, p1, p2, k3 = coeffs
        for _ in range(10):
            r2 = x*x + y*y
            icdist = 1. / (1. + ((k3*r2 + k2)*r2 + k1)*r2)
            xq, yq = (x / icdist, y / icdist) if model == 'inverse_brown_conrady' else (x, y)
            dx = 2*p1*xq*yq + p2*(r2 + 2*xq*xq)
            dy = 2*p2*xq*yq + p1*(r2 + 2*yq*yq)
            x, y = (xo - dx)*icdist, (yo - dy)*icdist
    return np.column_stack((x, y, np.ones_like(x)))


def _camera_rays(xs, ys, intrinsics):
    xs=np.asarray(xs); ys=np.asarray(ys)
    width=intrinsics.get('width'); height=intrinsics.get('height')
    if (type(width) is not int or type(height) is not int or width<=0 or height<=0 or
        xs.shape!=ys.shape or xs.ndim!=1 or xs.dtype.kind not in 'iu' or ys.dtype.kind not in 'iu' or
        (xs.size and (xs.min()<0 or ys.min()<0 or xs.max()>=width or ys.max()>=height))):
        return _camera_rays_formula(xs,ys,intrinsics)
    key=(width,height,float(intrinsics['fx']),float(intrinsics['fy']),float(intrinsics['cx']),
         float(intrinsics['cy']),tuple(intrinsics.get('coeffs',[0]*5)),str(intrinsics.get('model','none')))
    with _ray_cache_lock:
        lut=_ray_cache.get(key)
        if lut is None:
            yy,xx=np.indices((height,width))
            lut=_camera_rays_formula(xx.ravel(),yy.ravel(),intrinsics).astype(np.float32).reshape(height,width,3)
            lut.setflags(write=False); _ray_cache[key]=lut
            if len(_ray_cache)>8: _ray_cache.popitem(last=False)
        else: _ray_cache.move_to_end(key)
    return np.take(lut.reshape(-1,3),ys*width+xs,axis=0)


def extract_green_table_points(bgr, depth_mm, intrinsics, T_base_cam, workspace_min, workspace_max, table_z=0., max_points=None, stride=1):
    """Return base-frame table intersections, cleaned image mask, and view center."""
    bgr=np.asarray(bgr); depth=np.asarray(depth_mm); transform=np.asarray(T_base_cam,dtype=float)
    lo=np.asarray(workspace_min,dtype=float); hi=np.asarray(workspace_max,dtype=float)
    if bgr.ndim!=3 or bgr.shape[2]!=3 or depth.shape!=bgr.shape[:2] or transform.shape!=(4,4) or not np.isfinite(transform).all() or lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise PerceptionError('invalid RGB-D input')
    if type(stride) is not int or stride<1: raise PerceptionError('invalid stride')
    sampled=bgr[::stride,::stride]; sampled_depth=depth[::stride,::stride]
    mask=cv2.inRange(cv2.cvtColor(sampled,cv2.COLOR_BGR2HSV),np.array([38,110,50],np.uint8),np.array([88,255,255],np.uint8))>0
    mask &= np.isfinite(sampled_depth) & (sampled_depth>0)
    sy,sx=np.nonzero(mask); ys=sy*stride; xs=sx*stride
    if not len(xs):
        return np.empty((0,3),dtype=float),np.zeros(depth.shape,np.uint8),None
    rays=_camera_rays(xs,ys,intrinsics) @ transform[:3,:3].T
    measured=rays*(depth[ys,xs,None]/1000.)+transform[:3,3]
    with np.errstate(divide='ignore',invalid='ignore'):
        distance=(table_z+.006-transform[2,3])/rays[:,2]
        points=rays*distance[:,None]+transform[:3,3]
    valid=(np.isfinite(points).all(axis=1) & (distance>0) & (measured[:,2]>=table_z-.035) & (measured[:,2]<=table_z+.055) &
           (points[:,0]>=lo[0]) & (points[:,0]<=hi[0]) & (points[:,1]>=lo[1]) & (points[:,1]<=hi[1]))
    small=np.zeros(sampled_depth.shape,np.uint8); small[sy[valid],sx[valid]]=255
    small=cv2.morphologyEx(small,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    selected=valid & (small[sy,sx]!=0)
    binary=np.zeros(depth.shape,np.uint8); binary[::stride,::stride]=small
    pts=points[selected]
    if max_points is not None and len(pts)>max_points/(stride*stride): raise PerceptionError('green point count exceeds view limit')
    center=np.median(pts[:,:2],axis=0).tolist() if len(pts) else None
    return pts,binary,center


def detect_cable_from_views(views, workspace_min, workspace_max, table_z=0., hint_xy=None, grid_res_m=.002):
    """Fuse named views of extracted ``pts`` and their independent ``center``."""
    lo=np.asarray(workspace_min,dtype=float); hi=np.asarray(workspace_max,dtype=float)
    if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or np.any(lo[:2]>=hi[:2]) or not np.isfinite(grid_res_m) or not .0005<=grid_res_m<=.02:
        raise PerceptionError('invalid occupancy grid')
    size=np.ceil((hi[:2]-lo[:2])/grid_res_m).astype(int)
    if np.prod(size)>4000000: raise PerceptionError('occupancy grid too large')
    grid=np.zeros((size[1],size[0]),np.uint8); centers={}; contributed=[]
    for view in views:
        name=view['name']; pts=np.asarray(view['pts'],dtype=float)
        if pts.ndim!=2 or pts.shape[1]!=3 or not np.isfinite(pts).all(): raise PerceptionError('invalid view points')
        valid=pts[(pts[:,0]>=lo[0]) & (pts[:,0]<=hi[0]) & (pts[:,1]>=lo[1]) & (pts[:,1]<=hi[1])]
        centers[name]=view.get('center') if len(valid) else None
        if len(valid):
            idx=np.minimum(((valid[:,:2]-lo[:2])/grid_res_m).astype(int),size-1)
            grid[idx[:,1],idx[:,0]]=255; contributed.append(name)
    grid=cv2.morphologyEx(grid,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    count,labels,stats,_=cv2.connectedComponentsWithStats(grid)
    candidates=[]
    for i in range(1,count):
        if stats[i,cv2.CC_STAT_AREA]<5: continue
        ys,xs=np.nonzero(labels==i)
        xy=lo[:2]+(np.column_stack((xs,ys))+.5)*grid_res_m
        xy=np.minimum(xy,hi[:2])
        mean=np.median(xy,axis=0); _,_,vh=np.linalg.svd(xy-mean,full_matrices=False)
        projection=(xy-mean)@vh[0]; extent=np.percentile(projection,[15,85])
        local=xy[np.abs(projection-np.mean(extent))<=max(.025,.25*(extent[1]-extent[0]))]
        if len(local)<5: continue
        _,_,axis=np.linalg.svd(local-np.mean(local,axis=0),full_matrices=False)
        yaw=float(np.arctan2(axis[0,1],axis[0,0])); center=np.median(local,axis=0)
        candidates.append((np.mean(xy,axis=0),{'point_xyz_m':[float(center[0]),float(center[1]),float(table_z+.006)],'tangent_yaw':yaw,'grasp_yaw':yaw+np.pi/2,
                       'point_count':int(len(xy)),'segmentation':'green','grid_mask':(labels==i).astype(np.uint8)*255}))
    if not candidates: raise PerceptionError('no cable in occupancy grid')
    hint=None if hint_xy is None else np.asarray(hint_xy,dtype=float)
    if hint is not None and (hint.shape!=(2,) or not np.isfinite(hint).all()): raise PerceptionError('invalid tracking hint')
    selected=min(candidates,key=lambda c:np.linalg.norm(c[0]-hint)) if hint is not None else max(candidates,key=lambda c:c[1]['point_count'])
    result=selected[1]; result.update(detection_source='union' if len(set(contributed))>1 else contributed[0],top_raw_xy=centers.get('top'),wrist_raw_xy=centers.get('wrist'))
    return result


def detect_cable(bgr, depth_mm, intrinsics, T_base_cam, workspace_min, workspace_max, table_z=0., hint_xy=None, allow_foreground_fallback=True):
    bgr = np.asarray(bgr); depth_mm = np.asarray(depth_mm)
    T = np.asarray(T_base_cam, dtype=float)
    lo = np.asarray(workspace_min, dtype=float); hi = np.asarray(workspace_max, dtype=float)
    if bgr.ndim != 3 or bgr.shape[2] != 3 or depth_mm.shape != bgr.shape[:2] or T.shape != (4, 4):
        raise PerceptionError('invalid RGB-D input')
    if not np.isfinite(T).all() or not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise PerceptionError('invalid transform or workspace')
    hint=None if hint_xy is None else np.asarray(hint_xy,dtype=float)
    if hint is not None and (hint.shape!=(2,) or not np.isfinite(hint).all()):
        raise PerceptionError('invalid tracking hint')
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    green = cv2.inRange(hsv, np.array([38, 110, 50], np.uint8), np.array([88, 255, 255], np.uint8)) > 0
    # A fallback is deliberately conservative: depth and workspace still have to agree.
    masks=[('green',green)]
    if allow_foreground_fallback:
        masks.append(('foreground',(hsv[:, :, 2] > 55) & (hsv[:, :, 1] > 20)))
    for label, mask in masks:
        mask &= np.isfinite(depth_mm) & (depth_mm > 0)
        ys, xs = np.nonzero(mask)
        if len(xs) < 30: continue
        rays = _camera_rays(xs, ys, intrinsics) @ T[:3, :3].T
        measured = rays * (depth_mm[ys, xs, None] / 1000.) + T[:3, 3]
        if label == 'green':
            with np.errstate(divide='ignore', invalid='ignore'):
                distance = (table_z + .006 - T[2, 3]) / rays[:, 2]
                pts = rays * distance[:, None] + T[:3, 3]
            valid = (np.isfinite(pts).all(axis=1) & (distance > 0) &
                     (measured[:, 2] >= table_z - .035) & (measured[:, 2] <= table_z + .055))
        else:
            pts = measured
            valid = (pts[:, 2] >= table_z + .002) & (pts[:, 2] <= table_z + .045)
        valid &= ((pts[:, 0] >= lo[0]) & (pts[:, 0] <= hi[0]) &
                  (pts[:, 1] >= lo[1]) & (pts[:, 1] <= hi[1]))
        binary = np.zeros(depth_mm.shape, np.uint8); binary[ys[valid], xs[valid]] = 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
        if count <= 1: continue
        components=([i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=30]
                    if label=='green' and hint is not None else [1+np.argmax(stats[1:,cv2.CC_STAT_AREA])])
        candidates=[]
        for component in components:
            selected = valid & (labels[ys, xs] == component)
            if np.count_nonzero(selected) < 30: continue
            component_pts = pts[selected]; xy_pixels = np.column_stack((xs[selected], ys[selected]))
            mean = np.median(component_pts[:, :2], axis=0)
            _, _, vh = np.linalg.svd(component_pts[:, :2] - mean, full_matrices=False)
            axis = vh[0]; projection = (component_pts[:, :2] - mean) @ axis
            extent = np.percentile(projection, [15, 85])
            central = np.abs(projection - np.mean(extent)) <= max(.025, .25 * (extent[1] - extent[0]))
            if np.count_nonzero(central) < 10: continue
            local = component_pts[central]; pixel = np.median(xy_pixels[central], axis=0).astype(int)
            _, _, local_v = np.linalg.svd(local[:, :2] - np.mean(local[:, :2], axis=0), full_matrices=False)
            tangent = float(np.arctan2(local_v[0, 1], local_v[0, 0]))
            result={'point_xyz_m': np.median(local, axis=0).tolist(), 'pixel_xy': pixel.tolist(),
                    'tangent_yaw': tangent, 'grasp_yaw': tangent + np.pi/2,
                    'point_count': int(len(component_pts)), 'thickness_m': float(np.ptp(local[:, 2])),
                    'confidence': min(1., len(component_pts) / 500.), 'segmentation': label,
                    'mask': (labels == component).astype(np.uint8) * 255}
            candidates.append(result)
        if candidates:
            return min(candidates,key=lambda c:np.linalg.norm(np.asarray(c['point_xyz_m'][:2])-hint)) if label=='green' and hint is not None else candidates[0]
    raise PerceptionError('no sufficiently large cable candidate in the workspace height band')
