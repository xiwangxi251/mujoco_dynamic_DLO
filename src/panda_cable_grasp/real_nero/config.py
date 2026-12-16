from dataclasses import dataclass, fields
from pathlib import Path
import math
import yaml

@dataclass(frozen=True)
class SiteConfig:
    read_only: bool
    can_interface: str
    channel: int
    bitrate: int
    send_mode: str
    speed_percent: int
    velocity_rad_s: float
    acceleration_rad_s2: float
    tracking_tol_rad: float
    feedback_timeout_s: float
    tcp_offset_m_rad: list[float]
    open_width_m: float
    gripper_speed_m_s: float
    gripper_force_n: float
    joint_min_rad: list[float]
    joint_max_rad: list[float]
    joint_margin_rad: float
    workspace_min_m: list[float]
    tcp_min: list[float]
    workspace_max_m: list[float]
    tcp_max: list[float]
    table_min_z_m: float
    tcp_reviewed: bool
    workspace_reviewed: bool
    joint_limits_reviewed: bool
    stopping_test_passed: bool
    calibration_reviewed: bool
    estop_file: str
    top_serial: str
    top_fps: int
    top_intrinsics_reference: list[float]
    wrist_serial: str
    wrist_fps: int
    wrist_intrinsics_reference: list[float]
    extrinsics_note: str
    wrist_calibration_reviewed: bool
    table_z_m: float
    top_calibration_date: str
    top_consistency_mm: float
    top_consistency_deg: float
    top_leave_one_out_mm: float
    ready_pose_q_rad: list[float]
    T_base_cam: list[list[float]]
    T_flange_wrist: list[list[float]] | None = None
    wrist_calibration_date: str = ''
    can_serial: str | None = None
    driver_can_serial: str | None = None

    def __post_init__(self):
        for name in ('read_only','tcp_reviewed','workspace_reviewed','joint_limits_reviewed','stopping_test_passed','calibration_reviewed','wrist_calibration_reviewed'):
            if type(getattr(self,name)) is not bool: raise ValueError(f'{name} must be boolean')
        for name,n in [('tcp_offset_m_rad',6),('joint_min_rad',7),('joint_max_rad',7),('workspace_min_m',3),('workspace_max_m',3),('tcp_min',3),('tcp_max',3),('top_intrinsics_reference',4),('wrist_intrinsics_reference',4),('ready_pose_q_rad',7)]:
            v=getattr(self,name)
            if not isinstance(v,list) or len(v)!=n or any(type(x) not in (int,float) or not math.isfinite(x) for x in v): raise ValueError(f'invalid {name}')
        for name in ('velocity_rad_s','acceleration_rad_s2','tracking_tol_rad','feedback_timeout_s','gripper_speed_m_s','joint_margin_rad'):
            v=getattr(self,name)
            if type(v) not in (int,float) or not math.isfinite(v) or v<=0: raise ValueError(f'invalid {name}')
        import numpy as np
        T=np.asarray(self.T_base_cam,dtype=float)
        if T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(T[:3,:3]),1,atol=1e-5): raise ValueError('invalid T_base_cam')
        if self.T_flange_wrist is not None:
            W=np.asarray(self.T_flange_wrist,dtype=float)
            if W.shape!=(4,4) or not np.isfinite(W).all() or not np.allclose(W[3],[0,0,0,1]) or not np.allclose(W[:3,:3].T@W[:3,:3],np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(W[:3,:3]),1,atol=1e-5): raise ValueError('invalid T_flange_wrist')
        if not isinstance(self.wrist_calibration_date,str): raise ValueError('invalid wrist calibration date')
        for serial_field in ('can_serial','driver_can_serial'):
            sv=getattr(self,serial_field)
            if sv is not None and (not isinstance(sv,str) or not sv.strip()): raise ValueError(f'invalid {serial_field}')
        if not all(type(v) in (int,float) and math.isfinite(v) and v>=0 for v in (self.top_consistency_mm,self.top_consistency_deg,self.top_leave_one_out_mm)): raise ValueError('invalid calibration residuals')
        if not math.isfinite(self.table_z_m) or not isinstance(self.top_calibration_date,str): raise ValueError('invalid calibration metadata')
        if self.tcp_min!=self.workspace_min_m or self.tcp_max!=self.workspace_max_m: raise ValueError('TCP and workspace bounds disagree')
        if self.velocity_rad_s>2.50 or self.bitrate!=1000000 or self.can_interface!='gs_usb' or self.send_mode!='move_js': raise ValueError('invalid robot configuration')
        if type(self.channel) is not int or self.channel<0 or type(self.speed_percent) is not int or not 1<=self.speed_percent<=100: raise ValueError('invalid CAN channel or speed')
        if not 0<=self.open_width_m<=.075 or not .5<=self.gripper_force_n<=2: raise ValueError('invalid gripper')
        if self.top_fps not in (30,60) or self.wrist_fps!=30: raise ValueError('invalid camera fps')
        if any(a+2*self.joint_margin_rad>=b for a,b in zip(self.joint_min_rad,self.joint_max_rad)) or any(a>=b for a,b in zip(self.workspace_min_m,self.workspace_max_m)): raise ValueError('invalid limits')
        if not all(isinstance(getattr(self,k),str) and getattr(self,k) for k in ('estop_file','top_serial','wrist_serial','extrinsics_note')) or not math.isfinite(self.table_min_z_m): raise ValueError('invalid site data')

def load_config(path=None):
    if path is None: path=Path(__file__).resolve().parents[3]/'configs'/'real_nero_site_local.yaml'
    with open(path,encoding='utf-8-sig') as f: data=yaml.safe_load(f)
    optional={'T_flange_wrist','wrist_calibration_date','can_serial','driver_can_serial'}
    if not isinstance(data,dict) or set(data)-{f.name for f in fields(SiteConfig)} or ({f.name for f in fields(SiteConfig)}-optional)-set(data): raise ValueError('missing or unknown configuration fields')
    return SiteConfig(**data)
