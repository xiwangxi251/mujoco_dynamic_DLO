import math
import os
import numpy as np
import mujoco
from PIL import Image,ImageDraw,ImageFont

def project(points,m,d,camera):
 cid=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_CAMERA,camera);a=(np.asarray(points)-d.cam_xpos[cid])@d.cam_xmat[cid].reshape(3,3);z=-a[:,2];f=480/math.tan(math.radians(float(m.cam_fovy[cid]))/2)
 return np.column_stack((640+f*a[:,0]/np.maximum(z,1e-9),480-f*a[:,1]/np.maximum(z,1e-9))),z

def annotate(rgb,m,d,camera,row,meta,cable_ids,lines):
 im=Image.fromarray(rgb);draw=ImageDraw.Draw(im,'RGBA');f=ImageFont.truetype(os.environ.get('VIDEO_FONT_FILE','C:/Windows/Fonts/msyh.ttc'),18)
 draw.rectangle((8,8,1272,99),fill=(8,19,31,225));draw.text((18,13),f"PPO {meta['checkpoint_steps']:,}步 | seed {meta['seed']} | t={row['t']:.2f}s | {camera}",font=f,fill='white')
 error='—' if row['grasp_node'] is None else str(abs(row['grasp_node']-meta['goal_node']))
 draw.text((18,43),f"目标 {meta['goal_node']} ±2 | 实际 {row['grasp_node']} | 节点差 {error} | 确认 {row['grasp_confirmed']} | 爪令 {'闭' if row['gripper_closed'] else '张'} | Σr {row['cumulative_reward']:.2f}",font=f,fill=(220,240,255,255))
 draw.text((18,70),"橙色：目标中心  绿色：±2邻域  青色：当前辅助动作扇区（全部高度同XY限制）",font=f,fill=(130,232,255,255))
 if camera=='dynamicvla_opst_camera':
  for line in lines:
   xy,depth=project(line,m,d,camera)
   for k in range(len(xy)-1):
    if depth[k]>.01 and depth[k+1]>.01:draw.line([tuple(xy[k]),tuple(xy[k+1])],fill=(45,220,255,165),width=2)
 ids=list(range(max(0,meta['goal_node']-2),min(len(cable_ids),meta['goal_node']+3)));xy,z=project(d.xpos[np.asarray(cable_ids)[ids]],m,d,camera)
 for n,pt,dep in zip(ids,xy,z):
  x,y=pt
  if dep>.01 and 0<x<1280 and 100<y<960:
   rr=8 if n==meta['goal_node'] else 5;color=(255,170,35,255) if n==meta['goal_node'] else (50,255,140,255);draw.ellipse((x-rr,y-rr,x+rr,y+rr),fill=color,outline='black',width=2)
 if row['grasp_node'] is not None:
  xy,z=project([d.xpos[cable_ids[row['grasp_node']]]],m,d,camera);x,y=xy[0]
  if z[0]>.01:draw.rectangle((x-11,y-11,x+11,y+11),outline=(255,80,160,255),width=3)
 return im
