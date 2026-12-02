"""Quintic single-axis motion samples; velocity and acceleration are bounded."""
import math

def plan_jog(q_start, joint, delta, *, dt=0.02, max_vel=0.06, max_accel=0.10):
    if len(q_start)!=7 or any(not math.isfinite(float(q)) for q in q_start): raise ValueError('invalid start')
    if type(joint) is not int or not 1<=joint<=7: raise ValueError('joint must be 1..7')
    if not math.isfinite(delta) or abs(delta)>0.05: raise ValueError('delta exceeds 0.05 rad')
    if not math.isfinite(dt) or dt<=0 or not 0<max_vel<=0.08 or not 0<max_accel<=0.15: raise ValueError('invalid trajectory limits')
    duration=max(dt,1.875*abs(delta)/max_vel,math.sqrt(5.774*abs(delta)/max_accel))
    steps=max(1,math.ceil(duration/dt)); duration=steps*dt
    result=[]
    for i in range(steps+1):
        u=i/steps; blend=10*u**3-15*u**4+6*u**5
        q=list(q_start); q[joint-1]=q_start[joint-1]+delta*blend; result.append(q)
    return result, duration
