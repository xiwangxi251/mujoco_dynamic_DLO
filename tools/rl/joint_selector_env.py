"""Simulation workers for joint node selection and target-conditioned grasping."""
from pathlib import Path
import os
import sys
import traceback

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'recording'))
import record_eval7x10 as recording
from panda_cable_grasp.scenarios.registry import MotionType, SCENARIO_FAMILIES, get_scenario

SCENE_FAMILY = os.environ.get('VIDEO_SCENE_FAMILY', recording.INPUT.get('scene_family'))
if SCENE_FAMILY:
    source_family = recording.INPUT.get('scene_family', 'cable_x075_fixed080_collision_v1')
    scene_mapping = dict(zip(SCENARIO_FAMILIES[source_family], SCENARIO_FAMILIES[SCENE_FAMILY], strict=True))
    recording.INPUT = dict(recording.INPUT, scene_family=SCENE_FAMILY, scene_catalog=[
        dict(item, name=scene_mapping[item['name']]) for item in recording.INPUT['scene_catalog']
    ])

SCENES = tuple(item['name'] for item in recording.INPUT['scene_catalog'])
STATIC = {name for name in SCENES if get_scenario(name).motion_type is MotionType.STATIC}
MACRO = 25
SWITCH_COST = .003
LOW_GAMMA = .995


def available_seeds():
    with np.load(recording.TRAIN/'inputs/banks/replay_src_shape_fixed080_collision_v1.npz',
                 allow_pickle=False) as bank:
        seeds = set(map(int,bank['seeds']))
    seeds.difference_update(recording.INPUT['seeds'])
    return sorted(seeds)


def clearance(xyz):
    """Distance to a segment at least 10 cm away in material arc length."""
    vectors = np.diff(xyz,axis=0)
    length = np.linalg.norm(vectors,axis=1)
    axis = vectors/np.maximum(length[:,None],1e-12)
    arc = np.r_[0.,np.cumsum(length)]
    diff = xyz[:,None,:]-xyz[None,:-1,:]
    proj = np.einsum('nki,ki->nk',diff,axis)
    prefix = np.minimum(length,arc[:,None]-.10-arc[:-1])
    suffix = np.maximum(0.,arc[:,None]+.10-arc[:-1])
    lo = np.clip(proj,0.,np.maximum(0.,prefix))
    hi = np.clip(proj,np.minimum(length,suffix),length)
    d1 = np.linalg.norm(diff-lo[...,None]*axis,axis=-1)
    d2 = np.linalg.norm(diff-hi[...,None]*axis,axis=-1)
    d1[prefix<0.] = np.inf
    d2[suffix>length] = np.inf
    return np.minimum(d1,d2).min(axis=1)


class Episode:
    def __init__(self, low, worker, seed):
        self.low = low
        self.rng = np.random.default_rng(seed+109*worker)
        self.seeds = available_seeds()
        self.env = recording.create(self.seeds[0],SCENES[0],cameras=False,scenario_names=SCENES)
        self.env.set_target_selection_phase(2)
        schedule = recording.read(recording.TRAIN/'train/training_config.json')['penalty_ramp_schedule']
        self.env.set_penalty_ramp_progress(recording.MODEL_STEPS,0,schedule)
        assert all(self.env._penalty_ramp_scale(kind)==1. for kind in ('height','safety'))
        self.low.set_training_mode(False)
        self.filter = self.env.base_env.task_success_filter
        self.n = len(self.env.base_env.cable_ids)

    def reset(self, weights, forced_scene=None):
        self.scene = forced_scene if forced_scene is not None else self.rng.choice(SCENES,p=weights)
        self.seed = int(self.rng.choice(self.seeds))
        difficulty = float(self.scene not in STATIC)
        self.env.set_rollout_curriculum(2,(self.scene,),(1.,),{self.scene:difficulty})
        self.obs,info = self.env.reset(seed=self.seed)
        assert info['motion_curriculum_difficulty']==difficulty
        assert len(self.env.base_env.cable_ids)==self.n and self.obs.shape==(109,)
        self.env.base_env.task_success_filter = self.observe_lift
        self.hold = 0.
        self.lifted = False
        self.object_index = None
        self.steps = self.switches = self.choices = 0
        self.window_remainder = 0
        self.ever_held = self.lost_grasp = self.regrasped = False
        self.low_return = self.upper_return = 0.
        self.boundary_return = 0.
        self.all_outside = False
        return self.high_observation()

    def observe_lift(self, lift):
        if lift:
            base = self.env.base_env
            index = int(base._target_object)
            if self.object_index != index:
                self.hold = 0.
                self.object_index = index
            self.hold += float(base.model.opt.timestep)
            self.lifted |= self.hold >= base.config.success_hold_seconds
        else:
            self.hold = 0.
            self.object_index = None
        return self.filter(lift)

    def high_observation(self):
        env = self.env
        base = env.base_env
        xyz = env.data.xpos[base.cable_ids]
        rotation = env.data.xmat[base.hand_id].reshape(3,3)
        tcp = env._grasp_center_position()
        velocity,_ = env._hand_velocity()
        relative = xyz-tcp
        index = np.arange(self.n)
        before = xyz-xyz[np.maximum(0,index-1)]
        after = xyz[np.minimum(self.n-1,index+1)]-xyz
        tangent = before+after
        tangent /= np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-12)
        a,b = np.linalg.norm(before,axis=1),np.linalg.norm(after,axis=1)
        bend = np.arccos(np.clip(np.sum(before*after,axis=1)/np.maximum(a*b,1e-12),-1.,1.))
        curve = np.clip(bend/np.maximum((a+b)*.5*25.,1e-12),0.,1.)
        workspace = env._action_workspace
        r0,r1,a0,a1,_,_ = workspace.cells[0]
        angle = np.deg2rad((a0+a1)/2)
        center = workspace.center+(r0+r1)/2*np.array([np.cos(angle),np.sin(angle)])
        radial = xyz[:,:2]-env.data.body(base.robot_spec.base_body_name).xpos[:2]
        cosine = np.abs(np.sum(tangent[:,:2]*radial,axis=1))/np.maximum(
            np.linalg.norm(tangent[:,:2],axis=1)*np.linalg.norm(radial,axis=1),1e-12)
        angle_error = np.arccos(np.clip(cosine,0.,1.))/(np.pi/2)
        clear = np.minimum(clearance(xyz),.25)
        dist = np.linalg.norm(relative,axis=1)
        center_dist = np.linalg.norm(xyz[:,:2]-center,axis=1)
        inside = env.goal.inside_xy()
        held = env.goal.material_holding()
        locked = env._gripper_closed or held or self.window_remainder>0
        self.mask = np.r_[True,inside & (index!=env.goal.index) & (not locked)]
        self.cost = dist+.05*np.clip(1-clear/.07,0,1)+.02*curve+.02*angle_error+.10*center_dist
        self.inside = inside
        features = np.column_stack((relative@rotation/.5,
            (env._cable_body_velocities()-velocity)@rotation,tangent@rotation,
            dist/.5,clear/.25,curve,angle_error,center_dist/.5,inside,index==env.goal.index))
        context = np.r_[self.obs[84:99],env._gripper_closed,held,self.lost_grasp,
                        self.steps/750.,self.hold/.8]
        obs = np.clip(np.r_[features.ravel(),context],-10.,10.).astype(np.float32)
        return obs,self.mask.copy()

    def teacher_action(self):
        nodes = np.flatnonzero(self.mask[1:])
        if not len(nodes):
            return 0
        best = nodes[self.cost[nodes].argmin()]
        current = self.env.goal.index
        margin = .015 if self.steps else 0.
        return int(best+1) if (not self.inside[current] or self.cost[current]-self.cost[best]>margin) else 0

    def change_target(self, node):
        env = self.env
        env.goal.index = node
        _,distance,tangent,_,_ = env._nearest_graspable_segment(env._grasp_center_position())
        env._previous_distance = distance
        env._nearest_graspable_distance = distance
        _,env._previous_alignment_potential = env._alignment_terms(distance,tangent)
        env.goal._pregrasp_geometry()
        ledger = env.goal.pregrasp_credit
        if not ledger.closed:
            ledger.current = env.goal._selection_potential()
        self.obs = env._observation()

    def advance(self, action, limit, collect_low, demo, deterministic=False, observer=None):
        teacher = self.teacher_action() if demo else None
        action = teacher if demo else action
        assert self.mask[action]
        initial = self.steps==0
        self.choices += int(np.count_nonzero(self.mask)>1)
        if action:
            self.switches += int(not initial)
            self.change_target(action-1)
            if observer is not None:
                observer(None)
        upper_reward = -SWITCH_COST if action and not initial else 0.
        duration = self.window_remainder or MACRO
        ticks = min(limit,duration)
        lower = []
        strict = False
        for tick in range(ticks):
            obs = self.obs
            with torch.no_grad():
                action_t,value,logp = self.low(torch.from_numpy(obs[None]),deterministic=demo or deterministic)
            raw = action_t.numpy()[0]
            self.obs,reward,strict,timeout,info = self.env.step(np.clip(raw,-1.,1.))
            self.boundary_return += float(info.get('reward_contact_boundary', 0.))
            self.all_outside |= not bool(np.any(self.env.goal.inside_xy()))
            self.steps += 1
            done = bool(self.lifted or strict or timeout)
            if strict and not self.lifted:
                raise AssertionError('Target-conditioned success preceded pure lift')
            if self.lifted and not strict and not timeout:
                ledger = self.env.goal.pregrasp_credit
                if not ledger.closed:
                    reward -= LOW_GAMMA*ledger.current
            self.low_return += reward
            held = self.env.goal.material_holding()
            self.lost_grasp |= self.ever_held and not held
            self.regrasped |= self.lost_grasp and held
            self.ever_held |= held
            if collect_low:
                lower.append((obs,raw.copy(),float(value.item()),float(logp.item()),float(reward),done))
            if observer is not None:
                observer(float(reward))
            if done:
                break
        used = tick+1
        self.window_remainder = 0 if done else duration-used
        next_value = 0.
        if collect_low and not done:
            with torch.no_grad():
                next_value = float(self.low.predict_values(torch.from_numpy(self.obs[None])).item())
        upper_reward += float(self.lifted)
        self.upper_return += upper_reward
        metrics = None
        if done:
            metrics = dict(scene=self.scene,seed=self.seed,success=int(self.lifted),strict=int(strict),
                           steps=self.steps,switches=self.switches,choices=self.choices,
                           lost=int(self.lost_grasp),regrasp=int(self.regrasped),
                           regrasp_success=int(self.regrasped and self.lifted),
                           boundary_return=self.boundary_return,all_outside=int(self.all_outside),
                           upper_return=self.upper_return,lower_return=self.low_return)
        return used, upper_reward, done, metrics, lower, next_value, teacher


def worker(pipe, low, worker_id, seed, weights, demo_scene):
    torch.set_num_threads(1)
    torch.manual_seed(seed+1009*worker_id)
    episode = None
    try:
        episode = Episode(low,worker_id,seed)
        pipe.send(('ok',episode.reset(weights,demo_scene)))
        while True:
            command,args = pipe.recv()
            if command=='close':
                return
            if command=='reset':
                answer = episode.reset(*args)
            elif command=='step':
                action,limit,collect_low,weights,forced_scene = args
                demo = forced_scene is not None
                answer = episode.advance(action,limit,collect_low,demo)
                obs = episode.reset(weights,forced_scene) if answer[2] else episode.high_observation()
                answer = answer,obs
            else:
                raise ValueError(command)
            pipe.send(('ok',answer))
    except (EOFError,BrokenPipeError):
        return
    except BaseException:
        pipe.send(('error',traceback.format_exc()))
    finally:
        if episode is not None:
            episode.env.close()
        pipe.close()
