"""Train a masked high-level PPO and a target-conditioned low-level PPO."""
import argparse
from collections import deque
from dataclasses import dataclass
import datetime as dt
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch
from torch.nn import functional as F
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from joint_selector_env import MACRO, SCENES, LOW_GAMMA, available_seeds, recording, worker
from panda_cable_grasp.rl.adaptive_scene_sampling import adaptive_scene_weight_target, cap_scene_weight_changes

OUT = recording.OUT
HIGH_GAMMA = .995
GAE = .95
WEIGHT_INTERVAL = 100_000
TARGET_KL = .01


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def receive(pipe):
    if not pipe.poll(600):
        raise TimeoutError('Joint PPO worker missed its response deadline')
    state,result = pipe.recv()
    if state!='ok':
        raise RuntimeError(result)
    return result


@dataclass
class Transition:
    obs: np.ndarray
    action: object
    value: float
    logp: float
    reward: float
    done: bool
    mask: np.ndarray | None = None
    duration: float = 1.
    policy_active: bool = True


def make_batch(trajectories, bootstrap, gamma):
    samples,advantages = [],[]
    for sequence,final_value in zip(trajectories,bootstrap):
        next_value,gae = final_value,0.
        advantages_one = []
        for step in reversed(sequence):
            ongoing = not step.done
            discount = gamma ** step.duration
            delta = step.reward+discount*next_value*ongoing-step.value
            gae = delta+discount*GAE**step.duration*ongoing*gae
            advantages_one.append(gae)
            next_value = step.value
        samples.extend(sequence)
        advantages.extend(reversed(advantages_one))
    adv = torch.tensor(advantages,dtype=torch.float32)
    return dict(obs=torch.from_numpy(np.stack([x.obs for x in samples])),
        actions=torch.as_tensor(np.stack([x.action for x in samples])),
        old_logp=torch.tensor([x.logp for x in samples],dtype=torch.float32),
        returns=adv+torch.tensor([x.value for x in samples],dtype=torch.float32),
        adv=adv, masks=None if samples[0].mask is None else np.stack([x.mask for x in samples]),
        policy_active=torch.tensor([step.policy_active for step in samples], dtype=torch.bool))


class Learner:
    def __init__(self, policy, lr, batch_size, entropy):
        self.policy = policy
        self.lr = lr
        self.batch_size = batch_size
        self.entropy = entropy
        self.kl_streak = 0
        self.updates = 0

    def state(self):
        return dict(policy=self.policy.state_dict(),optimizer=self.policy.optimizer.state_dict(),
                    lr=self.lr,kl_streak=self.kl_streak,updates=self.updates)

    def restore(self,state):
        self.policy.load_state_dict(state['policy'])
        self.policy.optimizer.load_state_dict(state['optimizer'])
        self.lr,self.kl_streak,self.updates = state['lr'],state['kl_streak'],state['updates']

    def update(self, trajectories, bootstrap, gamma):
        data = make_batch(trajectories,bootstrap,gamma)
        net = self.policy
        net.set_training_mode(True)
        for group in net.optimizer.param_groups:
            group['lr'] = self.lr
        size = len(data['obs'])
        stopped = False
        max_kl = 0.
        optimizer_steps = 0
        for _ in range(5):
            for ids in torch.randperm(size).split(self.batch_size):
                if len(ids)<2:
                    continue
                args = {}
                if data['masks'] is not None:
                    args['action_masks'] = data['masks'][ids.numpy()]
                value,logp,entropy = net.evaluate_actions(data['obs'][ids],data['actions'][ids],**args)
                delta = logp-data['old_logp'][ids]
                active = data['policy_active'][ids]
                actor_delta = delta[active]
                if optimizer_steps==0 and active.any() and actor_delta.detach().abs().max().item()>1e-4:
                    raise ValueError('Sample log probabilities do not match the rollout policy')
                ratio = actor_delta.exp()
                with torch.no_grad():
                    kl = ((ratio-1)-actor_delta).mean().item() if active.any() else 0.
                if not np.isfinite(kl):
                    raise ValueError('Non-finite PPO KL')
                max_kl = max(kl,max_kl)
                if kl>1.5*TARGET_KL:
                    stopped = True
                    break
                policy_loss = torch.zeros((), device=value.device)
                entropy_bonus = torch.zeros((), device=value.device)
                if active.any():
                    advantage = data['adv'][ids][active]
                    if len(advantage)>1:
                        advantage = (advantage-advantage.mean())/(advantage.std()+1e-8)
                    policy_loss = -torch.minimum(advantage*ratio,advantage*ratio.clamp(.8,1.2)).mean()
                    entropy_bonus = entropy[active].mean()
                loss = policy_loss+.5*F.mse_loss(value.flatten(),data['returns'][ids])-self.entropy*entropy_bonus
                net.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),.5,error_if_nonfinite=True)
                net.optimizer.step()
                optimizer_steps += 1
            if stopped:
                break
        self.kl_streak = self.kl_streak+1 if stopped else 0
        if self.kl_streak==3:
            self.lr = max(1e-5,self.lr*.5)
            self.kl_streak = 0
        self.updates += 1
        net.set_training_mode(False)
        return dict(samples=size,max_kl=max_kl,early_stop=stopped,optimizer_steps=optimizer_steps,
                    learning_rate=self.lr,updates=self.updates)


def clone_teacher(policy, demos):
    obs,mask,action = zip(*demos)
    obs = torch.from_numpy(np.stack(obs))
    mask = np.stack(mask)
    action = torch.as_tensor(action,dtype=torch.int64)
    if len(set(action.tolist()))<2:
        raise ValueError('Demonstrations have no target-selection examples')
    optimizer = torch.optim.Adam(policy.parameters(),lr=3e-4)
    policy.set_training_mode(True)
    for _ in range(5):
        for ids in torch.randperm(len(obs)).split(256):
            distribution = policy.get_distribution(obs[ids],action_masks=mask[ids.numpy()])
            loss = -distribution.log_prob(action[ids]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(),.5,error_if_nonfinite=True)
            optimizer.step()
    policy.set_training_mode(False)


class Trainer:
    def __init__(self,args):
        self.args = args
        self.steps = self.upper_steps = self.episodes = self.demo_steps = 0
        self.weights = np.full(len(SCENES),1/len(SCENES))
        self.rates = {name:.5 for name in SCENES}
        self.recent = {name:deque(maxlen=100) for name in SCENES}
        self.next_mix = WEIGHT_INTERVAL
        self.last_status = 0.
        self.last_stats = {}
        self.started_at = stamp()
        self.last_save = 0
        self.procs,self.pipes = [],[]
        self.ckpt = OUT/'joint_checkpoint.pt'
        self.resumed_steps = 0
        self.session_started = time.monotonic()
        self.last_collection = {}
        self.action_rng = [torch.Generator().manual_seed(args.seed+1_000_003*(i+1)).get_state()
                           for i in range(args.workers)]

    def status(self,stage,force=False,**details):
        now = time.monotonic()
        if not force and now-self.last_status<10.:
            return
        self.last_status = now
        record = dict(status='complete' if stage=='complete' else 'running',stage=stage,
            started_at=self.started_at,heartbeat_at=stamp(),lower_steps=self.steps,
            budget=self.args.steps,freeze_until=self.args.freeze,upper_steps=self.upper_steps,
            completed_training_episodes=self.episodes,demo_steps=self.demo_steps,workers=self.args.workers,
            sampler=self.args.sampler,last_collection=self.last_collection,
            resumed_lower_steps=self.resumed_steps,session_lower_steps=self.steps-self.resumed_steps,
            session_fps=(self.steps-self.resumed_steps)/max(1.,time.monotonic()-self.session_started),
            scene_family=recording.INPUT.get('scene_family'),scene_names=list(SCENES),
            scene_weights=dict(zip(SCENES,self.weights)),
            recent_training={n:dict(episodes=len(rows),successes=sum(x['success'] for x in rows),
                regrasp_successes=sum(x['regrasp_success'] for x in rows),
                all_outside_episodes=sum(x.get('all_outside',0) for x in rows),
                boundary_return_mean=float(np.mean([x.get('boundary_return',0.) for x in rows])) if rows else 0.)
                for n,rows in self.recent.items()},
            last_update=self.last_stats)
        recording.save(OUT/'training_status.json',record | details)

    def save(self):
        temporary = self.ckpt.with_suffix('.tmp')
        state = dict(upper=self.high.state(),lower=self.low.state(),steps=self.steps,upper_steps=self.upper_steps,
            episodes=self.episodes,demo_steps=self.demo_steps,weights=self.weights,
            rates=self.rates,recent={n:list(rows) for n,rows in self.recent.items()},next_mix=self.next_mix,
            torch_rng=torch.get_rng_state(),config=vars(self.args)|{'resume':False})
        state.update(scene_names=list(SCENES),scene_family=recording.INPUT.get('scene_family'))
        state['action_rng'] = self.action_rng
        torch.save(state,temporary)
        temporary.replace(self.ckpt)
        self.last_save = self.steps

    def restore(self,state):
        expected = vars(self.args)|{'resume':False}
        saved_config = dict(state['config'])
        saved_config.pop('sampler',None)
        expected.pop('sampler',None)
        assert saved_config==expected
        saved_scenes = tuple(state.get('scene_names',state['recent']))
        if saved_scenes != SCENES:
            raise ValueError('Checkpoint scenes differ. Migrate with migrate_joint_scene_family.py before resuming.')
        for name in ('steps','upper_steps','episodes','demo_steps','weights','rates','next_mix'):
            setattr(self,name,state[name])
        for name,rows in state['recent'].items():
            self.recent[name].extend(rows)
        self.high.restore(state['upper'])
        self.low.restore(state['lower'])
        torch.set_rng_state(state['torch_rng'])
        self.last_save = self.steps
        self.resumed_steps = self.steps
        self.session_started = time.monotonic()
        self.action_rng = state.get('action_rng',[
            torch.Generator().manual_seed(self.args.seed+self.steps+1_000_003*(i+1)).get_state()
            for i in range(self.args.workers)])
        if len(self.action_rng)!=len(self.pipes):
            raise ValueError('Checkpoint action RNG count differs from worker count')

    def spawn(self, low_policy, assignments, offset):
        context = mp.get_context('spawn')
        for i in range(self.args.workers):
            local,remote = context.Pipe()
            proc = context.Process(target=worker,args=(remote,low_policy,i,self.args.seed+offset,
                self.weights,assignments[i][0] if assignments[i] else None),daemon=True)
            proc.start()
            remote.close()
            self.procs.append(proc)
            self.pipes.append(local)
        self.obs = [receive(pipe) for pipe in self.pipes]

    def demo(self,assignments):
        demonstrations = []
        demo_episodes = {name:0 for name in SCENES}
        while any(assignments):
            ids = [i for i,queue in enumerate(assignments) if queue]
            for i in ids:
                queue = assignments[i]
                self.pipes[i].send(('step',(0,MACRO,False,self.weights,queue[min(1,len(queue)-1)])))
            for i in ids:
                result,following = receive(self.pipes[i])
                used,_,done,row,_,_,teacher = result
                obs,mask = self.obs[i]
                if mask.sum()>1:
                    demonstrations.append((obs,mask,teacher))
                self.obs[i] = following
                self.demo_steps += used
                if done:
                    assert row['scene']==assignments[i].pop(0)
                    demo_episodes[row['scene']] += 1
            self.status('demonstrations',demo_episodes=demo_episodes)
        clone_teacher(self.high.policy,demonstrations)
        recording.save(OUT/'demonstrations.json',dict(episodes=demo_episodes,
            simulation_control_steps=self.demo_steps,labels=len(demonstrations),finished_at=stamp()))
        for pipe in self.pipes:
            pipe.send(('reset',(self.weights,)))
        self.obs = [receive(pipe) for pipe in self.pipes]

    def update_weights(self):
        if self.upper_steps<self.next_mix or min(map(len,self.recent.values()))<100:
            return
        before = self.weights.tolist()
        self.rates = {n:.75*self.rates[n]+.25*sum(x['success'] for x in rows)/len(rows)
                      for n,rows in self.recent.items()}
        desired = adaptive_scene_weight_target(SCENES,self.rates)
        current = dict(zip(SCENES,self.weights))
        after = cap_scene_weight_changes(current,desired,.03)
        self.weights = np.array([after[n] for n in SCENES])
        self.next_mix = (self.upper_steps//WEIGHT_INTERVAL+1)*WEIGHT_INTERVAL
        with (OUT/'sampling_updates.jsonl').open('a',encoding='utf-8') as log:
            log.write(json.dumps(dict(lower_steps=self.steps,upper_steps=self.upper_steps,previous=before,weights=after,success_ema=self.rates))+'\n')

    def high_action(self, worker_id):
        observation,mask = self.obs[worker_id]
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.set_rng_state(self.action_rng[worker_id])
            action,value,logp = self.high.policy(torch.from_numpy(observation[None]),action_masks=mask[None])
            self.action_rng[worker_id] = torch.get_rng_state()
        return int(action.item()),float(value.item()),float(logp.item())

    def collect_sync(self,boundary,lower_updates,episode_log):
        high_data = [[] for _ in self.pipes]
        low_data = [[] for _ in self.pipes]
        low_last = np.zeros(len(self.pipes))
        net = self.high.policy
        for _ in range(self.args.rollout_windows):
            budget = boundary-self.steps
            if budget<=0:
                break
            limits = [min(MACRO,budget-i*MACRO) for i in range(len(self.pipes)) if i*MACRO<budget]
            obs,mask = zip(*self.obs[:len(limits)])
            choices = [self.high_action(i) for i in range(len(limits))]
            for i,limit in enumerate(limits):
                self.pipes[i].send(('step',(choices[i][0],limit,lower_updates,self.weights,None)))
            for i in range(len(limits)):
                result,following = receive(self.pipes[i])
                used,reward,done,row,lower,next_low,_ = result
                self.steps += used
                self.upper_steps += 1
                action,value,logp = choices[i]
                high_data[i].append(Transition(obs[i],action,value,logp,reward,done,mask[i]))
                if lower_updates:
                    assert len(lower)==used
                    low_data[i].extend(Transition(*item) for item in lower)
                    low_last[i] = next_low
                self.obs[i] = following
                if done:
                    self.episodes += 1
                    self.recent[row['scene']].append(row)
                    episode_log.write(json.dumps(row|dict(lower_steps=self.steps,upper_steps=self.upper_steps,
                        phase='joint' if lower_updates else 'upper_only'))+'\n')
            self.status('joint' if lower_updates else 'upper_only')
        episode_log.flush()
        with torch.no_grad():
            last_high = net.predict_values(torch.from_numpy(np.stack([o for o,_ in self.obs]))).flatten().numpy()
        return high_data,last_high,low_data,low_last

    def collect_async(self,boundary,lower_updates,episode_log):
        count = len(self.pipes)
        target = min(MACRO*self.args.rollout_windows*count,boundary-self.steps)
        quotas = np.full(count,target//count,dtype=np.int64)
        quotas[:target%count] += 1
        completed = np.zeros(count,dtype=np.int64)
        high_data = [[] for _ in self.pipes]
        low_data = [[] for _ in self.pipes]
        low_last = np.zeros(count)
        pending = {}
        maximum_lead = 0
        last_progress = time.monotonic()

        def dispatch(worker_id):
            limit = min(MACRO,int(quotas[worker_id]-completed[worker_id]))
            if limit:
                observation,mask = self.obs[worker_id]
                action,value,logp = self.high_action(worker_id)
                pipe = self.pipes[worker_id]
                pending[pipe] = worker_id,limit,observation,mask,action,value,logp
                pipe.send(('step',(action,limit,lower_updates,self.weights,None)))

        for worker_id in range(count):
            dispatch(worker_id)
        while pending:
            ready = wait(list(pending),timeout=1.)
            if not ready:
                if any(not process.is_alive() for process in self.procs):
                    raise RuntimeError('An asynchronous joint PPO worker exited')
                if time.monotonic()-last_progress>600:
                    raise TimeoutError('Asynchronous joint PPO made no progress')
            for pipe in ready:
                worker_id,limit,observation,mask,action,value,logp = pending.pop(pipe)
                result,following = receive(pipe)
                used,reward,done,row,lower,next_low,_ = result
                if not 1<=used<=limit or (lower_updates and len(lower)!=used):
                    raise ValueError('Joint PPO worker returned an invalid sample count')
                completed[worker_id] += used
                self.steps += used
                self.upper_steps += 1
                high_data[worker_id].append(Transition(observation,action,value,logp,reward,done,mask))
                if lower_updates:
                    low_data[worker_id].extend(Transition(*item) for item in lower)
                    low_last[worker_id] = next_low
                self.obs[worker_id] = following
                if done:
                    self.episodes += 1
                    self.recent[row['scene']].append(row)
                    episode_log.write(json.dumps(row|dict(lower_steps=self.steps,upper_steps=self.upper_steps,
                        worker_id=worker_id,phase='joint' if lower_updates else 'upper_only'))+'\n')
                last_progress = time.monotonic()
                maximum_lead = max(maximum_lead,int(completed.max()-completed.min()))
                dispatch(worker_id)
            self.status('joint' if lower_updates else 'upper_only')
        if not np.array_equal(completed,quotas):
            raise AssertionError('Joint PPO fixed worker quotas were not fulfilled')
        episode_log.flush()
        with torch.no_grad():
            last_high = self.high.policy.predict_values(torch.from_numpy(np.stack([o for o,_ in self.obs]))).flatten().numpy()
        self.last_collection = dict(worker_quotas=quotas.tolist(),worker_samples=completed.tolist(),
                                    maximum_worker_lead_steps=maximum_lead)
        return high_data,last_high,low_data,low_last

    def collect(self,boundary,lower_updates,episode_log):
        started = time.monotonic()
        previous = self.steps
        self.last_collection = {}
        collect = self.collect_async if self.args.sampler=='async_fixed_quota' else self.collect_sync
        result = collect(boundary,lower_updates,episode_log)
        elapsed = time.monotonic()-started
        self.last_collection.update(sampler=self.args.sampler,physical_steps=self.steps-previous,
                                    sampling_seconds=elapsed,sampling_fps=(self.steps-previous)/elapsed,
                                    worker_samples=[len(sequence) for sequence in result[2]] if lower_updates
                                    else self.last_collection.get('worker_samples',[]))
        return result

    def run(self):
        assert len(SCENES)==7 and len(available_seeds())>0
        assert 0<self.args.freeze<self.args.steps
        assert recording.sha(recording.CHECKPOINT)==recording.MODEL_SHA
        torch.set_num_threads(1)
        torch.manual_seed(self.args.seed)
        self.status('starting',force=True)
        old = torch.load(self.ckpt,weights_only=False,map_location='cpu') if self.args.resume else None
        if old is None and self.ckpt.exists():
            raise FileExistsError(self.ckpt)
        lower = recording.load_policy()
        low_policy = lower.policy
        low_policy.set_training_mode(False)
        if old:
            low_policy.load_state_dict(old['lower']['policy'])
        low_policy.share_memory()
        demo_list = list(SCENES)*self.args.demo_per_scene if old is None else []
        assignments = [demo_list[i::self.args.workers] for i in range(self.args.workers)]
        self.spawn(low_policy,assignments,0 if old is None else 2003+old['steps'])
        obs,mask = self.obs[0]
        assert all(o.shape==obs.shape and m.shape==mask.shape for o,m in self.obs)
        upper = MaskableActorCriticPolicy(gym.spaces.Box(-10.,10.,shape=obs.shape,dtype=np.float32),
            gym.spaces.Discrete(len(mask)),lambda _:1e-4,
            net_arch=dict(pi=[256,128],vf=[256,128]),activation_fn=torch.nn.ReLU)
        upper.set_training_mode(False)
        self.high = Learner(upper,1e-4,256,.01)
        self.low = Learner(low_policy,3e-5,512,.001)
        if old:
            self.restore(old)
        else:
            self.demo(assignments)
            self.save()
        log_name = f'training_episodes_from_{self.steps:08d}.jsonl'
        if (OUT/log_name).exists():
            log_name = f'{log_name[:-6]}_resume_{time.time_ns()}.jsonl'
        with (OUT/log_name).open('a',encoding='utf-8') as log:
            while self.steps<self.args.steps:
                joint = self.steps>=self.args.freeze
                boundary = self.args.steps if joint else self.args.freeze
                high,last_h,low,last_l = self.collect(boundary,joint,log)
                self.last_stats = dict(upper=self.high.update(high,last_h,HIGH_GAMMA),
                                       lower=self.low.update(low,last_l,LOW_GAMMA) if joint else None)
                self.update_weights()
                if self.last_save==self.resumed_steps or self.steps-self.last_save>=250_000 or self.steps==boundary or self.low.updates==1:
                    self.save()
                self.status('joint' if joint else 'upper_only',force=True)
                print(json.dumps(dict(lower_steps=self.steps,upper_steps=self.upper_steps,phase='joint' if joint else 'upper_only',
                                      completed_episodes=self.episodes,**self.last_stats)),flush=True)
        assert self.steps==self.args.steps and self.low.updates>0
        upper.save(OUT/'upper_policy.pt')
        lower.num_timesteps = recording.MODEL_STEPS+self.steps-self.args.freeze
        lower.joint_selector_training = dict(lower_steps=self.steps,frozen_lower_steps=self.args.freeze,
                                             upper_steps=self.upper_steps,macro=MACRO)
        lower.save(OUT/'lower_policy.zip')
        self.status('complete',force=True,finished_at=stamp())

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(('close',None))
            except (BrokenPipeError,EOFError,OSError):
                pass
        for proc in self.procs:
            proc.join(timeout=5)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        for pipe in self.pipes:
            pipe.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--steps',type=int,default=10_000_000)
    parser.add_argument('--freeze',type=int,default=1_000_000)
    parser.add_argument('--workers',type=int,default=40)
    parser.add_argument('--rollout-windows',type=int,default=32)
    parser.add_argument('--demo-per-scene',type=int,default=15)
    parser.add_argument('--seed',type=int,default=20261110)
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--sampler',choices=['sync','async_fixed_quota'],default='async_fixed_quota')
    args = parser.parse_args()
    runner = Trainer(args)
    try:
        runner.run()
    finally:
        runner.close()


if __name__=='__main__':
    main()
