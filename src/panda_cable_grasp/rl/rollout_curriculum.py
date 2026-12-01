"""Result-gated curriculum for the six benchmark-v2 ID scenarios."""
import csv
import json
import time
import zipfile
from collections import deque
from copy import deepcopy
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback
from ..scenarios.registry import CORE_SCENARIO_NAMES, CABLE_MOTION_FAMILY
from .adaptive_scene_sampling import POLICY, sampling_state, adaptive_scene_weight_target, cap_scene_weight_changes

VERSION = 'benchmark_v2_rollout_gate_v1'
SAMPLING_POLICY = dict(POLICY, update_every_timesteps=250_000)
PROFILES = {
    'fast': dict(target_episodes=100, replay_episodes=20, consecutive_windows=1, success=.4, loaded=.5, secured=.4, replay_success=.3),
    'strict': dict(target_episodes=100, replay_episodes=50, consecutive_windows=2, success=.6, loaded=.8, secured=.6, replay_success=.4),
}

def mix_for(phase):
    if not 0 <= phase <= 6:
        raise ValueError('invalid curriculum phase')
    if phase == 6:
        weights = [1/6]*5
        weights.append(1.0-sum(weights))
        return tuple(zip(CORE_SCENARIO_NAMES, weights))
    if phase == 0:
        return ((CORE_SCENARIO_NAMES[0], 1.),)
    return tuple((n, .2/phase) for n in CORE_SCENARIO_NAMES[:phase]) + ((CORE_SCENARIO_NAMES[phase], .8),)

def checkpoint_state(path, profile):
    if path is None:
        return None
    path = Path(path)
    if not path.is_file(): path = Path(str(path)+'.zip')
    with zipfile.ZipFile(path) as z:
        state = json.loads(z.read('data')).get('rollout_gate_state')
    if not state or state.get('version') != VERSION or state.get('scene_family') != CABLE_MOTION_FAMILY or state.get('profile') != profile:
        raise ValueError('Resume requires a compatible v2 rollout curriculum checkpoint')
    if not 0 <= int(state['phase']) <= (6 if profile == 'fast' else 5):
        raise ValueError('Invalid checkpoint phase')
    if int(state['phase']) == 6:
        sampling_state(CORE_SCENARIO_NAMES, mix_for(6), 0, state.get('terminal_sampling'), SAMPLING_POLICY)
    return state

def configure_env(env, state):
    phase = int(state['phase']) if state else 0
    mix = mix_for(phase)
    if phase == 6:
        saved = sampling_state(CORE_SCENARIO_NAMES, mix, 0, state.get('terminal_sampling'), SAMPLING_POLICY)
        mix = tuple((n, saved['weights'][n]) for n in CORE_SCENARIO_NAMES)
    env.set_rollout_curriculum(phase, tuple(n for n, _ in mix), tuple(p for _, p in mix))

class Windows:
    def __init__(self, phase, profile, saved=None):
        self.phase, self.config = phase, PROFILES[profile]
        self.targets = CORE_SCENARIO_NAMES if phase == 6 else (CORE_SCENARIO_NAMES[phase],)
        self.replay = () if phase == 6 else CORE_SCENARIO_NAMES[:phase]
        saved = saved or {}
        self.queues = {n: deque(saved.get('queues', {}).get(n, []), maxlen=self.required(n)) for n in (*self.targets, *self.replay)}
        self.fresh = {n: int(saved.get('fresh', {}).get(n, 0)) for n in self.queues}
        self.consecutive = int(saved.get('consecutive', 0))
    def required(self, n):
        return self.config['target_episodes' if n in self.targets else 'replay_episodes']
    def add(self, n, row):
        if n in self.queues: self.queues[n].append(row); self.fresh[n] += 1
    def state(self):
        return dict(queues={n:list(q) for n,q in self.queues.items()}, fresh=dict(self.fresh), consecutive=self.consecutive)
    def decide(self):
        if any(len(q)<self.required(n) or self.fresh[n]<self.required(n) for n,q in self.queues.items()): return None
        scenes=[]
        for n,q in self.queues.items():
            count=len(q); counts={k:sum(x[k] for x in q) for k in ('success','loaded','secured','attempt')}
            ok=counts['success']/count >= self.config['success' if n in self.targets else 'replay_success']
            if n in self.targets: ok = ok and counts['loaded']/count >= self.config['loaded'] and counts['secured']/count >= self.config['secured']
            scenes.append(dict(scenario=n, role='target' if n in self.targets else 'replay', episodes=count, counts=counts, passed=bool(ok)))
            self.fresh[n]=0
        passed=all(x['passed'] for x in scenes)
        self.consecutive = self.consecutive+1 if passed else 0
        return dict(scenes=scenes, passed=passed, consecutive=self.consecutive, promote=self.consecutive>=self.config['consecutive_windows'])

class RolloutMotionCurriculum(BaseCallback):
    def __init__(self, output_dir, profile='fast'):
        super().__init__(); self.output=Path(output_dir); self.profile=profile; self.phase=0; self.episode_counter=0; self.terminal_sampling=None
    def _apply(self):
        mix=mix_for(self.phase)
        if self.terminal_sampling is not None: mix=tuple((n,self.terminal_sampling['weights'][n]) for n in CORE_SCENARIO_NAMES)
        self.training_env.env_method('set_rollout_curriculum', self.phase, tuple(n for n,_ in mix),tuple(p for _,p in mix))
    def _save(self, persist=True):
        self.model.rollout_gate_state=dict(version=VERSION,scene_family=CABLE_MOTION_FAMILY,profile=self.profile,phase=self.phase,windows=self.windows.state(),episode_counter=self.episode_counter,terminal_sampling=deepcopy(self.terminal_sampling))
        if persist:
            d=dict(self.model.rollout_gate_state, timesteps=self.num_timesteps, updated_at=time.time(), independent_evaluation=False)
            p=self.output/'rollout_gate_status.json'; tmp=p.with_suffix('.tmp'); tmp.write_text(json.dumps(d),encoding='utf-8'); tmp.replace(p)
    def _on_training_start(self):
        saved=getattr(self.model,'rollout_gate_state',None)
        if saved and (saved.get('version')!=VERSION or saved.get('profile')!=self.profile or saved.get('scene_family')!=CABLE_MOTION_FAMILY): raise ValueError('Incompatible curriculum state')
        self.phase=int(saved['phase']) if saved else 0; self.episode_counter=int(saved['episode_counter']) if saved else 0
        self.windows=Windows(self.phase,self.profile,saved.get('windows') if saved else None)
        if self.phase==6: self.terminal_sampling=sampling_state(CORE_SCENARIO_NAMES,mix_for(6),self.num_timesteps,saved.get('terminal_sampling') if saved else None,SAMPLING_POLICY)
        self._apply(); self.output.mkdir(parents=True,exist_ok=True)
        for name in ('rollout_gate_rounds.jsonl', 'rollout_mix_updates.jsonl'):
            (self.output/name).touch(exist_ok=True)
        p=self.output/'rollout_episodes.csv'; exists=p.exists(); self.file=p.open('a',newline='',encoding='utf-8')
        self.writer=csv.DictWriter(self.file,fieldnames=['episode','timesteps','scenario_name','phase_at_completion','eligible_for_current_gate','success','loaded_lift','ever_grasped','lift_attempt'])
        if not exists: self.writer.writeheader(); self.file.flush()
        self._save()
    def _on_step(self):
        changed = False
        for done,info in zip(self.locals['dones'],self.locals['infos']):
            if not done: continue
            episode=info.get('episode',{}); name=info['scenario_name']; phase=int(info.get('rollout_episode_phase',-1))
            result={k:int(bool(episode.get(field,info.get(field,False)))) for k,field in [('success','success'),('loaded','loaded_lift'),('secured','ever_grasped'),('attempt','lift_attempt')]}
            eligible=phase==self.phase and name in self.windows.queues
            self.episode_counter+=1; changed = True
            self.writer.writerow(dict(episode=self.episode_counter,timesteps=self.num_timesteps,scenario_name=name,phase_at_completion=phase,eligible_for_current_gate=int(eligible),success=result['success'],loaded_lift=result['loaded'],ever_grasped=result['secured'],lift_attempt=result['attempt']))
            if eligible: self.windows.add(name,result)
        if changed:
            self.file.flush(); self._save(False)
        return True
    def _on_rollout_end(self):
        decision=self.windows.decide() if self.phase<6 else None
        if decision:
            record=dict(timesteps=self.num_timesteps,phase=self.phase,**decision)
            last=6 if self.profile=='fast' else 5
            if decision['promote'] and self.phase<last:
                self.phase+=1; self.windows=Windows(self.phase,self.profile)
                if self.phase==6: self.terminal_sampling=sampling_state(CORE_SCENARIO_NAMES,mix_for(6),self.num_timesteps,None,SAMPLING_POLICY)
                self._apply()
            record['next_phase']=self.phase
            with (self.output/'rollout_gate_rounds.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(record)+'\n')
        state=self.terminal_sampling
        if self.phase==6 and self.num_timesteps>=state['next_update_timesteps']:
            scheduled=state['next_update_timesteps']
            while state['next_update_timesteps']<=self.num_timesteps: state['next_update_timesteps']+=SAMPLING_POLICY['update_every_timesteps']
            for n in CORE_SCENARIO_NAMES:
                q=self.windows.queues[n]; count=len(q); state['last_sample_counts'][n]=count
                if count:
                    rate=sum(x['success'] for x in q)/count
                    state['recent_success_rates'][n]=rate
                    state['smoothed_success_rates'][n]=.25*rate+.75*state['smoothed_success_rates'][n]
            before=state['weights'].copy(); target=adaptive_scene_weight_target(CORE_SCENARIO_NAMES,state['smoothed_success_rates'],SAMPLING_POLICY)
            state['weights']=cap_scene_weight_changes(before,target,SAMPLING_POLICY['max_weight_delta']); state['update_count']+=1
            state['last_update_timesteps']=self.num_timesteps; state['last_scheduled_update_timesteps']=scheduled
            self._apply()
            with (self.output/'rollout_mix_updates.jsonl').open('a',encoding='utf-8') as f: f.write(json.dumps(dict(timesteps=self.num_timesteps,previous_weights=before,weights=state['weights'],target_weights=target))+'\n')
        self._save()
    def _on_training_end(self):
        self._save(); self.file.close()
