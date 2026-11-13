"""Warm-start and train one joint node/timing PPO above one grasp PPO."""
import hashlib
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import subprocess
import time

import gymnasium as gym
import numpy as np
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
import torch

from joint_selector_env import LOW_GAMMA, MACRO, SCENES, recording
from joint_node_timing_env import CAPTURE_STEPS, HIGH_GAMMA, worker
from train_joint_selector import Learner, Transition, receive, stamp


def initialize_upper(path):
    original = MaskableActorCriticPolicy.load(path, device='cpu')
    nodes = original.action_space.n
    size = original.observation_space.shape[0] + 2
    policy = MaskableActorCriticPolicy(
        gym.spaces.Box(-10., 10., shape=(size,), dtype=np.float32),
        gym.spaces.Discrete(2 * nodes), lambda _: 1e-4,
        net_arch=original.net_arch, activation_fn=original.activation_fn)
    state = original.state_dict()
    for name, parameter in policy.state_dict().items():
        old = state[name]
        if old.ndim == 2 and old.shape[1] + 2 == size and parameter.shape[1:] == (size,):
            state[name] = torch.nn.functional.pad(old, (0, 2))
    state['action_net.weight'] = state['action_net.weight'].repeat(2, 1)
    bias = state['action_net.bias']
    state['action_net.bias'] = torch.cat((bias, bias + np.log(.25 / .75)))
    policy.load_state_dict(state)
    return policy


def initialize_lower(path):
    model = PPO.load(path, device='cpu', custom_objects={'sampler_progress_path': None})
    original = model.policy
    if original.observation_space.shape != (109,) or original.action_space.shape != (5,):
        raise ValueError('Expected the 109-observation, five-action target PPO')
    policy = ActorCriticPolicy(
        gym.spaces.Box(-10., 10., shape=(114,), dtype=np.float32),
        original.action_space, lambda _: 3e-5,
        net_arch=original.net_arch, activation_fn=original.activation_fn)
    state = original.state_dict()
    for name, parameter in policy.state_dict().items():
        old = state[name]
        if parameter.shape != old.shape:
            if old.ndim != 2 or old.shape[1] != 109 or parameter.shape != (old.shape[0], 114):
                raise ValueError(f'Cannot extend pretrained parameter {name}')
            state[name] = torch.nn.functional.pad(old, (0, 5))
    policy.load_state_dict(state)
    return policy


class Trainer:
    def __init__(self, args):
        self.args = args
        self.output = args.output
        self.weights = np.full(len(SCENES), 1. / len(SCENES))
        self.pipes = []
        self.processes = []
        self.steps = self.episodes = self.completed_updates = 0
        self.action_rng = [torch.Generator().manual_seed(args.seed + 1_000_003 * (i + 1)).get_state()
                           for i in range(args.workers)]
        self.last_collection = {}
        self.upper = Learner(initialize_upper(args.upper), 1e-4, 256, .01)
        self.lower = Learner(initialize_lower(args.lower), 3e-5, 512, .001)
        self.upper.policy.set_training_mode(False)
        self.lower.policy.set_training_mode(False)
        self.lower.policy.share_memory()

    def spawn(self):
        context = mp.get_context('spawn')
        for index in range(self.args.workers):
            local, remote = context.Pipe()
            process = context.Process(target=worker, args=(remote, self.lower.policy,
                index, self.args.seed + 1009 * self.completed_updates, self.weights), daemon=True)
            process.start()
            remote.close()
            self.pipes.append(local)
            self.processes.append(process)
        self.states = [receive(pipe) for pipe in self.pipes]
        for decision, lower_obs in self.states:
            obs, mask = decision
            if (obs.shape != self.upper.policy.observation_space.shape or
                    len(mask) != self.upper.policy.action_space.n or
                    lower_obs.shape != self.lower.policy.observation_space.shape):
                raise ValueError('Checkpoint and worker spaces differ')

    def high_action(self, index):
        obs, mask = self.states[index][0]
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.set_rng_state(self.action_rng[index])
            action, value, logp = self.upper.policy(torch.from_numpy(obs[None]), action_masks=mask[None])
            self.action_rng[index] = torch.get_rng_state()
        return int(action.item()), value.item(), logp.item()

    def collect_sync(self, train_lower, log):
        upper_data = [[] for _ in self.pipes]
        lower_data = [[] for _ in self.pipes]
        for _ in range(self.args.rollout_decisions):
            obs, masks = zip(*(decision for decision, _ in self.states))
            masks = np.stack(masks)
            actions = [self.high_action(index) for index in range(len(self.pipes))]
            for pipe, (action, _, _) in zip(self.pipes, actions):
                pipe.send((action, train_lower, self.weights))
            for index, pipe in enumerate(self.pipes):
                result, decision, lower_obs = receive(pipe)
                used, reward, done, metrics, transitions = result
                self.steps += used
                action, value, logp = actions[index]
                upper_data[index].append(Transition(obs[index], action,
                    value, logp, reward, done, masks[index], used / MACRO))
                lower_data[index].extend(transitions)
                self.states[index] = decision, lower_obs
                if metrics is not None:
                    self.episodes += 1
                    log.write(json.dumps(metrics | {'update': self.completed_updates + 1}) + '\n')
        self.last_collection = dict(sampler='sync', worker_quotas=[self.args.rollout_decisions] * len(self.pipes),
                                    worker_decisions=[len(sequence) for sequence in upper_data])
        return self.finish_collection(upper_data, lower_data, log)

    def finish_collection(self, upper_data, lower_data, log):
        log.flush()
        with torch.no_grad():
            upper_last = self.upper.policy.predict_values(torch.from_numpy(
                np.stack([decision[0] for decision, _ in self.states]))).flatten().numpy()
            lower_last = self.lower.policy.predict_values(torch.from_numpy(
                np.stack([obs for _, obs in self.states]))).flatten().numpy()
        return upper_data, upper_last, lower_data, lower_last

    def collect_async(self, train_lower, log):
        count = len(self.pipes)
        quotas = np.full(count, self.args.rollout_steps, dtype=np.int64)
        completed = np.zeros(count, dtype=np.int64)
        decisions = np.zeros(count, dtype=np.int64)
        finished_at = np.zeros(count)
        upper_data = [[] for _ in self.pipes]
        lower_data = [[] for _ in self.pipes]
        pending = {}
        started = last_progress = time.monotonic()
        last_status = 0.
        maximum_lead = 0

        def dispatch(index):
            if completed[index] >= quotas[index]:
                return
            obs, mask = self.states[index][0]
            action, value, logp = self.high_action(index)
            pipe = self.pipes[index]
            pending[pipe] = index, obs, mask, action, value, logp
            pipe.send((action, train_lower, self.weights))

        for index in range(count):
            dispatch(index)
        while pending:
            ready = wait(list(pending), timeout=1.)
            if not ready:
                if any(not process.is_alive() for process in self.processes):
                    raise RuntimeError('An asynchronous timing PPO worker exited')
                if time.monotonic() - last_progress > 600:
                    raise TimeoutError('Asynchronous timing PPO made no progress for 600 seconds')
            for pipe in ready:
                index, obs, mask, action, value, logp = pending.pop(pipe)
                result, decision, lower_obs = receive(pipe)
                used, reward, done, metrics, transitions = result
                if used <= 0 or (train_lower and sum(step.duration for step in transitions) != used):
                    raise ValueError('Timing PPO worker returned an invalid transition duration')
                if completed[index] >= quotas[index]:
                    raise AssertionError('Dispatched work after fulfilling a control-step quota')
                completed[index] += used
                decisions[index] += 1
                self.steps += used
                upper_data[index].append(Transition(obs, action, value, logp,
                    reward, done, mask, used / MACRO))
                lower_data[index].extend(transitions)
                self.states[index] = decision, lower_obs
                if metrics is not None:
                    self.episodes += 1
                    log.write(json.dumps(metrics | {'update': self.completed_updates + 1,
                                                  'worker_id': index}) + '\n')
                last_progress = time.monotonic()
                maximum_lead = max(maximum_lead, int(completed.max() - completed.min()))
                if completed[index] >= quotas[index]:
                    finished_at[index] = time.monotonic()
                dispatch(index)
            if time.monotonic() - last_status >= 10.:
                recording.save(self.output / 'training_status.json', dict(status='running',
                    heartbeat_at=stamp(), control_steps=self.steps, episodes=self.episodes,
                    completed_updates=self.completed_updates, planned_updates=self.args.updates,
                    phase='joint' if train_lower else 'upper_only', sampler='async_fixed_quota',
                    quota_unit='control_steps', workers_ready=count, worker_decisions=decisions.tolist(),
                    worker_control_steps=completed.tolist(), worker_quotas=quotas.tolist()))
                last_status = time.monotonic()
        if np.any(completed < quotas):
            raise AssertionError('Per-worker timing PPO quotas were not fulfilled')
        ended = time.monotonic()
        elapsed_seconds = max(ended - started, 1e-9)
        tail_wait = ended - finished_at
        self.last_collection = dict(sampler='async_fixed_quota', worker_quotas=quotas.tolist(),
            quota_unit='control_steps', worker_control_steps=completed.tolist(),
            worker_decisions=decisions.tolist(), worker_overshoot_steps=(completed-quotas).tolist(),
            maximum_worker_lead_steps=maximum_lead, physical_steps=int(completed.sum()),
            collection_seconds=elapsed_seconds,
            sampling_fps=float(completed.sum()) / elapsed_seconds,
            worker_tail_wait_seconds=tail_wait.tolist(),
            tail_wait_worker_time_fraction=float(tail_wait.sum() / (count * elapsed_seconds)))
        return self.finish_collection(upper_data, lower_data, log)

    def collect(self, train_lower, log):
        collector = self.collect_async if self.args.sampler == 'async_fixed_quota' else self.collect_sync
        return collector(train_lower, log)

    def run(self):
        checkpoint = self.output / 'checkpoint.pt'
        config = dict(upper_sha256=recording.sha(self.args.upper),
                      lower_sha256=recording.sha(self.args.lower), seed=self.args.seed,
                      scenes=SCENES, workers=self.args.workers, warmup_updates=self.args.warmup_updates,
                      rollout_decisions=self.args.rollout_decisions, capture_steps=CAPTURE_STEPS,
                      sampler=self.args.sampler,
                      quota_unit='control_steps' if self.args.sampler == 'async_fixed_quota' else 'decisions',
                      rollout_steps=self.args.rollout_steps,
                      held_out_seeds=recording.INPUT['seeds'], preparation_height_fraction=.5,
                      input_hashes={str(path.relative_to(self.args.input_root)): recording.sha(path)
                          for path in (self.args.input_root / 'inputs').rglob('*') if path.is_file()},
                      schedule_sha256=recording.sha(self.args.input_root / 'train/training_config.json'),
                      scene_catalog_sha256=recording.sha(self.args.recording_input))
        if self.args.resume:
            state = torch.load(checkpoint, weights_only=False, map_location='cpu')
            previous_config = dict(state['config'])
            previous_sampler = previous_config.pop('sampler', 'sync')
            previous_quota_unit = previous_config.pop('quota_unit', 'decisions')
            previous_rollout_steps = previous_config.pop('rollout_steps', None)
            expected_config = dict(config)
            expected_config.pop('sampler')
            expected_config.pop('quota_unit')
            expected_config.pop('rollout_steps')
            if previous_config != expected_config:
                raise ValueError('Resume configuration differs from checkpoint')
            self.upper.restore(state['upper'])
            self.lower.restore(state['lower'])
            for name in ('steps', 'episodes', 'completed_updates'):
                setattr(self, name, state[name])
            torch.set_rng_state(state['rng'])
            self.action_rng = state.get('action_rng', [torch.Generator().manual_seed(
                self.args.seed + self.steps + 1_000_003 * (i + 1)).get_state()
                for i in range(self.args.workers)])
            if len(self.action_rng) != self.args.workers:
                raise ValueError('Checkpoint action RNG count differs from worker count')
            if (previous_sampler != self.args.sampler or previous_quota_unit != config['quota_unit']
                    or previous_rollout_steps != self.args.rollout_steps):
                recording.save(self.output / f'sampler_change_from_update_{self.completed_updates:08d}.json',
                    dict(at=stamp(), previous=previous_sampler, current=self.args.sampler,
                         previous_quota_unit=previous_quota_unit, current_quota_unit=config['quota_unit'],
                         previous_rollout_steps=previous_rollout_steps, rollout_steps=self.args.rollout_steps,
                         checkpoint_sha256=recording.sha(checkpoint),
                         completed_updates=self.completed_updates, control_steps=self.steps,
                         previous_decision_quota=self.args.rollout_decisions,
                         other_training_config_unchanged=True,
                         quota_tail='finish complete decision; report physical-step overshoot'))
        elif checkpoint.exists() or any(self.output.glob('episodes*.jsonl')):
            raise FileExistsError(f'Training artifacts already exist in {self.output}')
        if self.completed_updates >= self.args.updates:
            raise ValueError('Requested total updates must exceed completed updates')
        recording.save(self.output / 'training_config.json', config)
        source = Path(__file__).resolve().parents[2]
        def git(*arguments):
            return subprocess.check_output(['git', '-C', str(source), *arguments], text=True, encoding='utf-8',
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).strip()
        hashes = {str(path.relative_to(source)): hashlib.sha256(path.read_bytes()).hexdigest()
                  for folder in ('src', 'tools/rl', 'tools/recording')
                  for path in (source / folder).rglob('*.py')}
        recording.save(self.output / f'source_from_update_{self.completed_updates:08d}.json',
                       dict(source=str(source), branch=git('branch', '--show-current'),
                            commit=git('rev-parse', 'HEAD'), diff=git('diff', 'HEAD'), hashes=hashes))
        recording.save(self.output / 'training_status.json', dict(status='starting',
            heartbeat_at=stamp(), completed_updates=self.completed_updates,
            planned_updates=self.args.updates, control_steps=self.steps))
        self.spawn()
        recording.save(self.output / 'training_status.json', dict(status='worker_ready',
            heartbeat_at=stamp(), completed_updates=self.completed_updates,
            planned_updates=self.args.updates, control_steps=self.steps,
            workers_ready=len(self.states), sampler=self.args.sampler,
            quota_unit=config['quota_unit'], rollout_steps=self.args.rollout_steps))
        log_path = self.output / f'episodes_from_update_{self.completed_updates:08d}.jsonl'
        with log_path.open('a', encoding='utf-8') as log:
            while self.completed_updates < self.args.updates:
                joint = self.completed_updates >= self.args.warmup_updates
                upper, upper_last, lower, lower_last = self.collect(joint, log)
                stats = dict(upper=self.upper.update(upper, upper_last, HIGH_GAMMA))
                if joint:
                    stats['lower'] = self.lower.update(lower, lower_last, LOW_GAMMA)
                self.completed_updates += 1
                state = dict(config=config, steps=self.steps, episodes=self.episodes,
                    completed_updates=self.completed_updates, rng=torch.get_rng_state(),
                    action_rng=self.action_rng,
                    upper=self.upper.state(), lower=self.lower.state())
                temporary = checkpoint.with_suffix('.tmp')
                torch.save(state, temporary)
                temporary.replace(checkpoint)
                status = dict(status='running', heartbeat_at=stamp(), control_steps=self.steps,
                    completed_updates=self.completed_updates, planned_updates=self.args.updates,
                    episodes=self.episodes, phase='joint' if joint else 'upper_only', stats=stats,
                    sampler=self.args.sampler, last_collection=self.last_collection)
                status['quota_unit'] = config['quota_unit']
                recording.save(self.output / 'training_status.json', status)
                print(json.dumps(status), flush=True)
        self.upper.policy.save(self.output / 'upper_policy.pt')
        self.lower.policy.save(self.output / 'lower_policy.pt')
        recording.save(self.output / 'training_status.json', status | {'status': 'complete'})

    def close(self):
        for pipe in self.pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5)
            if process.is_alive():
                process.terminate()
                process.join(timeout=5)
        for pipe in self.pipes:
            pipe.close()
