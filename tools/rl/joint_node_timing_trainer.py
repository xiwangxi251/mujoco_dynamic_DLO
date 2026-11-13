"""Warm-start and train one joint node/timing PPO above one grasp PPO."""
from collections import deque
from copy import deepcopy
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
from panda_cable_grasp.rl.adaptive_scene_sampling import adaptive_scene_weight_target, cap_scene_weight_changes
from train_joint_selector import Learner, Transition, WEIGHT_INTERVAL, receive, stamp


def initialize_upper(path):
    original = MaskableActorCriticPolicy.load(path, device='cpu')
    nodes = original.action_space.n
    policy = MaskableActorCriticPolicy(
        gym.spaces.Box(-10., 10., shape=(110,), dtype=np.float32),
        gym.spaces.Discrete(2 * nodes), lambda _: 1e-4,
        net_arch=original.net_arch, activation_fn=original.activation_fn)
    # Train the new 110-input upper policy from scratch. Keep the existing
    # timing experiment's 25% initial execution prior.
    with torch.no_grad():
        policy.action_net.weight[nodes:].copy_(policy.action_net.weight[:nodes])
        policy.action_net.bias[nodes:].copy_(policy.action_net.bias[:nodes] + np.log(.25 / .75))
    return policy


def initialize_lower(path, saved):
    model = PPO.load(path, device='cpu', custom_objects={'sampler_progress_path': None})
    original = model.policy
    if original.observation_space.shape != (109,) or original.action_space.shape != (5,):
        raise ValueError('Expected the 109-observation, five-action target PPO')
    policy = ActorCriticPolicy(
        gym.spaces.Box(-10., 10., shape=(110,), dtype=np.float32),
        original.action_space, lambda _: saved['lr'],
        net_arch=original.net_arch, activation_fn=original.activation_fn)
    state = original.state_dict()
    if state.keys() != saved['policy'].keys() or any(
            not torch.equal(value, saved['policy'][name]) for name, value in state.items()):
        raise ValueError('Lower PPO and joint checkpoint policy weights differ')
    for name, parameter in policy.state_dict().items():
        old = state[name]
        if parameter.shape != old.shape:
            if old.ndim != 2 or old.shape[1] != 109 or parameter.shape != (old.shape[0], 110):
                raise ValueError(f'Cannot extend pretrained parameter {name}')
            state[name] = torch.nn.functional.pad(old, (0, 1))
    policy.load_state_dict(state)
    optimizer = deepcopy(saved['optimizer'])
    identifiers = [key for group in optimizer['param_groups'] for key in group['params']]
    old_parameters = list(original.named_parameters())
    parameters = dict(policy.named_parameters())
    if len(identifiers) != len(old_parameters):
        raise ValueError('Optimizer parameter count differs from the lower policy')
    for identifier, (name, old) in zip(identifiers, old_parameters):
        parameter = parameters[name]
        if parameter.shape == old.shape:
            continue
        for field, value in optimizer['state'].get(identifier, {}).items():
            if isinstance(value, torch.Tensor) and value.shape == old.shape:
                optimizer['state'][identifier][field] = torch.nn.functional.pad(value, (0, 1))
    for group in optimizer['param_groups']:
        group['lr'] = saved['lr']
    model.observation_space = policy.observation_space
    model.policy = policy
    return model, dict(saved, policy=policy.state_dict(), optimizer=optimizer)


class Trainer:
    def __init__(self, args):
        self.args = args
        self.output = args.output
        sampler = torch.load(args.scene_sampler_checkpoint, weights_only=False, map_location='cpu')
        if tuple(sampler.get('scene_names', sampler['rates'])) != SCENES:
            raise ValueError('Original joint checkpoint scene order does not match training scenes')
        self.weights = np.asarray(sampler['weights'], dtype=float).copy()
        self.rates = dict(sampler['rates'])
        if (self.weights.shape != (len(SCENES),) or not np.isfinite(self.weights).all()
                or np.any(self.weights < 0.) or not np.isclose(self.weights.sum(), 1.)
                or set(self.rates) != set(SCENES)
                or not all(0. <= rate <= 1. for rate in self.rates.values())):
            raise ValueError('Invalid original joint sampler state')
        self.recent = {name: deque(maxlen=100) for name in SCENES}
        self.next_mix = WEIGHT_INTERVAL
        self.pipes = []
        self.processes = []
        self.steps = self.episodes = self.completed_updates = 0
        self.committed_steps = self.upper_steps = self.frozen_control_steps = 0
        self.action_rng = [torch.Generator().manual_seed(args.seed + 1_000_003 * (i + 1)).get_state()
                           for i in range(args.workers)]
        self.last_collection = {}
        self.upper = Learner(initialize_upper(args.upper), 1e-4, 256, .01)
        self.lower_model, lower_state = initialize_lower(args.lower, sampler['lower'])
        self.initial_lower_timesteps = self.lower_model.num_timesteps
        self.lower = Learner(self.lower_model.policy, lower_state['lr'], 512, .001)
        self.lower.restore(lower_state)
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

    def update_weights(self):
        if self.upper_steps < self.next_mix or min(map(len, self.recent.values())) < 100:
            return
        before = self.weights.tolist()
        self.rates = {name: .75 * self.rates[name] + .25 * sum(rows) / len(rows)
                      for name, rows in self.recent.items()}
        target = adaptive_scene_weight_target(SCENES, self.rates)
        after = cap_scene_weight_changes(dict(zip(SCENES, self.weights)), target, .03)
        self.weights = np.array([after[name] for name in SCENES])
        self.next_mix = (self.upper_steps // WEIGHT_INTERVAL + 1) * WEIGHT_INTERVAL
        with (self.output / 'sampling_updates.jsonl').open('a', encoding='utf-8') as log:
            log.write(json.dumps(dict(control_steps=self.steps, upper_steps=self.upper_steps,
                previous=before, weights=self.weights.tolist(), success_ema=self.rates)) + '\n')

    def status(self, state, **details):
        return dict(status=state, heartbeat_at=stamp(), completed_updates=self.completed_updates,
                    control_steps=self.steps, committed_control_steps=self.committed_steps,
                    planned_control_steps=self.args.steps, freeze_control_steps=self.args.freeze,
                    frozen_control_steps=self.frozen_control_steps, upper_steps=self.upper_steps,
                    episodes=self.episodes, scene_weights=dict(zip(SCENES, self.weights)),
                    sampler='async_fixed_quota', quota_unit='control_steps', **details)

    def finish_collection(self, upper_data, lower_data, log):
        log.flush()
        with torch.no_grad():
            upper_last = self.upper.policy.predict_values(torch.from_numpy(
                np.stack([decision[0] for decision, _ in self.states]))).flatten().numpy()
            lower_last = self.lower.policy.predict_values(torch.from_numpy(
                np.stack([obs for _, obs in self.states]))).flatten().numpy()
        return upper_data, upper_last, lower_data, lower_last

    def collect_async(self, train_lower, log, boundary):
        count = len(self.pipes)
        target = min(count * self.args.rollout_steps, boundary - self.steps)
        # A very small tail still needs at least two upper samples for PPO.
        target = max(2, target)
        quotas = np.full(count, target // count, dtype=np.int64)
        quotas[:target % count] += 1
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
                self.upper_steps += 1
                upper_data[index].append(Transition(obs, action, value, logp,
                    reward, done, mask, used / MACRO))
                lower_data[index].extend(transitions)
                self.states[index] = decision, lower_obs
                if metrics is not None:
                    self.episodes += 1
                    self.recent[metrics['scene']].append(metrics['pure_lift_success'])
                    log.write(json.dumps(metrics | {'update': self.completed_updates + 1,
                                                  'worker_id': index}) + '\n')
                last_progress = time.monotonic()
                maximum_lead = max(maximum_lead, int(completed.max() - completed.min()))
                if completed[index] >= quotas[index]:
                    finished_at[index] = time.monotonic()
                dispatch(index)
            if time.monotonic() - last_status >= 10.:
                recording.save(self.output / 'training_status.json', self.status('running',
                    phase='joint' if train_lower else 'upper_only', workers_ready=count,
                    worker_decisions=decisions.tolist(),
                    worker_control_steps=completed.tolist(), worker_quotas=quotas.tolist()))
                last_status = time.monotonic()
        if np.any(completed < quotas):
            raise AssertionError('Per-worker timing PPO quotas were not fulfilled')
        ended = time.monotonic()
        elapsed_seconds = max(ended - started, 1e-9)
        tail_wait = ended - finished_at[quotas > 0]
        self.last_collection = dict(sampler='async_fixed_quota', worker_quotas=quotas.tolist(),
            quota_unit='control_steps', worker_control_steps=completed.tolist(),
            worker_decisions=decisions.tolist(), worker_overshoot_steps=(completed-quotas).tolist(),
            maximum_worker_lead_steps=maximum_lead, physical_steps=int(completed.sum()),
            collection_seconds=elapsed_seconds,
            sampling_fps=float(completed.sum()) / elapsed_seconds,
            worker_tail_wait_seconds=tail_wait.tolist(),
            tail_wait_worker_time_fraction=float(tail_wait.mean() / elapsed_seconds))
        return self.finish_collection(upper_data, lower_data, log)

    def run(self):
        checkpoint = self.output / 'checkpoint.pt'
        config = dict(upper_sha256=recording.sha(self.args.upper),
                      lower_sha256=recording.sha(self.args.lower), seed=self.args.seed,
                      scenes=SCENES, workers=self.args.workers, steps=self.args.steps, freeze=self.args.freeze,
                      capture_steps=CAPTURE_STEPS, sampler='async_fixed_quota', quota_unit='control_steps',
                      scene_sampler_sha256=recording.sha(self.args.scene_sampler_checkpoint),
                      rollout_steps=self.args.rollout_steps,
                      held_out_seeds=recording.INPUT['seeds'], preparation_height_fraction=.5,
                      observation_version='shared_state_110_binary_mode_v1',
                      input_hashes={str(path.relative_to(self.args.input_root)): recording.sha(path)
                          for path in (self.args.input_root / 'inputs').rglob('*') if path.is_file()},
                      schedule_sha256=recording.sha(self.args.input_root / 'train/training_config.json'),
                      scene_catalog_sha256=recording.sha(self.args.recording_input))
        if self.args.resume:
            state = torch.load(checkpoint, weights_only=False, map_location='cpu')
            if state['config'] != config:
                raise ValueError('Resume configuration differs from checkpoint')
            self.upper.restore(state['upper'])
            self.lower.restore(state['lower'])
            for name in ('steps', 'episodes', 'completed_updates', 'upper_steps', 'frozen_control_steps',
                         'weights', 'rates', 'next_mix'):
                setattr(self, name, state[name])
            self.committed_steps = self.steps
            for name, rows in state['recent'].items():
                self.recent[name].extend(rows)
            torch.set_rng_state(state['rng'])
            self.action_rng = state['action_rng']
            if len(self.action_rng) != self.args.workers:
                raise ValueError('Checkpoint action RNG count differs from worker count')
        elif checkpoint.exists() or any(self.output.glob('episodes*.jsonl')):
            raise FileExistsError(f'Training artifacts already exist in {self.output}')
        if self.steps >= self.args.steps and self.lower.updates:
            self.export()
            return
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
        recording.save(self.output / 'training_status.json', self.status('starting'))
        self.spawn()
        recording.save(self.output / 'training_status.json', self.status('worker_ready',
            workers_ready=len(self.states), rollout_steps=self.args.rollout_steps))
        log_path = self.output / f'episodes_from_update_{self.completed_updates:08d}_{time.time_ns()}.jsonl'
        with log_path.open('x', encoding='utf-8') as log:
            while self.steps < self.args.steps or self.lower.updates == 0:
                joint = self.steps >= self.args.freeze
                boundary = self.args.steps if joint else self.args.freeze
                upper, upper_last, lower, lower_last = self.collect_async(joint, log, boundary)
                stats = dict(upper=self.upper.update(upper, upper_last, HIGH_GAMMA))
                if joint:
                    stats['lower'] = self.lower.update(lower, lower_last, LOW_GAMMA)
                else:
                    self.frozen_control_steps = self.steps
                self.update_weights()
                self.completed_updates += 1
                state = dict(config=config, steps=self.steps, episodes=self.episodes,
                    completed_updates=self.completed_updates, rng=torch.get_rng_state(),
                    action_rng=self.action_rng, upper_steps=self.upper_steps,
                    frozen_control_steps=self.frozen_control_steps, weights=self.weights, rates=self.rates,
                    recent={name: list(rows) for name, rows in self.recent.items()}, next_mix=self.next_mix,
                    upper=self.upper.state(), lower=self.lower.state())
                temporary = checkpoint.with_suffix('.tmp')
                torch.save(state, temporary)
                temporary.replace(checkpoint)
                self.committed_steps = self.steps
                status = self.status('running', phase='joint' if joint else 'upper_only',
                                     stats=stats, last_collection=self.last_collection)
                recording.save(self.output / 'training_status.json', status)
                print(json.dumps(status), flush=True)
        self.export(status)

    def export(self, status=None):
        self.upper.policy.save(self.output / 'upper_policy.pt')
        self.lower_model.policy = self.lower.policy
        self.lower_model.learning_rate = self.lower.lr
        learning_rate = self.lower.lr
        self.lower_model.lr_schedule = lambda _: learning_rate
        self.lower_model.num_timesteps = (
            self.initial_lower_timesteps + self.steps - self.frozen_control_steps)
        self.lower_model.joint_node_timing = dict(
            observation_version='shared_state_110_binary_mode_v1',
            modes=['prepare', 'execute'], upper_control_seconds=.5,
            initial_execution_seconds=2., execution_continuation_seconds=.5,
            control_steps=self.steps, frozen_control_steps=self.frozen_control_steps)
        self.lower_model.save(self.output / 'lower_policy.zip')
        recording.save(self.output / 'training_status.json', (status or self.status('complete')) | {'status': 'complete'})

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
