"""Warm-start and train one joint node/timing PPO above one grasp PPO."""
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import subprocess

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

    def collect(self, train_lower, log):
        upper_data = [[] for _ in self.pipes]
        lower_data = [[] for _ in self.pipes]
        for _ in range(self.args.rollout_decisions):
            obs, masks = zip(*(decision for decision, _ in self.states))
            masks = np.stack(masks)
            with torch.no_grad():
                actions, values, logp = self.upper.policy(
                    torch.from_numpy(np.stack(obs)), action_masks=masks)
            for pipe, action in zip(self.pipes, actions):
                pipe.send((int(action), train_lower, self.weights))
            for index, pipe in enumerate(self.pipes):
                result, decision, lower_obs = receive(pipe)
                used, reward, done, metrics, transitions = result
                self.steps += used
                upper_data[index].append(Transition(obs[index], int(actions[index]),
                    values[index].item(), logp[index].item(), reward, done, masks[index], used / MACRO))
                lower_data[index].extend(transitions)
                self.states[index] = decision, lower_obs
                if metrics is not None:
                    self.episodes += 1
                    log.write(json.dumps(metrics | {'update': self.completed_updates + 1}) + '\n')
        log.flush()
        with torch.no_grad():
            upper_last = self.upper.policy.predict_values(torch.from_numpy(
                np.stack([decision[0] for decision, _ in self.states]))).flatten().numpy()
            lower_last = self.lower.policy.predict_values(torch.from_numpy(
                np.stack([obs for _, obs in self.states]))).flatten().numpy()
        return upper_data, upper_last, lower_data, lower_last

    def run(self):
        checkpoint = self.output / 'checkpoint.pt'
        config = dict(upper_sha256=recording.sha(self.args.upper),
                      lower_sha256=recording.sha(self.args.lower), seed=self.args.seed,
                      scenes=SCENES, workers=self.args.workers, warmup_updates=self.args.warmup_updates,
                      rollout_decisions=self.args.rollout_decisions, capture_steps=CAPTURE_STEPS,
                      held_out_seeds=recording.INPUT['seeds'], preparation_height_fraction=.5,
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
            for name in ('steps', 'episodes', 'completed_updates'):
                setattr(self, name, state[name])
            torch.set_rng_state(state['rng'])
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
            workers_ready=len(self.states)))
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
                    upper=self.upper.state(), lower=self.lower.state())
                temporary = checkpoint.with_suffix('.tmp')
                torch.save(state, temporary)
                temporary.replace(checkpoint)
                status = dict(status='running', heartbeat_at=stamp(), control_steps=self.steps,
                    completed_updates=self.completed_updates, planned_updates=self.args.updates,
                    episodes=self.episodes, phase='joint' if joint else 'upper_only', stats=stats)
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
