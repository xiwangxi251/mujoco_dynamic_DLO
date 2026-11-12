"""Paired joint PPO sampling and optimization timing from one frozen checkpoint."""
import argparse
from argparse import Namespace
import hashlib
import json
from pathlib import Path
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

import train_joint_selector as training
from train_joint_selector import Trainer, Learner, HIGH_GAMMA, LOW_GAMMA, recording
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'evaluation'))
from supervise_static_point_scan import resources


def policy_hash(policy):
    digest = hashlib.sha256()
    for name,value in policy.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def trajectory_hash(sequence):
    digest = hashlib.sha256()
    for step in sequence:
        digest.update(step.obs.tobytes())
        digest.update(np.asarray(step.action).tobytes())
        digest.update(np.array([step.value,step.logp,step.reward,step.done],dtype=np.float64).tobytes())
        if step.mask is not None:
            digest.update(step.mask.tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    args = parser.parse_args()
    saved = torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    results = []
    prefixes = None
    torch.set_num_threads(1)
    for mode in ('sync','async_fixed_quota'):
        output = args.root/'async_benchmark'/mode
        output.mkdir(parents=True,exist_ok=False)
        training.OUT = output
        config = dict(saved['config'],resume=True,sampler=mode)
        trainer = Trainer(Namespace(**config))
        torch.manual_seed(config['seed'])
        recording.save(args.root/'async_benchmark_status.json',dict(status='starting',sampler=mode,at=training.stamp()))
        try:
            model = recording.load_policy()
            low = model.policy
            low.load_state_dict(saved['lower']['policy'])
            low.set_training_mode(False)
            low.share_memory()
            trainer.spawn(low,[[] for _ in range(config['workers'])],2003+saved['steps'])
            observation,mask = trainer.obs[0]
            high = MaskableActorCriticPolicy(
                gym.spaces.Box(-10.,10.,shape=observation.shape,dtype=np.float32),
                gym.spaces.Discrete(len(mask)),lambda _:1e-4,
                net_arch=dict(pi=[256,128],vf=[256,128]),activation_fn=torch.nn.ReLU)
            high.set_training_mode(False)
            trainer.high = Learner(high,1e-4,256,.01)
            trainer.low = Learner(low,3e-5,512,.001)
            trainer.restore(saved)
            hashes = [policy_hash(high),policy_hash(low)]
            before = resources()
            started = time.monotonic()
            with (output/'episodes.jsonl').open('x') as stream:
                upper,last_upper,lower,last_lower = trainer.collect(saved['steps']+32_000,True,stream)
            sampling_seconds = time.monotonic()-started
            assert hashes==[policy_hash(high),policy_hash(low)]
            if mode=='sync':
                prefixes = dict(
                    upper=[(len(rows),trajectory_hash(rows)) for rows in upper],
                    lower=[(len(rows),trajectory_hash(rows)) for rows in lower])
            else:
                assert [len(rows) for rows in lower]==[800]*config['workers']
                for name,sequences in (('upper',upper),('lower',lower)):
                    assert [trajectory_hash(rows[:size]) for rows,(size,_) in zip(sequences,prefixes[name])]==[
                        digest for _,digest in prefixes[name]],name
            started = time.monotonic()
            updates = dict(upper=trainer.high.update(upper,last_upper,HIGH_GAMMA),
                           lower=trainer.low.update(lower,last_lower,LOW_GAMMA))
            update_seconds = time.monotonic()-started
            assert all(value['optimizer_steps']>0 for value in updates.values())
            steps = trainer.steps-saved['steps']
            result = dict(sampler=mode,checkpoint_steps=saved['steps'],workers=config['workers'],
                physical_steps=steps,sampling_seconds=sampling_seconds,update_seconds=update_seconds,
                sampling_fps=steps/sampling_seconds,total_fps=steps/(sampling_seconds+update_seconds),
                collection=trainer.last_collection,updates=updates,source_policy_hashes=hashes,
                paired_prefixes_equal=mode=='async_fixed_quota',formal_training_steps=0,
                start_resources=before,end_resources=resources(),measured_at=training.stamp())
            results.append(result)
            recording.save(output/'result.json',result)
            recording.save(args.root/'async_benchmark_status.json',dict(status='running',sampler=mode,
                completed_modes=len(results),at=training.stamp(),latest=result))
            print(json.dumps({k:result[k] for k in ('sampler','physical_steps','sampling_fps','total_fps')}),flush=True)
        finally:
            trainer.close()
    sync,asynchronous = results
    comparison = dict(status='complete',sync=sync,asynchronous=asynchronous,
        sampling_speedup=asynchronous['sampling_fps']/sync['sampling_fps'],
        total_speedup=asynchronous['total_fps']/sync['total_fps'],
        paired_upper_and_lower_prefixes_equal=True,repetitions_per_mode=1,formal_training_steps=0)
    recording.save(args.root/'async_speed_comparison.json',comparison)
    recording.save(args.root/'async_benchmark_status.json',dict(status='complete',at=training.stamp()))


if __name__=='__main__':
    main()
