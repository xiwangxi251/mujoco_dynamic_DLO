from collections import deque
from io import StringIO
import multiprocessing as mp
from pathlib import Path
import sys
from threading import Thread
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/rl'))
from train_joint_selector import Trainer, Transition, make_batch


def fake_collect(budget, lower_updates=True):
    trainer = Trainer.__new__(Trainer)
    trainer.args = SimpleNamespace(rollout_windows=4)
    trainer.steps = trainer.upper_steps = trainer.episodes = 0
    trainer.weights = np.array([1.])
    trainer.recent = {'scene':deque()}
    trainer.pipes,trainer.procs,trainer.obs = [],[],[]
    trainer.status = lambda *args,**kwargs:None
    trainer.high_action = lambda worker_id:(0,0.,0.)
    trainer.high = SimpleNamespace(policy=SimpleNamespace(
        predict_values=lambda obs:torch.as_tensor(obs[:,0])))
    threads = []

    def simulate(pipe, delay):
        steps = 0
        try:
            while True:
                command,args = pipe.recv()
                if command=='close':
                    break
                _,limit,collect_low,_,_ = args
                used = min(limit,7-steps%7)
                sequence = [(np.array([i],dtype=np.float32),np.array([0.],dtype=np.float32),
                             float(i),0.,1.,(i+1)%7==0) for i in range(steps,steps+used)]
                time.sleep(delay)
                steps += used
                done = steps%7==0
                row = dict(scene='scene',success=1) if done else None
                following = (np.array([steps],dtype=np.float32),np.ones(2,dtype=bool))
                result = (used,0.,done,row,sequence if collect_low else [],0. if done else float(steps),None)
                pipe.send(('ok',(result,following)))
        finally:
            pipe.close()

    for delay in (.0001,.008):
        parent,child = mp.Pipe()
        thread = Thread(target=simulate,args=(child,delay))
        thread.start()
        threads.append(thread)
        trainer.pipes.append(parent)
        trainer.procs.append(SimpleNamespace(is_alive=thread.is_alive))
        trainer.obs.append((np.zeros(1,dtype=np.float32),np.ones(2,dtype=bool)))
    try:
        result = trainer.collect_async(budget,lower_updates,StringIO())
        return trainer,result
    finally:
        for pipe in trainer.pipes:
            pipe.send(('close',None))
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()
        for pipe in trainer.pipes:
            pipe.close()


def test_fast_worker_advances_and_every_worker_refills_after_terminal():
    trainer,(_,_,low,bootstrap) = fake_collect(200)
    assert trainer.steps==200
    assert trainer.last_collection['worker_samples']==[100,100]
    assert trainer.last_collection['maximum_worker_lead_steps']>25
    for sequence in low:
        assert [float(step.obs[0]) for step in sequence]==list(range(100))
        assert sum(step.done for step in sequence)==14
    np.testing.assert_equal(bootstrap,[100.,100.])


def test_tail_budget_is_balanced_and_exact():
    trainer,(_,_,low,_) = fake_collect(53)
    assert trainer.steps==53
    assert trainer.last_collection['worker_quotas']==[27,26]
    assert [len(sequence) for sequence in low]==[27,26]


def test_frozen_lower_collects_high_level_samples():
    trainer,(high,_,low,_) = fake_collect(53,False)
    assert trainer.steps==53 and all(high) and low==[[],[]]


def test_gae_bootstraps_each_worker_and_stops_at_episode_end():
    def step(value,reward,done=False):
        return Transition(np.zeros(1,dtype=np.float32),0,value,0.,reward,done)
    batch = make_batch([[step(1.,2.),step(3.,4.,True)],[],[step(5.,6.)]],
                       [900.,800.,7.],.9)
    np.testing.assert_allclose(batch['adv'].numpy(),[3.7+.9*.95,1.,7.3],rtol=1e-6)
