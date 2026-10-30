import json
import zipfile
import numpy as np
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CallbackList
from panda_cable_grasp.rl.selection_checkpoint import SelectionRecoveryCheckpoint


class FiniteEnv(gym.Env):
    observation_space=gym.spaces.Box(-1,1,(109,),dtype=np.float32)
    action_space=gym.spaces.Box(-1,1,(5,),dtype=np.float32)
    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        return np.zeros(109,dtype=np.float32),{}
    def step(self,action):
        return np.zeros(109,dtype=np.float32),float(-np.square(action).sum()),False,False,{}


def test_completed_update_checkpoint_is_loadable_and_optimizer_preserved(tmp_path):
    model=PPO('MlpPolicy',FiniteEnv(),n_steps=4,batch_size=4,n_epochs=1,device='cpu')
    model.learn(total_timesteps=8,callback=SelectionRecoveryCheckpoint(tmp_path))
    receipt=json.loads((tmp_path/'latest_complete_checkpoint.json').read_text())
    assert receipt['timesteps']==8 and receipt['updates']==2
    assert receipt['parameters_and_optimizer_finite']
    assert not list((tmp_path/'recovery_checkpoints').glob('*.pending.zip'))
    restored=PPO.load(receipt['checkpoint'],device='cpu')
    assert restored.num_timesteps==8 and restored._n_updates==2
    assert restored.policy.optimizer.state
    restored.set_env(FiniteEnv())
    restored.learn(total_timesteps=4,reset_num_timesteps=False)
    assert restored.num_timesteps==12
