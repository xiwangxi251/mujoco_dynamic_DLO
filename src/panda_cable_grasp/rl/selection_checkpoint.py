"""Atomic checkpoints after completed PPO updates for the opt-in selection course."""
from pathlib import Path
import hashlib
import json
import time
import os
import datetime as dt
import torch
from stable_baselines3.common.callbacks import BaseCallback


class SelectionRecoveryCheckpoint(BaseCallback):
    def __init__(self, output):
        super().__init__()
        self.output=Path(output)
        self.seen_updates=-1

    def _on_step(self):
        deadline = os.environ.get('TARGET_WIDE_DEADLINE')
        if deadline and dt.datetime.now(dt.timezone.utc).timestamp() >= dt.datetime.fromisoformat(deadline).timestamp()-600:
            return False
        return True

    def _on_rollout_start(self):
        self._save_completed_update()

    def _on_training_end(self):
        self._save_completed_update()

    def _save_completed_update(self):
        updates=int(self.model._n_updates)
        if updates<=0 or updates==self.seen_updates:
            return
        tensors=list(self.model.policy.parameters())
        for state in self.model.policy.optimizer.state.values():
            tensors.extend(v for v in state.values() if torch.is_tensor(v))
        if not all(bool(torch.isfinite(t).all()) for t in tensors):
            raise FloatingPointError('Cannot save a recovery checkpoint with nonfinite state')
        folder=self.output/'recovery_checkpoints';folder.mkdir(parents=True,exist_ok=True)
        target=folder/f'completed_update_{self.num_timesteps}_steps.zip'
        temporary=folder/(target.stem+'.pending.zip')
        self.model.save(temporary)
        temporary.replace(target)
        receipt=dict(version='completed_ppo_update_v1',timesteps=self.num_timesteps,updates=updates,
            parameters_and_optimizer_finite=True,checkpoint=str(target),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),updated_at=time.time())
        temp=self.output/'latest_complete_checkpoint.tmp'
        temp.write_text(json.dumps(receipt,indent=2),encoding='utf8')
        temp.replace(self.output/'latest_complete_checkpoint.json')
        self.seen_updates=updates
