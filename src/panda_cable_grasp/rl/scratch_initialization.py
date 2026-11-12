"""Record fresh target-policy initialization without changing its parameters."""
import hashlib

import torch

VERSION = 'target_scratch_std1_v1'


def record_scratch_initialization(model):
    if model.num_timesteps != 0 or model._n_updates != 0 or model.policy.optimizer.state:
        raise ValueError('Scratch initialization requires zero samples, updates and optimizer state')
    if model.gamma != .995 or not torch.equal(model.policy.log_std.detach(), torch.zeros_like(model.policy.log_std)):
        raise ValueError('Scratch initialization requires gamma .995 and unit action std')
    weights = model.policy.state_dict()
    for key in ('mlp_extractor.policy_net.0.weight', 'mlp_extractor.value_net.0.weight'):
        if weights[key].shape[1] != 109 or not bool(torch.any(weights[key][:, 99:] != 0)):
            raise ValueError('Scratch target inputs must be randomly initialized, not zero-expanded')
    digest = hashlib.sha256()
    for key, tensor in sorted(weights.items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    model.target_scratch_initialization = dict(
        version=VERSION, source_checkpoint=None, actor='random', critic='random',
        seed=model.seed, initial_action_std=model.policy.log_std.exp().detach().cpu().tolist(),
        initial_policy_sha256=digest.hexdigest(), initial_optimizer_empty=True,
        initial_samples=0, initial_updates=0, target_input_columns='random', gamma=model.gamma)
    return model.target_scratch_initialization


def validate_scratch_resume(model):
    marker = getattr(model, 'target_scratch_initialization', {})
    if not (marker.get('version') == VERSION and marker.get('source_checkpoint') is None
            and marker.get('actor') == marker.get('critic') == 'random'
            and marker.get('initial_action_std') == [1.] * 5
            and marker.get('target_input_columns') == 'random'
            and marker.get('initial_optimizer_empty') is True
            and marker.get('initial_samples') == marker.get('initial_updates') == 0
            and model.gamma == .995):
        raise ValueError('Resume requires a compatible scratch-initialized target checkpoint')
    return marker
