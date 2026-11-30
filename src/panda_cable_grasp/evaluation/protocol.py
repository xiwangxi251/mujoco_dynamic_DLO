"""Shared policy-runner warm-up and episode outcome checks."""

import numpy as np


def warmup_transitions(env, observe):
    """Yield recorded ready commands while collecting observation history."""
    while not env.policy_ready:
        observe()
        action = env.ready_ctrl.copy()
        transition = env.step(action)
        yield action, transition
        if transition[2] or transition[3]:
            return


def episode_outcome(info, terminated, truncated) -> dict:
    """Return the environment's task score independent of policy diagnostics."""
    info = dict(info)
    success = bool(terminated)
    reason = info.get("termination_reason")
    if (bool(info["ever_success"]) != success or (reason == "success") != success
            or success and truncated):
        raise RuntimeError("Inconsistent environment episode result")
    info["base_success"] = success
    info["success"] = success
    return info


def predict_ready_vector_action(model, env, observations, ready):
    """Hold all warming VecEnv workers without calling the actor for them."""
    actions = np.zeros((env.num_envs, *env.action_space.shape), dtype=env.action_space.dtype)
    if np.any(ready):
        batch = ({key: values[ready] for key, values in observations.items()}
                 if isinstance(observations, dict) else observations[ready])
        actions[ready], _ = model.predict(batch, deterministic=True)
    return actions
