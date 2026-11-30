"""Remote task-space policy adapters for the shared benchmark runner."""
from __future__ import annotations

import atexit
from collections import deque
import time

import numpy as np

from ..dynamicvla.adapter import DynamicVLATaskSpaceAdapter, make_dynamicvla_observation

_PI05_CLIENTS = {}
_DYNAMICVLA_BRIDGES = {}


class _DynamicVLABridge:
    def __init__(self, host, observation_port, action_port, timeout, execute_steps):
        import zmq
        from ..cli.run_dynamicvla import _wait_for_message
        self.context = zmq.Context()
        self.observations = self.context.socket(zmq.PUB)
        self.actions = self.context.socket(zmq.PULL)
        self.observations.setsockopt(zmq.SNDHWM, 1)
        self.actions.setsockopt(zmq.RCVHWM, 4)
        self.observations.bind(f"tcp://{host}:{observation_port}")
        self.actions.bind(f"tcp://{host}:{action_port}")
        handshake = _wait_for_message(self.actions, "vla", timeout)
        if not handshake or handshake.get("protocol") != "dynamicvla_sync_v1":
            self.close()
            raise RuntimeError("DynamicVLA synchronous handshake failed")
        if int(handshake.get("execute_steps", -1)) != execute_steps:
            self.close()
            raise ValueError("DynamicVLA client/server execute_steps mismatch")
        self.handshake = handshake
        time.sleep(.25)
        atexit.register(self.close)

    def close(self):
        if self.context is not None:
            self.observations.close(linger=0)
            self.actions.close(linger=0)
            self.context.term()
            self.context = None


class RemotePolicy:
    """Keep a connection alive across episodes; adapt both VLA protocols."""
    def __init__(self, env, method, job):
        self.env = env
        self.method = method
        self.job = job
        self.adapter = DynamicVLATaskSpaceAdapter(env)
        self.result = "running"
        self.finished = False
        self._pending = deque()
        self._history = []
        self._inference_count = 0
        self._index = 0
        self._history_delivered = False
        self._ee_path = []
        if method == "pi05":
            key = (job["policy_host"], job["policy_port"])
            if key not in _PI05_CLIENTS:
                from openpi_client.websocket_client_policy import WebsocketClientPolicy
                _PI05_CLIENTS[key] = WebsocketClientPolicy(host=key[0], port=key[1])
            self.client = _PI05_CLIENTS[key]
        elif method == "dynamicvla":
            key = (job["dynamicvla_host"], job["dynamicvla_observation_port"],
                   job["dynamicvla_action_port"], job["execute_steps"])
            if key not in _DYNAMICVLA_BRIDGES:
                _DYNAMICVLA_BRIDGES[key] = _DynamicVLABridge(*key[:3], job["remote_timeout"], key[3])
            self.client = _DYNAMICVLA_BRIDGES[key]
        else:
            raise ValueError(f"unsupported remote policy: {method}")

    def reset(self):
        self.adapter.reset()
        self.result = "running"
        self.finished = False
        self._pending.clear()
        self._history.clear()
        self._inference_count = 0
        self._index = 0
        self._history_delivered = False
        self._ee_path.clear()
        if self.method == "dynamicvla":
            from ..cli.run_dynamicvla import _recv_latest
            _recv_latest(self.client.actions)

    def action(self):
        if self.method == "pi05":
            from ..cli.run_pi05 import _model_actions_to_wire, _observation
            observation = _observation(self.env, self.job["instruction"])
            if not self.env.policy_ready:
                self._history.append(observation)
                return self.env.ready_ctrl.copy()
            if not self._history_delivered:
                observe = getattr(self.client, "observe_history", None)
                if callable(observe):
                    observe(self._history)
                self._history_delivered = True
            if not self._pending:
                response = self.client.infer(observation)
                _, wires = _model_actions_to_wire(np.asarray(response["actions"]), self.job["execute_steps"])
                self._pending.extend(wires)
                self._inference_count += 1
            self.adapter.set_model_action(self._pending.popleft())
        else:
            from ..cli.run_dynamicvla import _wait_for_sync_action
            observation = make_dynamicvla_observation(
                self.env, self.job["instruction"] if self._index == 0 else None,
                index=self._index, dt_scale=1.0)
            if not self.env.policy_ready:
                self._history.append(observation)
                return self.env.ready_ctrl.copy()
            observation.update(sync_mode=True, sync_index=self._index,
                               execute_steps=self.job["execute_steps"])
            if self._index == 0 and self.client.handshake.get("warmup_observation_history"):
                observation["warmup_observations"] = self._history
            self.client.observations.send_pyobj(observation)
            message = _wait_for_sync_action(self.client.actions, self._index, self.job["remote_timeout"])
            if message is None:
                raise TimeoutError(f"DynamicVLA action timed out at {self._index}")
            self.adapter.set_model_action(message["action"])
            self._inference_count += 1
            self._index += 1
        self._ee_path.append(self.env.hand_position.copy())
        return self.adapter.action()

    def finish_episode(self, scenario_name, episode, success):
        if self.method == "dynamicvla":
            from ..cli.run_dynamicvla import _send_until_ack
            payload = {"env_name": scenario_name, "eps_name": f"trial_{episode:03d}",
                       "success": bool(success), "ee_path": np.asarray(self._ee_path).reshape(-1, 3)}
            ack = _send_until_ack(self.client.observations, self.client.actions, payload,
                                  self.job["remote_timeout"])
            if ack is None:
                raise TimeoutError("DynamicVLA client did not acknowledge episode result")

    def policy_info(self):
        return {"remote_inference_count": self._inference_count}
