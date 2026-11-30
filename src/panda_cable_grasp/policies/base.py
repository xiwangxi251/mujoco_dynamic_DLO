"""Minimal pluggable interface for environment-bound rollout policies."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class BasePolicy(Protocol):
    """Policy contract used by task-space and scripted episode runners."""

    @property
    def finished(self) -> bool: ...

    def reset(self) -> None: ...

    def action(self) -> np.ndarray: ...

    def policy_info(self) -> dict: ...
