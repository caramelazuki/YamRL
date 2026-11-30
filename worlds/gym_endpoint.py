"""Environment-side Gym adaptation; no change to the native Gym simulator.

Canonicalization preserves the former numerical rule. Metadata is confined
to this Gym endpoint and is never returned to the common connection or learner.
"""
from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from .protocol import ChannelResult


def _integer_tree(value: Any) -> bool:
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        return True
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "iu"
    return isinstance(value, (list, tuple)) and all(_integer_tree(v) for v in value)


def _numeric_tree(value: Any) -> bool:
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        return bool(np.isfinite(value))
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "iuf" and bool(np.isfinite(value).all())
    return isinstance(value, (list, tuple)) and all(_numeric_tree(v) for v in value)


def canonical_value(value: Any, space: gym.spaces.Space) -> Any:
    if isinstance(space, gym.spaces.Discrete):
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
            raise TypeError("integer required")
        return int(value)
    if isinstance(space, gym.spaces.Box):
        if space.dtype.kind in "iu":
            if not _integer_tree(value):
                raise TypeError("integer data required")
            return _lossless_integer_array(value, space.dtype)
        if not _numeric_tree(value):
            raise TypeError("numeric data required")
        return np.asarray(value, dtype=space.dtype)
    if isinstance(space, (gym.spaces.MultiDiscrete, gym.spaces.MultiBinary)):
        if not _integer_tree(value):
            raise TypeError("integer data required")
        return _lossless_integer_array(value, space.dtype)
    if isinstance(space, gym.spaces.Tuple):
        if not isinstance(value, (list, tuple)) or len(value) != len(space.spaces):
            raise TypeError("tuple structure required")
        return tuple(canonical_value(v, s) for v, s in zip(value, space.spaces))
    if isinstance(space, gym.spaces.Dict):
        if not isinstance(value, dict) or set(value) != set(space.spaces):
            raise TypeError("dictionary structure required")
        return {k: canonical_value(v, space.spaces[k]) for k, v in value.items()}
    return value


def _lossless_integer_array(value: Any, dtype: Any) -> np.ndarray:
    source = np.asarray(value)
    converted = np.asarray(value, dtype=dtype)
    if source.shape != converted.shape or any(int(a) != int(b) for a, b in zip(source.flat, converted.flat)):
        raise ValueError("integer conversion would change a value")
    return converted


class GymEndpoint:
    def __init__(self, env):
        self._env = env
        self._observation = None

    def reset(self, seed=None):
        self._observation, _ = self._env.reset(seed=seed)
        return self._observation

    def attempt(self, generated_value):
        try:
            value = canonical_value(generated_value, self._env.action_space)
            valid = bool(self._env.action_space.contains(value))
        except (TypeError, ValueError, OverflowError, IndexError, KeyError):
            valid = False
        if not valid:
            return ChannelResult(self._observation, 0.0, False, False, False)
        observation, reward, terminated, truncated, _ = self._env.step(value)
        self._observation = observation
        return ChannelResult(observation, float(reward), bool(terminated), bool(truncated), True)

    def close(self):
        self._env.close()
