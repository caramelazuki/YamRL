"""A force-controlled grid with a wall and one opening."""
from __future__ import annotations

import math
from collections import deque
from itertools import product
from numbers import Real

import numpy as np

from .protocol import ChannelResult


_SIDE = 8
_GOAL = (_SIDE - 1, _SIDE - 1)
WALLS = frozenset((2, column) for column in range(_SIDE) if column != 3)
_DISPLACEMENTS = tuple(product((-1, 0, 1), repeat=2))


def _permitted_destination(position, proposed):
    if proposed in WALLS:
        return position
    row, column = position
    next_row, next_column = proposed
    if row != next_row and column != next_column:
        if (row, next_column) in WALLS or (next_row, column) in WALLS:
            return position
    return proposed


def _distances_to_goal():
    """Count the shortest traversable number of moves from each cell."""
    distances = {_GOAL: 0}
    remaining = deque([_GOAL])
    while remaining:
        row, column = position = remaining.popleft()
        for row_move, column_move in _DISPLACEMENTS:
            neighbor = (row + row_move, column + column_move)
            if (not all(0 <= axis < _SIDE for axis in neighbor)
                    or neighbor in WALLS or neighbor in distances):
                continue
            if _permitted_destination(position, neighbor) == neighbor:
                distances[neighbor] = distances[position] + 1
                remaining.append(neighbor)
    return distances


_DISTANCES = _distances_to_goal()
_MAX_DISTANCE = max(_DISTANCES.values())


class NativeForceGridworld:
    """An 8-by-8 grid with rotated, saturated force dynamics and a wall.

    The public connection is reset(seed) -> raw float32 observation and
    attempt(value) -> ChannelResult. Only the world interprets the two numbers
    as actuator signals. No Env, Space, action ID, or navigation vocabulary is
    used, and no simulator info dictionary is returned.
    """

    def __init__(self, *, world_seed=0, gamma=.99):
        if not isinstance(gamma, Real) or not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError('Reward discount must be finite and in [0,1]')
        self._side = _SIDE
        self._start_side = 2
        self._goal = np.asarray(_GOAL, dtype=np.int64)
        self._maximum_steps = 128
        self._gamma = float(gamma)
        self._rng = np.random.default_rng(world_seed)
        angle = float(self._rng.uniform(0.,2.*math.pi))
        cosine, sine = math.cos(angle),math.sin(angle)
        self._body_matrix = np.asarray([[cosine,-sine],[sine,cosine]], dtype=np.float64)
        self._position = None
        self._ready = self._ended = self._closed = False
        self._episode_steps = 0
        self._attempts = self._accepted = self._rejected = 0

    def _observation(self):
        return self._position.astype(np.float32, copy=True)

    def _potential(self):
        return -0.25 * _DISTANCES[tuple(self._position)] / _MAX_DISTANCE

    @staticmethod
    def _actuator_signal(value):
        # This is a world-side physical input contract, not metadata exported
        # to the programme search. Wrong structure is rejected, never repaired.
        if isinstance(value,np.ndarray):
            if value.ndim != 1 or value.shape != (2,) or value.dtype.kind not in 'iuf':
                return None
        elif isinstance(value,(list,tuple)):
            if len(value) != 2 or any(isinstance(number,(bool,np.bool_)) or not isinstance(number,Real) for number in value):
                return None
        else:
            return None
        try:
            signal = np.asarray(value,dtype=np.float64)
        except (TypeError,ValueError,OverflowError):
            return None
        return signal if signal.shape == (2,) and np.isfinite(signal).all() else None

    def reset(self, seed=None):
        if self._closed:
            raise RuntimeError('A closed world cannot be reset')
        rng = self._rng if seed is None else np.random.default_rng(seed)
        # Sample uniformly from the four cells in the upper-left corner.
        cell = int(rng.integers(self._start_side ** 2))
        row, col = divmod(cell, self._start_side)
        self._position = np.asarray([row, col], dtype=np.int64)
        self._episode_steps = 0
        self._ready, self._ended = True,False
        return self._observation()

    def attempt(self, value):
        if not self._ready or self._ended or self._closed:
            raise RuntimeError('Reset an open world before an actuator attempt')
        self._attempts += 1
        signal = self._actuator_signal(value)
        if signal is None:
            self._rejected += 1
            return ChannelResult(self._observation(),0.,False,False,False)
        previous = self._potential()
        previous_position = tuple(self._position)
        displacement = self._body_matrix @ np.tanh(signal)
        proposed = np.clip(np.rint(self._position + displacement), 0, self._side - 1).astype(np.int64)
        position = _permitted_destination(previous_position, tuple(proposed))
        self._position = np.asarray(position, dtype=np.int64)
        self._episode_steps += 1
        self._accepted += 1
        terminated = position == _GOAL
        truncated = not terminated and self._episode_steps >= self._maximum_steps
        following = 0.0 if terminated else self._potential()
        reward = float(terminated) + self._gamma * following - previous
        if position == previous_position:
            reward -= 0.01
        self._ended = terminated or truncated
        return ChannelResult(self._observation(), reward, terminated, truncated, True)

    def stats(self):
        return {'attempts':self._attempts,'accepted':self._accepted,'rejected':self._rejected}

    def close(self):
        self._closed, self._ready = True,False
