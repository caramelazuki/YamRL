"""A small physical world receiving opaque actuator signals, without Gym.

The world supplies its body, two actuator channels, numeric position sensors,
a corner target, and a reward definition. The agent is not given the body's
rotation, actuator arity/range, target coordinates, or a direction-command list.
This is an explicit initial embodiment, not an assumption-free action domain.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np

from .protocol import ChannelResult


class NativeForceGridworld:
    """An 8-by-8 grid with first-order rotated, saturated force dynamics.

    The public connection is reset(seed) -> raw float32 observation and
    attempt(value) -> ChannelResult. Only the world interprets the two numbers
    as actuator signals. No Env, Space, action ID, or navigation vocabulary is
    used, and no simulator info dictionary is returned.
    """

    def __init__(self, *, world_seed=0, gamma=.99):
        if not isinstance(gamma, Real) or not math.isfinite(gamma) or not 0 <= gamma <= 1:
            raise ValueError('Reward discount must be finite and in [0,1]')
        self._side = 8
        self._start_side = 2
        far_edge = self._side - 1
        self._goal = np.asarray([far_edge, far_edge], dtype=np.int64)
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
        distance = float(np.linalg.norm(self._position-self._goal))
        return -.25*distance/(math.sqrt(2.)*(self._side-1))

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
        displacement = self._body_matrix @ np.tanh(signal)
        self._position = np.clip(np.rint(self._position+displacement),0,self._side-1).astype(np.int64)
        self._episode_steps += 1
        self._accepted += 1
        terminated = bool(np.array_equal(self._position,self._goal))
        truncated = bool(not terminated and self._episode_steps >= self._maximum_steps)
        following = 0. if terminated else self._potential()
        reward = float(terminated)+self._gamma*following-previous
        self._ended = terminated or truncated
        return ChannelResult(self._observation(),float(reward),terminated,truncated,True)

    def stats(self):
        return {'attempts':self._attempts,'accepted':self._accepted,'rejected':self._rejected}

    def close(self):
        self._closed, self._ready = True,False
