"""Native CartPole driven by a continuous scalar force, without a Gym API.

The canonical parameters, explicit-Euler dynamics, failure thresholds and +1
reward follow Gymnasium v1.4.0 CartPole. The reset angle defaults to a uniform
range of ±10 degrees. The other three initial state components use the original
reset distribution. The world accepts a float force in newtons within private
magnitude limits. The upper limit guards against numerical overflow.

Source: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/gymnasium/envs/classic_control/cartpole.py
License: https://github.com/Farama-Foundation/Gymnasium/blob/v1.4.0/LICENSE

Adapted dynamics are distributed under the MIT License:
Copyright (c) 2016 OpenAI
Copyright (c) 2022 Farama Foundation

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""
from __future__ import annotations

import math
from numbers import Real

import numpy as np

from worlds.protocol import ChannelResult


DEFAULT_INITIAL_ANGLE_RAD = math.radians(10.0)


class ContinuousCartPole:
    """Environment-side reset/attempt/close endpoint with opaque force input.

    ``reset(seed=None)`` returns only ``float32[4]``. ``attempt(value)`` accepts
    a finite Python/NumPy float scalar within the private world force limits.
    Wrong types, structures or out-of-range magnitudes are rejected without advancing
    physics or the 500-accepted-step clock. The caller accounts for trial cost.
    Each accepted step returns reward 1, including a physical failure step.
    Surviving 500 accepted steps causes truncation; physical failure terminates.
    ``initial_angle_rad`` sets the half-width of the uniform reset angle range.
    """

    def __init__(self, *, world_seed=0, maximum_abs_force=1_000_000.0, minimum_abs_force=0.0,
                 initial_angle_rad=DEFAULT_INITIAL_ANGLE_RAD):
        if (isinstance(maximum_abs_force, (bool, np.bool_))
                or not isinstance(maximum_abs_force, Real)
                or not math.isfinite(float(maximum_abs_force))
                or not 0 < float(maximum_abs_force) <= 1_000_000.0):
            raise ValueError("World force limit must be finite, positive and at most 1000000 newtons")
        self._maximum_abs_force = float(maximum_abs_force)
        force_error = "World force minimum must be finite and between zero and the maximum"
        if isinstance(minimum_abs_force, (bool, np.bool_)) or not isinstance(minimum_abs_force, Real):
            raise ValueError(force_error)
        try:
            force_minimum = float(minimum_abs_force)
        except (OverflowError, ValueError) as error:
            raise ValueError(force_error) from error
        if not math.isfinite(force_minimum) or not 0.0 <= force_minimum <= self._maximum_abs_force:
            raise ValueError(force_error)
        self._minimum_abs_force = force_minimum
        angle_error = "Initial angle must be finite and nonnegative, in radians"
        if isinstance(initial_angle_rad, (bool, np.bool_)) or not isinstance(initial_angle_rad, Real):
            raise ValueError(angle_error)
        try:
            angle_limit = float(initial_angle_rad)
        except (OverflowError, ValueError) as error:
            raise ValueError(angle_error) from error
        if not math.isfinite(angle_limit) or angle_limit < 0.0:
            raise ValueError(angle_error)
        self._initial_angle_rad = angle_limit
        self._gravity = 9.8
        self._cart_mass = 1.0
        self._pole_mass = 0.1
        self._total_mass = self._cart_mass + self._pole_mass
        self._half_length = 0.5
        self._polemass_length = self._pole_mass * self._half_length
        self._tau = 0.02
        self._angle_threshold = 12 * 2 * math.pi / 360
        self._position_threshold = 2.4
        self._maximum_steps = 500
        self._rng = np.random.default_rng(world_seed)
        self._state = None
        self._ready = self._ended = self._closed = False
        self._episode_steps = 0
        self._attempts = self._accepted = self._rejected = 0

    def _observation(self):
        return self._state.astype(np.float32, copy=True)

    def reset(self, seed=None):
        if self._closed:
            raise RuntimeError("A closed world cannot be reset")
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        base_half_width = 0.05
        self._state = self._rng.uniform(low=-base_half_width, high=base_half_width, size=(4,))
        if self._initial_angle_rad != base_half_width:
            self._state[2] = (self._state[2] / base_half_width) * self._initial_angle_rad
        self._episode_steps = 0
        self._ready, self._ended = True, False
        return self._observation()

    def _force(self, value):
        # Integer IDs, booleans, strings and even singleton arrays/lists are not
        # silently reinterpreted as actuator forces. Type is part of world I/O.
        if not isinstance(value, (float, np.floating)):
            return None
        try:
            force = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(force) or not self._minimum_abs_force <= abs(force) <= self._maximum_abs_force:
            return None
        return force

    def _next_state(self, force):
        x, velocity, angle, angular_velocity = self._state
        cosine, sine = np.cos(angle), np.sin(angle)
        intermediate = (force + self._polemass_length * np.square(angular_velocity) * sine) / self._total_mass
        angular_acceleration = (self._gravity * sine - cosine * intermediate) / (
            self._half_length * (4.0 / 3.0 - self._pole_mass * np.square(cosine) / self._total_mass)
        )
        acceleration = intermediate - self._polemass_length * angular_acceleration * cosine / self._total_mass
        return np.array((
            x + self._tau * velocity,
            velocity + self._tau * acceleration,
            angle + self._tau * angular_velocity,
            angular_velocity + self._tau * angular_acceleration,
        ), dtype=np.float64)

    def attempt(self, value):
        if not self._ready or self._ended or self._closed:
            raise RuntimeError("Reset an open world before a force attempt")
        self._attempts += 1
        force = self._force(value)
        following = None
        if force is not None:
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    candidate = self._next_state(force)
                if np.isfinite(candidate).all() and np.all(np.abs(candidate) <= np.finfo(np.float32).max):
                    following = candidate
            except (FloatingPointError, OverflowError, ValueError):
                pass
        if following is None:
            self._rejected += 1
            return ChannelResult(self._observation(), 0.0, False, False, False)
        self._state = following
        self._episode_steps += 1
        self._accepted += 1
        x, _, angle, _ = self._state
        terminated = bool(abs(x) > self._position_threshold or abs(angle) > self._angle_threshold)
        truncated = bool(not terminated and self._episode_steps >= self._maximum_steps)
        self._ended = terminated or truncated
        return ChannelResult(self._observation(), 1.0, terminated, truncated, True)

    def stats(self):
        return {"attempts": self._attempts, "accepted": self._accepted, "rejected": self._rejected}

    def close(self):
        self._closed, self._ready = True, False


NativeContinuousCartPole = ContinuousCartPole
