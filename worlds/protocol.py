"""One Gym-free raw-value connection for numerical and physical worlds.

The endpoint belongs to the environment. It interprets a complete generated
value and returns its public consequence. This connection neither interprets
commands nor reads types, dimensions, ranges, action lists or world metadata.
Gym's own endpoint is constructed lazily and uses the unchanged Gym library.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ChannelResult:
    obs: Any
    reward: float
    terminated: bool
    truncated: bool
    valid: bool
    penalty_applied: bool = False


class InteractionChannel:
    def __init__(self, endpoint):
        self._endpoint = endpoint
        self._env = endpoint  # Opaque environment-side reward-meter compatibility.
        self._observation = None
        self.attempts = self.accepted = self.rejected = 0

    def reset(self, seed: int | None = None):
        self._observation = self._endpoint.reset(seed=seed)
        return self._observation

    def step(self, generated_value):
        self.attempts += 1
        result = self._endpoint.attempt(generated_value)
        if result.valid:
            self.accepted += 1
            self._observation = result.obs
        else:
            self.rejected += 1
        return result

    def close(self):
        return self._endpoint.close()

    def stats(self):
        return {"attempts": self.attempts, "accepted": self.accepted, "rejected": self.rejected}


class GymChannel(InteractionChannel):
    """Compatibility constructor; the inherited connection is exactly shared."""
    def __init__(self, env):
        from .gym_endpoint import GymEndpoint
        super().__init__(GymEndpoint(env))
        self._env = env  # Used only by the existing environment-side reward meter.


def canonical_value(value, space):
    """Legacy endpoint helper, loaded only when a Gym endpoint needs it."""
    from .gym_endpoint import canonical_value as canonical
    return canonical(value, space)
