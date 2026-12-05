"""Evaluator-side reward definitions; never imported by a learning module.

Task-specific potential definitions shape the learning reward while preserving
the observations, input validation, transitions, and episode boundaries.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Callable

from .factory import make_channel


def zero_potential(environment):
    return 0.


def doorkey_stage_potential(environment):
    """Two task-defined milestones; no action IDs or navigation instructions.

    Reward measurement may see simulator state; only its scalar difference is
    transmitted.  No position, path, direction, object identity, or milestone
    label is supplied to the learner.
    """
    environment = environment.unwrapped
    carrying = getattr(environment, "carrying", None)
    holds_key = getattr(carrying, "type", None) == "key"
    doors = [cell for cell in environment.grid.grid if getattr(cell, "type", None) == "door"]
    unlocked = bool(doors) and all(not cell.is_locked for cell in doors)
    return .5 if unlocked else .25 if holds_key else 0.


@dataclass(frozen=True)
class RewardConfig:
    schedule: str = "native"
    gamma: float = .99


class AuditedRewardChannel:
    """One generic channel wrapper with optional environment-side potential.

    An additional ``native_reward`` field is evaluation bookkeeping. Episode
    diagnostics here accumulate accepted transitions on the environment clock.
    The training runner records learning rewards on the candidate clock.
    """
    def __init__(self, channel, potential: Callable = zero_potential, gamma=.99):
        if not 0 <= gamma <= 1:
            raise ValueError("Discount must be in [0, 1]")
        self.channel, self.potential, self.gamma = channel, potential, float(gamma)
        self.episodes = []
        self.reset_serial = -1
        self._ready = False

    def _measure(self):
        value = float(self.potential(self.channel._env))
        if not math.isfinite(value):
            raise ValueError("Reward potential must be finite")
        return value

    def reset(self, seed=None):
        observation = self.channel.reset(seed=seed)
        self.reset_serial += 1
        self.reset_seed = seed
        self.previous_potential = self._measure()
        self.initial_potential = self.previous_potential
        self.native_return, self.accepted_learning_return = 0., 0.
        self.native_discounted_return, self.accepted_learning_discounted_return = 0., 0.
        self.accepted_steps = 0
        self.max_potential = self.previous_potential
        self._ready = True
        return observation

    def step(self, generated_value):
        if not self._ready:
            raise RuntimeError("Reset the reward channel before interacting")
        result = self.channel.step(generated_value)
        native_reward = float(result.reward)
        result.native_reward = native_reward
        result.reward_potential_delta = 0.
        if not result.valid:
            return result
        measured = self._measure()
        self.max_potential = max(self.max_potential, measured)
        # Native termination uses zero next-state potential. An episode
        # cut short by a time limit uses the measured next-state potential.
        # AWR uses zero continuation value at every episode boundary.
        following = 0. if result.terminated else measured
        shaping = self.gamma * following - self.previous_potential
        result.reward = native_reward + shaping
        result.reward_potential_delta = shaping
        discount = self.gamma ** self.accepted_steps
        self.native_return += native_reward
        self.accepted_learning_return += result.reward
        self.native_discounted_return += discount * native_reward
        self.accepted_learning_discounted_return += discount * result.reward
        self.accepted_steps += 1
        self.previous_potential = following
        if result.terminated or result.truncated:
            telescoping = -self.initial_potential + self.gamma**self.accepted_steps * following
            self.episodes.append({"reset_serial": self.reset_serial, "reset_seed": self.reset_seed,
                "native_return": self.native_return, "accepted_learning_return": self.accepted_learning_return,
                "native_discounted_return": self.native_discounted_return,
                "accepted_learning_discounted_return": self.accepted_learning_discounted_return,
                "accepted_steps": self.accepted_steps, "terminated": bool(result.terminated),
                "truncated": bool(result.truncated), "max_potential": self.max_potential,
                "initial_potential": self.initial_potential, "final_potential": following,
                "discounted_shaping_telescoping_residual":
                    self.accepted_learning_discounted_return-self.native_discounted_return-telescoping})
            self._ready = False
        return result

    def close(self):
        self.channel.close()

    def stats(self):
        return self.channel.stats()


class AuditedRewardFactory:
    """Apply one declared reward schedule across a task suite.

    The conditional here selects only the task's reward definition. All tasks
    use the same channel wrapper; no learning/controller rule receives a name.
    """
    def __init__(self, config=None, base_factory=make_channel):
        self.config = config or RewardConfig()
        if self.config.schedule not in ("native", "progress"):
            raise ValueError("Unknown declared reward schedule")
        self.base_factory = base_factory
        self.channels = []

    def __call__(self, task):
        potential = (doorkey_stage_potential if self.config.schedule == "progress" and task == "doorkey"
                     else zero_potential)
        channel = AuditedRewardChannel(self.base_factory(task), potential, self.config.gamma)
        self.channels.append((task, potential.__name__, channel))
        return channel

    def audit(self):
        return {"reward_config": asdict(self.config), "channel_observations_and_actuation_unchanged": True,
            "task_specific_reward_definition_declared": self.config.schedule == "progress",
            "milestone_completion_is_not_task_completion": True,
            "channels": [{"task": task, "potential_definition": definition, "episodes": channel.episodes}
                         for task, definition, channel in self.channels]}
