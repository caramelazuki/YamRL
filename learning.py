"""Shared experiment settings and fixed-policy evaluation."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from time import perf_counter

import torch

from continuous_cartpole import DEFAULT_INITIAL_ANGLE_RAD

TASKS = ('doorkey', 'gridworld', 'cartpole')
WINDOW = 20
TARGET = 16


@dataclass(frozen=True)
class Config:
    model_seed: int
    train_reset_seed: int
    eval_reset_seed: int
    max_episode_attempts: int = 100000
    eval_episodes: int = 20
    update_interval: int = 32
    invalid_penalty: float = 0.1
    gamma: float = 0.99
    learning_rate: float = 0.001
    initial_angle_rad: float = DEFAULT_INITIAL_ANGLE_RAD
    minimum_abs_force: float = 0.0

    def __post_init__(self):
        if not isfinite(self.initial_angle_rad) or self.initial_angle_rad < 0.0:
            raise ValueError('initial_angle_rad must be finite and nonnegative')
        if not isfinite(self.minimum_abs_force) or self.minimum_abs_force < 0.0:
            raise ValueError('minimum_abs_force must be finite and nonnegative')


def is_goal(task, episode):
    if task in ('doorkey', 'gridworld'):
        return episode['terminated'] is True
    return (episode['terminated'] is False and episode['truncated'] is True
            and episode['accepted_steps'] == 500)


def state_digest(policy):
    digest = sha256()
    for name, tensor in policy.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def evaluate(policy, bridge, channel, trace_transition, *, task, reset_seed, sample_seed):
    started = perf_counter()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(sample_seed)
        event = bridge.reset(seed=reset_seed)
        while bridge.remaining_queries() and not (event.get('terminated') or event.get('truncated')):
            value, _, _ = policy.sample(event['observation_view'])
            previous, event = event, bridge.attempt(value)
            trace_transition(previous, event, value)
    counts = bridge.counts()
    ended = bool(event.get('terminated') or event.get('truncated'))
    return {'bridge_counts': asdict(counts),
            'best_accepted_steps_in_episode': counts.accepted,
            'successes': sum(is_goal(task, episode) for episode in channel.episodes),
            'end_reason': 'native_end' if ended else 'candidate_budget',
            'episodes': channel.episodes, 'seconds': {'wall': perf_counter() - started},
            'reset_seed': reset_seed, 'sample_seed': sample_seed}
