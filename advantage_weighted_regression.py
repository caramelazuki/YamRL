"""Monte Carlo advantage-weighted regression over complete raw byte frames."""

from collections import deque
from math import isfinite, log
from random import Random

import torch

from byte_wire import MAX_FRAME_BYTES
from uactions.codec import decode, encode


DEFAULT_REPLAY_CAPACITY = 100_000


class AdvantageWeightedRegression:
    """Fit value and policy on uniformly sampled recent experience (Peng et al., 2019)."""

    def __init__(self, seed: int, gamma: float = 0.99, *,
                 capacity: int = DEFAULT_REPLAY_CAPACITY, batch_size: int = 32,
                 beta: float = 0.05, maximum_weight: float = 20.0):
        if not 0.0 <= gamma <= 1.0 or not isfinite(beta) or beta <= 0.0:
            raise ValueError('AWR requires a valid discount and a finite positive temperature')
        if not isfinite(maximum_weight) or maximum_weight < 1.0:
            raise ValueError('The maximum AWR weight must be finite and at least one')
        if (type(capacity) is not int or type(batch_size) is not int
                or not 1 <= batch_size <= capacity):
            raise ValueError('AWR replay capacity must fit a positive integer batch size')
        self._config = {'gamma': float(gamma), 'capacity': capacity, 'batch_size': batch_size,
                        'beta': float(beta), 'maximum_weight': float(maximum_weight)}
        self._random = Random(seed)
        self._pending = deque(maxlen=capacity)
        self._replay = []
        self._cursor = 0
        self.updates = 0

    @property
    def replay_size(self):
        return len(self._replay)

    def observe(self, observation, frame: bytes, reward: float, ended: bool):
        """Store an attempt and finalize its discounted return when the path ends."""
        if type(frame) is not bytes or not 0 < len(frame) <= MAX_FRAME_BYTES:
            raise ValueError('AWR needs a complete emitted byte frame')
        reward = float(reward)
        if not isfinite(reward):
            raise ValueError('AWR reward must be finite')
        self._pending.append((encode(observation), frame, reward))
        if not ended:
            return
        discounted = 0.0
        entries = []
        for state, action, reward in reversed(self._pending):
            discounted = reward + self._config['gamma'] * discounted
            if not isfinite(discounted):
                raise ValueError('AWR return must be finite')
            entries.append((state, action, discounted))
        for entry in reversed(entries):
            if self._cursor == len(self._replay):
                self._replay.append(entry)
            else:
                self._replay[self._cursor] = entry
            self._cursor = (self._cursor + 1) % self._config['capacity']
        self._pending.clear()

    @staticmethod
    def _step(policy, optimizer, loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()

    def update(self, policy, optimizer) -> bool:
        """Fit the value baseline, then regress the policy on weighted frame likelihoods."""
        batch_size = self._config['batch_size']
        if self.replay_size < batch_size:
            return False
        indices = self._random.sample(range(self.replay_size), batch_size)
        states, frames, returns = zip(*(self._replay[index] for index in indices))
        observations = [decode(state) for state in states]
        value = torch.stack([policy.value(obs).reshape(()) for obs in observations])
        targets = value.new_tensor(returns)
        self._step(policy, optimizer, 0.5 * (targets - value).square().mean())

        with torch.no_grad():
            value = torch.stack([policy.value(obs).reshape(()) for obs in observations])
            advantage = targets - value
            # Approximate the reference implementation's replay-wide normalization
            # with the statistics of the uniformly sampled minibatch.
            advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-5)
            log_weights = (advantage / self._config['beta']).clamp_max(log(self._config['maximum_weight']))
            weights = log_weights.exp()
        log_probs = torch.stack([policy.frame_log_probability(obs, frame).reshape(())
                                 for obs, frame in zip(observations, frames)])
        self._step(policy, optimizer, -(weights * log_probs).mean())
        self.updates += 1
        return True

    def checkpoint(self):
        return {'format_version': 1, 'config': dict(self._config), 'cursor': self._cursor,
                'updates': self.updates, 'rng': self._random.getstate(),
                'replay': [(state.hex(), frame.hex(), target) for state, frame, target in self._replay],
                'pending': [(state.hex(), frame.hex(), reward) for state, frame, reward in self._pending]}

    @staticmethod
    def _decode_transitions(entries):
        result = []
        for encoded, frame, score in entries:
            encoded, frame = bytes.fromhex(encoded), bytes.fromhex(frame)
            if not encoded or not 0 < len(frame) <= MAX_FRAME_BYTES or not isfinite(score):
                raise ValueError('Invalid AWR transition in checkpoint')
            result.append((encoded, frame, float(score)))
        return result

    def restore(self, state):
        if state.get('format_version') != 1 or state.get('config') != self._config:
            raise ValueError('AWR checkpoint configuration differs')
        cursor, updates = state['cursor'], state['updates']
        replay = self._decode_transitions(state['replay'])
        pending = self._decode_transitions(state['pending'])
        capacity = self._config['capacity']
        if (type(cursor) is not int or not 0 <= cursor < capacity
                or len(replay) > capacity or len(pending) > capacity
                or (len(replay) < capacity and cursor != len(replay))
                or type(updates) is not int or updates < 0):
            raise ValueError('Invalid AWR replay checkpoint')
        self._random.setstate(state['rng'])
        self._replay, self._pending = replay, deque(pending, maxlen=capacity)
        self._cursor, self.updates = cursor, updates
