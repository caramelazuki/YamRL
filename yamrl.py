"""Generate raw bytes with one observation-conditioned recurrent policy."""

from __future__ import annotations

import math
from zlib import crc32

import torch
from torch import nn
from torch.distributions import Categorical

from byte_wire import FrameReader, MAX_FRAME_BYTES
from yamrnn import YamRNN


FEATURE_WIDTH = 96
TOKEN_WIDTH = 16
BYTE_COUNT = 256
MODELS = {
    'yamrnn32': ('yamrnn', 32),
    'yamrnn64': ('yamrnn', 64),
    'gru32': ('gru', 32),
    'gru64': ('gru', 64),
}


def observation_features(observation):
    """Encode observations with fixed scaling and separate fields when they fit."""
    contributions = []

    def add(token, value):
        code = crc32(token.encode('utf-8', errors='backslashreplace'))
        sign = -1.0 if code & (1 << 31) else 1.0
        contributions.append((code % FEATURE_WIDTH, sign * value))

    pending = [((), observation)]
    while pending:
        path, value = pending.pop()
        if hasattr(value, 'tolist'):
            value = value.tolist()
        if isinstance(value, dict):
            add(repr(('container', path, 'dict')), 1.0)
            keys = sorted(value, key=repr, reverse=True)
            pending.extend((path + (('key', key),), value[key]) for key in keys)
        elif isinstance(value, (list, tuple)):
            add(repr(('container', path, type(value).__name__)), 1.0)
            pending.extend((path + (('index', index),), value[index])
                           for index in range(len(value) - 1, -1, -1))
        elif type(value) in (int, float):
            try:
                number = float(value)
            except OverflowError:
                number = -math.inf if value < 0 else math.inf
            if math.isfinite(number):
                add(repr(('numeric', path)), number / (1.0 + abs(number)))
            if type(value) is int or not math.isfinite(number):
                add(repr(('typed', path, value)), 1.0)
        elif type(value) in (bool, str, bytes, type(None)):
            add(repr(('typed', path, type(value).__name__, value)), 1.0)
    features = [0.0] * FEATURE_WIDTH
    if len(contributions) <= FEATURE_WIDTH:
        occupied = set()
        collisions = []
        for slot, value in contributions:
            if slot in occupied:
                collisions.append(value)
            else:
                occupied.add(slot)
                features[slot] = value
        # Keep the original slots before placing collisions in unused slots.
        # Zero-valued fields also reserve a slot.
        unused = (slot for slot in range(FEATURE_WIDTH) if slot not in occupied)
        for slot, value in zip(unused, collisions):
            features[slot] = value
    else:
        for slot, value in contributions:
            features[slot] += value
    return torch.tensor(features, dtype=torch.float32).div(4.0).tanh()


class Policy(nn.Module):
    def __init__(self, model='yamrnn32', stateful=False):
        super().__init__()
        if model not in MODELS:
            raise ValueError(f'Unknown recurrent model: {model!r}')
        recurrent, hidden_width = MODELS[model]
        self.model = model
        self.recurrent = recurrent
        self.hidden_width = hidden_width
        self.stateful = stateful
        self.observation_encoder = nn.Sequential(nn.Linear(FEATURE_WIDTH, hidden_width), nn.Tanh())
        if recurrent == 'gru':
            # Match the initialization of shared parameters at the same width.
            with torch.random.fork_rng(devices=[]):
                self.decoder = nn.GRU(TOKEN_WIDTH, hidden_width, batch_first=True)
            YamRNN(TOKEN_WIDTH, hidden_width, batch_first=True)
        else:
            self.decoder = YamRNN(TOKEN_WIDTH, hidden_width, batch_first=True)
        self.start_embedding = nn.Parameter(torch.zeros(TOKEN_WIDTH))
        self.byte_embedding = nn.Embedding(BYTE_COUNT, TOKEN_WIDTH)
        self.byte_logits = nn.Linear(hidden_width, BYTE_COUNT)
        nn.init.zeros_(self.byte_logits.weight)
        nn.init.zeros_(self.byte_logits.bias)
        self.critic = nn.Linear(hidden_width, 1)
        if stateful:
            self.observation_token = nn.Linear(hidden_width, TOKEN_WIDTH)

    def _encode(self, observation):
        return self.observation_encoder(observation_features(observation))

    def _recur(self, embedding, state):
        _, hidden = self.decoder(embedding.reshape(1, 1, -1), state.reshape(1, 1, -1))
        return hidden[0, 0]

    def observe(self, observation, previous_state=None):
        """Encode a fresh observation or advance the accepted observation history."""
        encoded = self._encode(observation)
        if self.stateful and previous_state is not None:
            return self._recur(self.observation_token(encoded), previous_state)
        return encoded

    def value_from_state(self, state):
        return self.critic(state).squeeze(-1)

    def value(self, observation):
        return self.value_from_state(self.observe(observation))

    def sample(self, observation):
        return self.sample_from_state(self.observe(observation))

    def forward(self, observation, frame=None):
        if frame is None:
            return self.sample(observation)
        return self.frame_logits(observation, frame)

    def frame_logits(self, observation, frame):
        """Score each sampled byte given the observation and its recorded prefix."""
        if not isinstance(frame, bytes) or not 1 <= len(frame) <= MAX_FRAME_BYTES:
            raise ValueError('Expected a nonempty raw frame within the proposal length limit')
        state = self._recur(self.start_embedding, self.observe(observation))
        tokens = torch.tensor(list(frame), dtype=torch.long, device=state.device)
        logits = [self.byte_logits(state)]
        for token in tokens[:-1]:
            state = self._recur(self.byte_embedding(token), state)
            logits.append(self.byte_logits(state))
        return torch.stack(logits)

    def frame_log_probability(self, observation, frame):
        logits = self.frame_logits(observation, frame)
        tokens = torch.tensor(list(frame), dtype=torch.long, device=logits.device)
        return Categorical(logits=logits).log_prob(tokens).sum()

    def frame_statistics(self, observation, frame):
        logits = self.frame_logits(observation, frame)
        tokens = torch.tensor(list(frame), dtype=torch.long, device=logits.device)
        distribution = Categorical(logits=logits)
        return distribution.log_prob(tokens).sum(), distribution.entropy().mean()

    def sample_from_state(self, state):
        """Sample a proposal with local byte state and keep the observation state intact."""
        state = self._recur(self.start_embedding, state)
        reader = FrameReader()
        frame = bytearray()
        log_probabilities, entropies = [], []
        for index in range(MAX_FRAME_BYTES):
            distribution = Categorical(logits=self.byte_logits(state))
            token = distribution.sample()
            log_probabilities.append(distribution.log_prob(token))
            entropies.append(distribution.entropy())
            byte = token.item()
            frame.append(byte)
            if reader.feed(byte) or index + 1 == MAX_FRAME_BYTES:
                break
            state = self._recur(self.byte_embedding(token), state)
        return bytes(frame), torch.stack(log_probabilities).sum(), torch.stack(entropies).mean()
