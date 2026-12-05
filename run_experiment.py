"""Reproduce YamRL experiments with stateless YamRNN32 and shared AWR.

Resets and candidate submissions each consume one training query. Checkpoints
contain no live autograd graph: a requested pause waits for the next ordinary
32-candidate update, rather than inserting an additional update. Restoration
replays only the current native episode, without learning from that replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import random
from time import perf_counter

import numpy as np
import torch

from advantage_weighted_regression import AdvantageWeightedRegression, DEFAULT_REPLAY_CAPACITY
from byte_wire import ByteEndpoint, InvalidFrame, MAX_FRAME_BYTES, WIRE_FORMAT, decode_frame
from learning import Config, TARGET, TASKS, WINDOW, evaluate, is_goal, state_digest
from yamrl import Policy
from uactions.codec import decode, encode
from uactions.public_bridge import PublicBridge
from worlds.reward_channels import AuditedRewardFactory, RewardConfig


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=True) + '\n', encoding='utf-8')
    temporary.replace(path)


def atomic_torch(path, value):
    temporary = path.with_name(path.name + '.tmp')
    torch.save(value, temporary)
    temporary.replace(path)


def rng_snapshot():
    kind, keys, position, gaussian, cached = np.random.get_state()
    return {'torch': torch.get_rng_state(), 'python': random.getstate(),
            'numpy': [kind, keys.tolist(), position, gaussian, cached]}


def restore_rng(state):
    torch.set_rng_state(state['torch'])
    random.setstate(state['python'])
    kind, keys, position, gaussian, cached = state['numpy']
    np.random.set_state((kind, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))


def open_log(path, offset=None):
    if offset is None:
        return path.open('w+b')
    stream = path.open('r+b')
    stream.seek(0, 2)
    if stream.tell() < offset:
        stream.close()
        raise RuntimeError(f'Committed log is shorter than checkpoint: {path.name}')
    # Any tail belongs to work after the last atomic checkpoint commit.
    stream.truncate(offset)
    stream.seek(offset)
    return stream


def write_row(stream, row):
    stream.write((json.dumps(row, ensure_ascii=True) + '\n').encode('utf-8'))
    stream.flush()


def transition_row(before, event, value):
    try:
        decoded = decode_frame(value)
    except InvalidFrame:
        decoded_kind, decoded_repr = 'invalid_frame', None
    else:
        decoded_kind, decoded_repr = type(decoded).__name__, repr(decoded)
    return {'episode_query': event['query'], 'codec_hex': encode(value).hex(),
            'wire_hex': value.hex(), 'type': decoded_kind, 'value': decoded_repr,
            'accepted': event['valid'],
            'changed': bool(event['valid'] and before['observation'] != event['observation']),
            'reward': event['reward'], 'terminated': event['terminated'],
            'truncated': event['truncated']}


class Trainer:
    def __init__(self, args):
        self.args = args
        self.config = Config(args.seed, 1000 * args.seed, 300000 + 100 * (args.seed - 3))
        self.model_identity = {'model': 'yamrnn32', 'generator': 'yamrnn_bytes',
                               'hidden_width': 32, 'stateful': False,
                               'wire_format': WIRE_FORMAT,
                               'learning_method': 'advantage_weighted_regression',
                               'initial_angle_rad': self.config.initial_angle_rad,
                               'minimum_abs_force': self.config.minimum_abs_force}
        self.out = args.output
        if args.resume:
            saved = torch.load(self.out / 'checkpoint_latest.pt', map_location='cpu', weights_only=True)
            for key, expected in [*self.model_identity.items(), ('format_version', 1),
                                  ('task', args.task), ('seed', args.seed),
                                  ('source_sha256', args.source_digest),
                                  ('milestone', args.milestone), ('config', asdict(self.config))]:
                if type(saved.get(key)) is not type(expected) or saved[key] != expected:
                    raise RuntimeError(f'Resume metadata differs: {key}')
        else:
            self.out.mkdir(parents=True, exist_ok=False)
            saved = None
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        np.random.seed(args.seed)
        self.policy = Policy(model='yamrnn32', stateful=False).cpu()
        self.initial_digest = state_digest(self.policy)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=self.config.learning_rate)
        self.awr = AdvantageWeightedRegression(args.seed, gamma=self.config.gamma,
                                               capacity=DEFAULT_REPLAY_CAPACITY)
        self.counts = Counter()
        self.accepted_types = Counter()
        self.form_examples = {}
        self.episodes = []
        self.current = None
        self.event = self.bridge = self.channel = None
        self.best_steps = 0
        self.first_success_query = None
        self.success_query = None
        self.success_episode = None
        self.evaluations = []
        self.wall_before = 0.0
        self.checkpoint_due = False
        self.pending_milestones = []
        self.pending = 0
        if saved is not None:
            self.policy.load_state_dict(saved['policy'])
            if state_digest(self.policy) != saved['policy_sha256']:
                raise RuntimeError('Restored policy hash differs')
            self.optimizer.load_state_dict(saved['optimizer'])
            self.awr.restore(saved['method_state'])
            self.initial_digest = saved['initial_state_sha256']
            self.counts = Counter(saved['counts'])
            self.accepted_types = Counter(saved['accepted_types'])
            self.form_examples = saved['accepted_form_examples']
            self.episodes = saved['episodes']
            self.current = saved['current_episode']
            if saved['episode_state'] is not None:
                raise RuntimeError('A stateless checkpoint cannot carry an episode state')
            self.best_steps = saved['best_steps']
            self.first_success_query = saved['first_success_query']
            self.success_query = saved['success_query']
            self.success_episode = saved['success_episode']
            self.evaluations = saved['evaluations']
            self.wall_before = saved['training_wall_seconds']
            if self.current is not None:
                self.restore_episode()
            self.trace = open_log(self.out / 'train.jsonl', saved['trace_offset'])
            self.progress = open_log(self.out / 'progress.jsonl', saved['progress_offset'])
            restore_rng(saved['rng'])
        else:
            self.trace = open_log(self.out / 'train.jsonl')
            self.progress = open_log(self.out / 'progress.jsonl')
            torch.manual_seed(args.seed)
        self.started = perf_counter()

    @property
    def queries(self):
        return self.counts['resets'] + self.counts['submitted']

    def new_bridge(self, query_budget=2 ** 63 - 1):
        factory = AuditedRewardFactory(RewardConfig('progress', self.config.gamma))
        channel = factory(self.args.task)
        return channel, PublicBridge(ByteEndpoint(channel), query_budget=query_budget)

    def restore_episode(self):
        self.channel, self.bridge = self.new_bridge()
        self.event = self.bridge.reset(seed=self.current['reset_seed'])
        for code in self.current['codes_hex']:
            self.event = self.bridge.attempt(decode(bytes.fromhex(code)))
        if encode(self.event).hex() != self.current['last_event_hex']:
            raise RuntimeError('Native episode replay did not reproduce the saved public event')
        if self.bridge.counts().accepted != self.current['accepted_steps']:
            raise RuntimeError('Native episode replay did not reproduce the accepted step count')
        if self.event.get('terminated') or self.event.get('truncated'):
            raise RuntimeError('Checkpoint contains an already completed current episode')

    def row(self, event, **extra):
        result = {'event': event, 'task': self.args.task, 'seed': self.args.seed,
                  **self.model_identity, 'source_sha256': self.args.source_digest,
                  'global_queries': self.queries, 'submitted': self.counts['submitted'],
                  'accepted': self.counts['accepted'], 'rejected': self.counts['rejected'],
                  'episodes_started': self.counts['episodes_started'],
                  'episodes_finished': self.counts['episodes_finished'],
                  'updates': self.counts['updates'],
                  'best_accepted_steps_in_episode': self.best_steps,
                  'successes': self.counts['successes'],
                  'first_success_query': self.first_success_query,
                  'success_query': self.success_query,
                  'window_episodes': min(len(self.episodes), WINDOW),
                  'window_successes': sum(is_goal(self.args.task, ep) for ep in self.episodes[-WINDOW:]),
                  'eval_count': len(self.evaluations),
                  'eval_successes': sum(evaluation['successes'] for evaluation in self.evaluations),
                  'policy_sha256': state_digest(self.policy), **extra}
        result.update(awr_updates=self.awr.updates, awr_replay_size=self.awr.replay_size)
        write_row(self.progress, result)
        atomic_json(self.out / 'latest_progress.json', result)
        print(json.dumps(result), flush=True)
        return result

    def query_finished(self):
        if self.queries % 1000 == 0:
            self.row('progress')
            self.checkpoint_due = True
        if self.queries % self.args.milestone == 0:
            self.row('milestone', milestone=self.queries)
            self.pending_milestones.append(self.queries)
            self.checkpoint_due = True

    def checkpoint(self, reason):
        if self.pending:
            raise RuntimeError('Checkpoint requires a completed ordinary update')
        self.row('checkpoint', reason=reason, milestone_targets=self.pending_milestones)
        for stream in (self.trace, self.progress):
            stream.flush()
            os.fsync(stream.fileno())
        payload = {'format_version': 1, 'task': self.args.task, 'seed': self.args.seed,
                   **self.model_identity,
                   'source_sha256': self.args.source_digest, 'milestone': self.args.milestone,
                   'config': asdict(self.config), 'initial_state_sha256': self.initial_digest,
                   'policy': self.policy.state_dict(), 'policy_sha256': state_digest(self.policy),
                   'optimizer': self.optimizer.state_dict(), 'rng': rng_snapshot(),
                   'counts': dict(self.counts),
                   'accepted_types': dict(self.accepted_types),
                   'accepted_form_examples': self.form_examples,
                   'episodes': self.episodes, 'current_episode': self.current,
                   'episode_state': None,
                   'best_steps': self.best_steps, 'global_queries': self.queries,
                   'first_success_query': self.first_success_query,
                   'success_query': self.success_query, 'success_episode': self.success_episode,
                   'evaluations': self.evaluations,
                   'training_wall_seconds': self.wall_before + perf_counter() - self.started,
                   'trace_offset': self.trace.tell(), 'progress_offset': self.progress.tell()}
        payload['method_state'] = self.awr.checkpoint()
        atomic_torch(self.out / 'checkpoint_latest.pt', payload)
        for target in self.pending_milestones:
            atomic_torch(self.out / f'checkpoint_milestone_{target}.pt', payload)
        self.pending_milestones.clear()
        self.checkpoint_due = False

    def begin_episode(self):
        index = self.counts['episodes_started']
        reset_seed = self.config.train_reset_seed + index
        self.channel, self.bridge = self.new_bridge()
        self.event = self.bridge.reset(seed=reset_seed)
        self.counts['resets'] += 1
        self.counts['episodes_started'] += 1
        self.current = {'index': index, 'reset_seed': reset_seed, 'codes_hex': [],
                        'accepted_steps': 0, 'last_event_hex': encode(self.event).hex(),
                        'learning_return': 0.0, 'learning_discounted_return': 0.0}
        write_row(self.trace, {'event': 'reset', 'query': self.queries,
                               'episode_query': self.event['query'], 'episode': index,
                               'reset_seed': reset_seed})
        self.query_finished()

    def attempt(self):
        episode = self.current['index']
        previous = self.event
        view = previous['observation_view']
        with torch.no_grad():
            value, _, _ = self.policy.sample(view)
        self.event = self.bridge.attempt(value)
        trace = transition_row(previous, self.event, value)
        candidate_index = len(self.current['codes_hex'])
        self.current['codes_hex'].append(trace['codec_hex'])
        self.current['last_event_hex'] = encode(self.event).hex()
        valid = self.event['valid']
        native_end = self.event['terminated'] or self.event['truncated']
        ended = native_end or len(self.current['codes_hex']) >= self.config.max_episode_attempts
        self.counts['submitted'] += 1
        self.counts['accepted' if valid else 'rejected'] += 1
        if valid:
            self.current['accepted_steps'] += 1
            self.best_steps = max(self.best_steps, self.current['accepted_steps'])
            self.counts['changed_public_observation'] += int(trace['changed'])
            kind = trace['type']
            self.accepted_types[kind] += 1
            self.form_examples.setdefault(kind, trace['value'])
        learning_reward = self.event['reward'] if valid else -self.config.invalid_penalty
        self.current['learning_return'] += learning_reward
        self.current['learning_discounted_return'] += self.config.gamma ** candidate_index * learning_reward
        write_row(self.trace, {'event': 'transition', 'episode': episode,
                               'query': self.queries, **trace, 'learning_reward': learning_reward})
        self.pending += 1
        self.awr.observe(view, value, learning_reward, ended)
        if ended:
            if native_end:
                if len(self.channel.episodes) != 1:
                    raise RuntimeError('Expected exactly one native episode audit record')
                audit = {**self.channel.episodes[0], 'end_reason': 'native_end'}
            else:
                audit = {'reset_seed': self.current['reset_seed'], 'terminated': False,
                         'truncated': False, 'end_reason': 'candidate_budget',
                         'accepted_steps': self.current['accepted_steps']}
            audit.update(training_episode=episode,
                         learning_return=self.current['learning_return'],
                         learning_discounted_return=self.current['learning_discounted_return'])
            self.episodes.append(audit)
            self.counts['episodes_finished'] += 1
            if is_goal(self.args.task, audit):
                self.counts['successes'] += 1
                if self.first_success_query is None:
                    self.first_success_query = self.queries
                    self.checkpoint_due = True
                    self.row('first_goal')
            if len(self.episodes) >= WINDOW:
                recent_goals = sum(is_goal(self.args.task, ep) for ep in self.episodes[-WINDOW:])
                if recent_goals >= TARGET:
                    self.success_query = self.queries
                    self.success_episode = audit
        if self.pending >= self.config.update_interval or self.success_query is not None:
            self.awr.update(self.policy, self.optimizer)
            self.pending = 0
            self.counts['updates'] += 1
        if ended:
            self.bridge.close()
            self.bridge = self.channel = self.event = None
            self.current = None
        self.query_finished()

    def train_result(self):
        return {'bridge_counts': {'queries': self.queries, 'resets': self.counts['resets'],
                                  'attempts': self.counts['submitted'], 'accepted': self.counts['accepted'],
                                  'rejected': self.counts['rejected']},
                'counts': dict(self.counts), 'accepted_types': dict(self.accepted_types),
                'accepted_form_examples': self.form_examples,
                'best_accepted_steps_in_episode': self.best_steps,
                'successes': self.counts['successes'], 'first_success_query': self.first_success_query,
                'success_query': self.success_query,
                'end_reason': 'repeated_native_goal' if self.success_query is not None else 'paused',
                'episodes': self.episodes,
                'current_episode': (None if self.current is None else
                                    {key: self.current[key] for key in ('index', 'reset_seed', 'accepted_steps',
                                                                       'learning_return', 'learning_discounted_return')}),
                'seconds': {'wall': self.wall_before + perf_counter() - self.started},
                'reset_seed': self.config.train_reset_seed, 'sample_seed': self.args.seed}

    def save_result(self, status):
        result = {'status': status, 'task': self.args.task, 'seed': self.args.seed,
                  **self.model_identity,
                  'source_sha256': self.args.source_digest,
                  'initial_state_sha256': self.initial_digest,
                  'trained_state_sha256': state_digest(self.policy),
                  'config': {**asdict(self.config), 'awr_replay_capacity': DEFAULT_REPLAY_CAPACITY,
                             'training_mode': 'until_repeated_native_goal',
                             'window': WINDOW, 'target': TARGET, 'max_frame_bytes': MAX_FRAME_BYTES,
                             'milestone': self.args.milestone, 'progress_interval': 1000},
                  'first_success_query': self.first_success_query, 'success_query': self.success_query,
                  'train': self.train_result(),
                  'trained': self.evaluations,
                  'device': 'cpu', 'threads': torch.get_num_threads(),
                  'torch': str(torch.__version__), 'python': platform.python_version()}
        atomic_json(self.out / 'result.json', result)

    def run(self):
        self.policy.train()
        try:
            while self.success_query is None:
                pause = self.args.pause_at is not None and self.queries >= self.args.pause_at
                if not self.pending and (self.checkpoint_due or pause):
                    self.checkpoint('pause' if pause else 'regular')
                    if pause:
                        self.row('paused', requested_pause_at=self.args.pause_at)
                        # Commit the paused row too; no optimizer update is added.
                        self.checkpoint('paused')
                        self.save_result('paused')
                        return
                if self.current is None:
                    self.begin_episode()
                else:
                    self.attempt()
            self.row('goal', success_query=self.success_query)
            self.checkpoint('native_goal')
            trained_digest = state_digest(self.policy)
            atomic_torch(self.out / 'policy.pt', self.policy.state_dict())
            self.policy.eval()
            first_eval_seed = max(self.config.eval_reset_seed,
                                  self.config.train_reset_seed + self.counts['episodes_started'] + 1000)
            for index in range(len(self.evaluations), self.config.eval_episodes):
                reset_seed = first_eval_seed + index
                sample_seed = self.args.seed + 1 + 10000 * index
                channel, bridge = self.new_bridge(self.config.max_episode_attempts + 1)
                try:
                    with (self.out / f'eval_trained_{index}.jsonl').open('wb') as trace:
                        def log_transition(before, event, value):
                            write_row(trace, transition_row(before, event, value))

                        evaluation = evaluate(self.policy, bridge, channel, log_transition,
                                              task=self.args.task,
                                              reset_seed=reset_seed, sample_seed=sample_seed)
                finally:
                    bridge.close()
                if state_digest(self.policy) != trained_digest:
                    raise RuntimeError('Evaluation changed frozen policy')
                self.evaluations.append(evaluation)
                self.row('evaluation', episode=index, reset_seed=reset_seed, sample_seed=sample_seed,
                         evaluation_successes=evaluation['successes'],
                         bridge_counts=evaluation['bridge_counts'])
                self.checkpoint('evaluation')
            self.save_result('goal_found')
        finally:
            if self.bridge is not None:
                self.bridge.close()
            self.trace.close()
            self.progress.close()


def positive_int(raw):
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError('expected a positive integer')
    return value


def source_digest():
    root = Path(__file__).resolve().parent
    sources = ('advantage_weighted_regression.py', 'byte_wire.py', 'continuous_cartpole.py',
               'learning.py', 'run_experiment.py', 'yamrl.py', 'yamrnn.py',
               'uactions/__init__.py', 'uactions/codec.py', 'uactions/public_bridge.py',
               'worlds/__init__.py', 'worlds/factory.py', 'worlds/gym_endpoint.py',
               'worlds/native_force_gridworld.py', 'worlds/protocol.py',
               'worlds/reward_channels.py', 'requirements.txt')
    digest = sha256()
    for path in sources:
        digest.update(path.encode('utf-8') + b'\0')
        digest.update((root / path).read_text(encoding='utf-8').encode('utf-8') + b'\0')
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--seed', type=positive_int, required=True,
                        help='use seed 2, 3, or 4 for the paper experiments')
    parser.add_argument('--output', type=Path, required=True, help='directory for training and evaluation logs')
    parser.add_argument('--resume', action='store_true', help='resume from the latest checkpoint in --output')
    parser.add_argument('--pause-at', type=positive_int, help='pause after this many interaction queries')
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        parser.error('--output already exists; choose a new directory or add --resume')
    if args.resume and not (args.output / 'checkpoint_latest.pt').is_file():
        parser.error('--resume requires checkpoint_latest.pt in --output')
    args.source_digest = source_digest()
    args.milestone = 1_000_000
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    Trainer(args).run()


if __name__ == '__main__':
    main()
