"""One connection and an explicit public-programme event projection.

World constructors, rewards and action validation stay outside this module.
Every reset and attempted action consumes the same query budget.  This is a
transport, not a controller or an action-discovery algorithm.

Returned harness envelopes include a private query coordinate for evidence.
Only programme_event(envelope) is passed to a programme or public observer.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import struct

from .codec import CodecError, decode, encode


class PublicEncodingError(TypeError):
    pass


class QueryBudgetExhausted(RuntimeError):
    pass


def programme_event(envelope):
    """Remove harness query coordinates; retain only the declared public IO.

    Global query parity must not confound paired interventions. A programme
    can count its own causal inputs/actions in persistent state. Nested
    observation fields named 'query' remain genuine public sensor data.
    """
    if type(envelope) is not dict or envelope.get("event") not in ("reset", "transition"):
        raise PublicEncodingError("A declared interaction envelope is required")
    expected = {"event", "observation", "observation_view"}
    if envelope["event"] == "transition":
        expected |= {"reward", "valid", "terminated", "truncated"}
    if set(envelope) not in (expected, expected | {"query"}):
        raise PublicEncodingError("Undeclared outer fields cannot be exposed to a programme")
    return decode(encode({key: value for key, value in envelope.items() if key != "query"}))


def snapshot_observation(value):
    """Copy a supported public value into the finite-value codec's domain.

    World mappings are wrapped, so they cannot impersonate an array record.
    Array records preserve logical values, shape and simple dtype, including
    nonfinite IEEE values.  Host objects, object arrays and dtype metadata
    are deliberately outside this public protocol.  No repr is disclosed.
    """
    active = set()
    holder = [None]
    pending = [("visit", value, holder, 0)]
    while pending:
        operation, item, parent, key = pending.pop()
        if operation == "exit":
            active.remove(item)
            continue
        if operation == "tuple":
            parent[key] = tuple(item)
            continue
        if item is None or type(item) in (bool, int, str, bytes):
            parent[key] = item
            continue
        if type(item) is float:
            if math.isfinite(item):
                parent[key] = item
            else:
                parent[key] = {"kind": "float64", "data": struct.pack(">d", item)}
            continue
        # NumPy is needed only by worlds that actually return NumPy values.
        module = type(item).__module__.split(".")[0]
        if module == "numpy":
            import numpy as np
            if type(item) is np.ndarray or isinstance(item, np.generic):
                array = np.asarray(item)
                dtype = array.dtype
                if dtype.hasobject or dtype.fields is not None or dtype.metadata:
                    raise PublicEncodingError("unsupported public array dtype")
                parent[key] = {"kind": "ndarray" if type(item) is np.ndarray else "numpy_scalar",
                               "dtype": dtype.str, "shape": list(array.shape),
                               "data": array.tobytes(order="C")}
                continue
            raise PublicEncodingError("unsupported public NumPy value")
        if type(item) not in (list, tuple, dict):
            raise PublicEncodingError("unsupported public value type")
        identity = id(item)
        if identity in active:
            raise PublicEncodingError("cyclic public values are not supported")
        active.add(identity)
        pending.append(("exit", identity, None, None))
        if type(item) is dict:
            if any(type(name) is not str for name in item):
                raise PublicEncodingError("public mapping keys must be strings")
            pairs = [[name, None] for name in item]
            parent[key] = {"kind": "mapping", "items": pairs}
            for pair in reversed(pairs):
                pending.append(("visit", item[pair[0]], pair, 1))
        else:
            children = [None] * len(item)
            parent[key] = children
            if type(item) is tuple:
                pending.append(("tuple", children, parent, key))
            for index in reversed(range(len(item))):
                pending.append(("visit", item[index], children, index))
    return holder[0]


def restore_observation(value):
    """Read a snapshot for host-side numerical proposals and audits only.

    The byte VM can use the encoded snapshot directly.  This inverse does
    not fetch an environment, action space, hidden state, or sensor schema.
    """
    holder = [None]
    pending = [("visit", value, holder, 0)]
    while pending:
        operation, item, parent, key = pending.pop()
        if operation == "tuple":
            parent[key] = tuple(item)
            continue
        if type(item) in (list, tuple):
            children = [None] * len(item)
            parent[key] = children
            if type(item) is tuple:
                pending.append(("tuple", children, parent, key))
            for index in reversed(range(len(item))):
                pending.append(("visit", item[index], children, index))
            continue
        if type(item) is not dict:
            parent[key] = item
            continue
        kind = item.get("kind")
        if kind == "mapping":
            result = {}
            parent[key] = result
            for name, child in reversed(item["items"]):
                pending.append(("visit", child, result, name))
            continue
        if kind == "float64":
            parent[key] = struct.unpack(">d", item["data"])[0]
            continue
        if kind in ("ndarray", "numpy_scalar"):
            import numpy as np
            dtype = np.dtype(item["dtype"])
            if dtype.hasobject or dtype.fields is not None or dtype.metadata:
                raise PublicEncodingError("unsupported public array dtype")
            shape = tuple(item["shape"])
            if any(type(n) is not int or n < 0 for n in shape):
                raise PublicEncodingError("invalid array shape")
            elements = math.prod(shape)
            if len(item["data"]) != elements * dtype.itemsize:
                raise PublicEncodingError("array byte count does not match shape")
            if dtype.itemsize:
                array = np.frombuffer(item["data"], dtype=dtype).copy().reshape(shape)
            else:
                array = np.empty(shape, dtype=dtype)
            parent[key] = array[()] if kind == "numpy_scalar" else array
            continue
        raise PublicEncodingError("unknown public snapshot record")
    return holder[0]


def observation_view(snapshot):
    """Convenient public finite-value view, derived only from the raw snapshot.

    Simple arrays become nested lists/scalars.  The raw observation remains
    in every event: this view alone does not preserve dtype or zero-axis
    shape.  Nonfinite floats and nonnumeric arrays remain explicit records.
    """
    holder = [None]
    pending = [("visit", snapshot, holder, 0)]
    while pending:
        operation, item, parent, key = pending.pop()
        if operation == "tuple":
            parent[key] = tuple(item)
            continue
        if type(item) in (list, tuple):
            children = [None] * len(item)
            parent[key] = children
            if type(item) is tuple:
                pending.append(("tuple", children, parent, key))
            for index in reversed(range(len(item))):
                pending.append(("visit", item[index], children, index))
            continue
        if type(item) is float and not math.isfinite(item):
            parent[key] = {"kind": "float64", "data": struct.pack(">d", item)}
            continue
        if type(item) is not dict:
            parent[key] = item
            continue
        kind = item.get("kind")
        if kind == "mapping":
            children = {}
            parent[key] = children
            for name, child in reversed(item["items"]):
                pending.append(("visit", child, children, name))
            continue
        if kind in ("ndarray", "numpy_scalar"):
            import numpy as np
            dtype = np.dtype(item["dtype"])
            if dtype.kind in "biuUS" or (dtype.kind == "f" and dtype.itemsize <= 8):
                array = restore_observation(item)
                derived = array.tolist()
                representable = True
                if dtype.kind in "US":
                    try:
                        encode(derived)
                    except CodecError:
                        representable = False
                if representable:
                    pending.append(("visit", derived, parent, key))
                    continue
        # Keep unsupported numerical views as independent plain-value trees.
        parent[key] = {name: list(child) if type(child) is list else child
                       for name, child in item.items()}
    return holder[0]


@dataclass(frozen=True)
class BridgeCounts:
    queries: int
    resets: int
    attempts: int
    accepted: int
    rejected: int


class PublicBridge:
    """Harness-side endpoint owner; learners receive only returned events."""

    def __init__(self, endpoint, *, query_budget):
        if type(query_budget) is not int or query_budget < 0:
            raise ValueError("query_budget must be a nonnegative integer")
        self.__endpoint = endpoint
        self.__budget = query_budget
        self.__queries = self.__resets = self.__attempts = 0
        self.__accepted = self.__rejected = 0
        self.__receipts = []

    def __charge(self):
        if self.__queries >= self.__budget:
            raise QueryBudgetExhausted("public query budget exhausted")
        self.__queries += 1

    def reset(self, *, seed=None):
        if seed is not None and type(seed) is not int:
            raise TypeError("A reset seed must be an exact integer or None")
        self.__charge()
        self.__resets += 1
        try:
            observation = self.__endpoint.reset(seed=seed)
        except Exception:
            self.__receipts.append(encode({"query": self.__queries, "operation": "reset",
                                           "reset_seed": seed, "status": "endpoint_exception"}))
            raise
        try:
            snapshot = snapshot_observation(observation)
            event = {"event": "reset", "observation": snapshot,
                     "observation_view": observation_view(snapshot), "query": self.__queries}
            public_event = encode(event)
        except Exception:
            self.__receipts.append(encode({"query": self.__queries, "operation": "reset",
                                           "reset_seed": seed, "status": "public_encoding_exception"}))
            raise
        self.__receipts.append(encode({"query": self.__queries, "operation": "reset",
                                       "reset_seed": seed, "status": "returned", "event": public_event}))
        return event

    def attempt(self, generated_value):
        submitted = encode(generated_value)
        self.__charge()
        self.__attempts += 1
        try:
            result = self.__endpoint.attempt(generated_value)
        except Exception:
            self.__receipts.append(encode({"query": self.__queries, "operation": "attempt",
                                           "submitted": submitted, "status": "endpoint_exception"}))
            raise
        try:
            if type(result.valid) is not bool:
                raise TypeError("endpoint must return a boolean validity flag")
            if result.valid:
                self.__accepted += 1
            else:
                self.__rejected += 1
            reward = float(result.reward)
            if not math.isfinite(reward):
                raise PublicEncodingError("nonfinite public reward")
            snapshot = snapshot_observation(result.obs)
            event = {"event": "transition", "observation": snapshot,
                     "observation_view": observation_view(snapshot), "reward": reward,
                     "valid": result.valid, "terminated": bool(result.terminated),
                     "truncated": bool(result.truncated), "query": self.__queries}
            public_event = encode(event)
        except Exception:
            self.__receipts.append(encode({"query": self.__queries, "operation": "attempt",
                                           "submitted": submitted, "status": "public_encoding_exception"}))
            raise
        self.__receipts.append(encode({"query": self.__queries, "operation": "attempt",
                                       "submitted": submitted, "status": "returned", "event": public_event}))
        return event

    def receipts(self):
        """Harness-only native-query evidence, including private reset seeds.

        Do not pass these receipts to the learner. Its input is the returned
        public event, which omits the reset seed and native endpoint details.
        """
        return tuple(self.__receipts)

    def counts(self):
        return BridgeCounts(self.__queries, self.__resets, self.__attempts,
                            self.__accepted, self.__rejected)

    def remaining_queries(self):
        return self.__budget - self.__queries

    def current_event(self):
        """A copy of the last returned public event, without private receipts."""
        if not self.__receipts:
            raise RuntimeError("No public event has been returned")
        receipt = decode(self.__receipts[-1])
        if receipt.get("status") != "returned":
            raise RuntimeError("The latest native query did not return a public event")
        return decode(receipt["event"])

    def close(self):
        return self.__endpoint.close()
