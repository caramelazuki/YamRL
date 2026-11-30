"""MessagePack framing with sign-balanced integers at each encoding width."""

import msgpack

from worlds.protocol import ChannelResult


MAX_FRAME_BYTES = 64
WIRE_FORMAT = 'messagepack_zigzag_integer_rank'
_UNPACK_ERRORS = (msgpack.UnpackException, ValueError, TypeError, OverflowError)
_INTEGER_RANGES = (
    (-32, 127),
    (-128, 255),
    (-32768, 65535),
    (-2**31, 2**32 - 1),
    (-2**63, 2**64 - 1),
)


class InvalidFrame(ValueError):
    """The submitted bytes do not encode one complete bounded value."""


class _MapPairs:
    """Keep wire keys until the signed mapping can check for collisions."""

    def __init__(self, pairs):
        self.pairs = pairs


def _signed_integer(value):
    previous_low, previous_high = 0, -1
    for low, high in _INTEGER_RANGES:
        if low <= value <= high:
            previous_count = previous_high - previous_low + 1
            if value > previous_high:
                rank = previous_count + value - previous_high - 1
            else:
                new_nonnegative_count = high - previous_high
                rank = previous_count + new_nonnegative_count + previous_low - value - 1
            # Preserve the positive tail in MessagePack's 64-bit integer domain.
            if rank >= 2**64:
                return rank - 2**63
            return (rank >> 1) ^ -(rank & 1)
        previous_low, previous_high = low, high
    raise InvalidFrame('Integer is outside the MessagePack range')


def _signed_value(value):
    if type(value) is int:
        return _signed_integer(value)
    if type(value) is list:
        return [_signed_value(child) for child in value]
    if type(value) is _MapPairs:
        result = {}
        for key, child in value.pairs:
            signed_key = _signed_value(key)
            if signed_key in result:
                raise InvalidFrame('MessagePack map keys coincide after signed decoding')
            result[signed_key] = _signed_value(child)
        return result
    return value


def _decode_limits(max_bytes):
    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("The frame size limit must be a positive integer")
    return {
        "raw": False,
        "strict_map_key": False,
        "max_str_len": max_bytes,
        "max_bin_len": max_bytes,
        "max_array_len": max_bytes,
        "max_map_len": max_bytes,
        "max_ext_len": max_bytes,
    }


class FrameReader:
    """Detect the end of one proposed frame without restricting its bytes."""

    def __init__(self, max_bytes=MAX_FRAME_BYTES):
        limits = _decode_limits(max_bytes)
        self._reader = msgpack.Unpacker(read_size=max_bytes, max_buffer_size=max_bytes, **limits)
        self._max_bytes = max_bytes
        self._length = 0
        self._finished = False

    def feed(self, byte):
        """Return whether the value completed, failed to parse, or reached the cap."""
        if self._finished:
            raise RuntimeError("Start a new reader after the previous frame ends")
        if type(byte) is not int or not 0 <= byte <= 255:
            raise ValueError("The frame reader requires an integer byte")
        self._length += 1
        try:
            self._reader.feed(bytes((byte,)))
            self._reader.unpack()
        except msgpack.OutOfData:
            self._finished = self._length == self._max_bytes
        except _UNPACK_ERRORS:
            self._finished = True
        else:
            self._finished = True
        return self._finished


def decode_frame(frame, max_bytes=MAX_FRAME_BYTES):
    """Decode one data value and reinterpret integers by canonical width."""
    limits = _decode_limits(max_bytes)
    if type(frame) is not bytes or not 0 < len(frame) <= max_bytes:
        raise InvalidFrame("Expected one nonempty byte frame within the size limit")
    try:
        value = msgpack.unpackb(frame, object_pairs_hook=_MapPairs, **limits)
        return _signed_value(value)
    except InvalidFrame:
        raise
    except _UNPACK_ERRORS as error:
        raise InvalidFrame("Expected one complete MessagePack value") from error


class ByteEndpoint:
    """Use the same data decoder ahead of any ordinary world channel."""

    def __init__(self, channel, max_bytes=MAX_FRAME_BYTES):
        _decode_limits(max_bytes)
        self._channel = channel
        self._max_bytes = max_bytes
        self._observation = None
        self._ready = False

    def reset(self, seed=None):
        self._observation = self._channel.reset(seed=seed)
        self._ready = True
        return self._observation

    def attempt(self, frame):
        if not self._ready:
            raise RuntimeError("Reset the byte endpoint before attempting an action")
        try:
            value = decode_frame(frame, self._max_bytes)
        except InvalidFrame:
            return ChannelResult(self._observation, 0.0, False, False, False)
        result = self._channel.step(value)
        if result.valid:
            self._observation = result.obs
        if result.terminated or result.truncated:
            self._ready = False
        return result

    def close(self):
        self._ready = False
        return self._channel.close()
