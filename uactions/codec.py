"""Canonical finite-value wire format; iterative, with no semantic depth bound.

Values: None, exact bool/int/finite float/Unicode scalar string/bytes,
finite acyclic exact list/tuple/dict; dictionary keys are exact strings.
No object hooks, pickle, eval, executable objects, or environment metadata.
"""
import math
import struct


class CodecError(ValueError):
    pass


def _uint(number):
    answer = bytearray()
    while number >= 128:
        answer.append((number & 127) | 128)
        number >>= 7
    answer.append(number)
    return bytes(answer)


def _text(value):
    try:
        return value.encode("utf-8", "strict")
    except UnicodeError as error:
        raise CodecError("String must consist of Unicode scalar values") from error


def encode(value):
    output, active = bytearray(), set()
    tasks = [(False, value)]
    while tasks:
        leaving, current = tasks.pop()
        if leaving:
            active.remove(current)
            continue
        kind = type(current)
        if current is None:
            output.append(0)
        elif kind is bool:
            output.append(2 if current else 1)
        elif kind is int:
            magnitude = abs(current)
            size = (magnitude.bit_length() + 7) // 8
            output.extend(b"\x03" + bytes([int(current < 0)]) + _uint(size))
            output.extend(magnitude.to_bytes(size, "big"))
        elif kind is float:
            if not math.isfinite(current):
                raise CodecError("Nonfinite float is outside the wire domain")
            output.extend(b"\x04" + struct.pack(">d", current))
        elif kind is str or kind is bytes:
            data = _text(current) if kind is str else current
            output.append(5 if kind is str else 6)
            output.extend(_uint(len(data)))
            output.extend(data)
        elif kind in (list, tuple, dict):
            if id(current) in active:
                raise CodecError("Cyclic values are outside the finite-tree wire domain")
            active.add(id(current))
            tasks.append((True, id(current)))
            output.append({list: 7, dict: 8, tuple: 9}[kind])
            output.extend(_uint(len(current)))
            if kind is dict:
                if any(type(key) is not str for key in current):
                    raise CodecError("Dictionary keys must be exact strings")
                entries = sorted(current.items(), key=lambda pair: _text(pair[0]))
                for key, child in reversed(entries):
                    tasks.append((False, child))
                    tasks.append((False, key))
            else:
                tasks.extend((False, child) for child in reversed(current))
        else:
            raise CodecError("Unsupported exact value type")
    return bytes(output)


def decode(data):
    if type(data) is not bytes:
        raise CodecError("Encoded input must be exact bytes")
    offset = 0
    values, tasks = [], [("read", 0)]

    def take(size):
        nonlocal offset
        if size > len(data) - offset:
            raise CodecError("Truncated encoded value")
        result = data[offset:offset + size]
        offset += size
        return result

    def uint():
        result, shift, count = 0, 0, 0
        while True:
            byte = take(1)[0]
            count += 1
            result |= (byte & 127) << shift
            if byte < 128:
                if count > 1 and byte == 0:
                    raise CodecError("Nonminimal unsigned integer")
                return result
            shift += 7

    while tasks:
        operation, count = tasks.pop()
        if operation != "read":
            number = count * 2 if operation == "dict" else count
            children = values[-number:] if number else []
            if number:
                del values[-number:]
            if operation == "dict":
                keys = children[::2]
                if any(type(key) is not str for key in keys):
                    raise CodecError("Dictionary key is not a string")
                encoded_keys = [_text(key) for key in keys]
                if any(left >= right for left, right in zip(encoded_keys, encoded_keys[1:])):
                    raise CodecError("Dictionary keys are duplicated or not canonical")
                values.append(dict(zip(keys, children[1::2])))
            else:
                values.append(tuple(children) if operation == "tuple" else children)
            continue
        tag = take(1)[0]
        if tag in (0, 1, 2):
            values.append((None, False, True)[tag])
        elif tag == 3:
            sign, size = take(1)[0], uint()
            raw = take(size)
            if sign not in (0, 1) or (size and raw[0] == 0) or (not size and sign):
                raise CodecError("Noncanonical integer")
            magnitude = int.from_bytes(raw, "big")
            values.append(-magnitude if sign else magnitude)
        elif tag == 4:
            number = struct.unpack(">d", take(8))[0]
            if not math.isfinite(number):
                raise CodecError("Nonfinite float")
            values.append(number)
        elif tag in (5, 6):
            raw = take(uint())
            try:
                values.append(raw.decode("utf-8", "strict") if tag == 5 else raw)
            except UnicodeError as error:
                raise CodecError("Invalid UTF-8") from error
        elif tag in (7, 8, 9):
            number = uint()
            minimum = number * (3 if tag == 8 else 1)
            if minimum > len(data) - offset:
                raise CodecError("Container length exceeds available encoding")
            tasks.append(({7: "list", 8: "dict", 9: "tuple"}[tag], number))
            tasks.extend(("read", 0) for _ in range(number * (2 if tag == 8 else 1)))
        else:
            raise CodecError("Unknown value tag")
    if offset != len(data) or len(values) != 1:
        raise CodecError("Trailing bytes or missing root value")
    return values[0]
