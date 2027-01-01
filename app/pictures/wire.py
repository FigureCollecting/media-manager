"""The unix socket between the decoder's container and its caller: one connection, one picture, one answer."""

from __future__ import annotations

import socket
import struct
from collections.abc import Callable

#: Changes with the form of either message.
MAGIC = b"PIC1"
#: magic, type, max_pixels, max_memory, max_output, cpu_seconds, wall_seconds, length; then the picture.
REQUEST = struct.Struct(">4s4s4QdQ")
#: magic, exit status of the child, length; then what it said.
ANSWER = struct.Struct(">4siQ")
KINDS = {b"jpeg": "jpeg", b"png ": "png", b"webp": "webp", b"heic": "heic"}
#: Instead of a type, and with no picture: are you alive? The answer's status is 0 for yes.
PING = b"ping"

#: No single wait is longer, so ``check`` is asked at least this often.
_TICK_SECONDS = 0.1


class BrokeOff(Exception):
    """The other end closed the connection in the middle of a message."""


def send(line: socket.socket, data: bytes, check: Callable[[], None]) -> None:
    """All of ``data``. ``check`` raises when it is time to stop."""
    line.settimeout(_TICK_SECONDS)
    rest = memoryview(data)
    while rest:
        check()
        try:
            rest = rest[line.send(rest) :]
        except TimeoutError:
            continue


def receive(line: socket.socket, count: int, check: Callable[[], None]) -> bytes:
    """Exactly ``count`` bytes, or ``BrokeOff``."""
    line.settimeout(_TICK_SECONDS)
    data = bytearray(count)
    rest = memoryview(data)
    while rest:
        check()
        try:
            got = line.recv_into(rest)
        except TimeoutError:
            continue
        if got == 0:
            raise BrokeOff
        rest = rest[got:]
    return bytes(data)
