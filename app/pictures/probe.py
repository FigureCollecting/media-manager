"""Is the decoder alive? ``python -m app.pictures.probe <socket>``: exit 0 if it answers, 1 if not.

For a liveness probe in the decoder's own container. The answer comes through the socket, also while a picture is at
work, and is "no" when one picture has been at work longer than any may be.
"""

from __future__ import annotations

import socket
import sys
import time

from .wire import ANSWER, MAGIC, PING, REQUEST, BrokeOff, receive, send

QUESTION = REQUEST.pack(MAGIC, PING, 0, 0, 0, 0, 0.0, 0)


def is_alive(path: str, seconds: float = 5.0) -> bool:
    until = time.monotonic() + seconds

    def in_time() -> None:
        if time.monotonic() > until:
            raise TimeoutError

    try:
        with socket.socket(socket.AF_UNIX) as line:
            line.settimeout(seconds)
            line.connect(path)
            send(line, QUESTION, in_time)
            magic, status, _ = ANSWER.unpack(receive(line, ANSWER.size, in_time))
    except (BrokeOff, OSError):
        return False
    return (magic, status) == (MAGIC, 0)


if __name__ == "__main__":  # pragma: no cover -- the tests start it as a process of its own
    sys.exit(0 if is_alive(sys.argv[1]) else 1)
