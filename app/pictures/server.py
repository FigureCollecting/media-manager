"""The decoder's own container: ``python -m app.pictures.server /run/pictures/decoder.sock``.

It holds no key and no token, so a picture that breaks the decoder finds nothing beside it. It decodes one picture at
a time, each in a confined child of its own (``step.spawn``); callers who must not wait for each other get a decoder
each. It writes no file but its socket, and no log line: its caller knows the picture's id, the outcome and the time.
The container needs the limit of the child (``Limits.max_memory``) and room for itself.
"""

from __future__ import annotations

import contextlib
import os
import signal
import socket
import stat
import sys
import threading
import time
from collections.abc import Callable

from .outcome import Limits
from .step import spawn
from .wire import ANSWER, KINDS, MAGIC, PING, REQUEST, BrokeOff, receive, send

#: How long a caller may take to hand over a picture, or to take its answer.
REQUEST_SECONDS = 10.0
#: At work on one picture for longer than this, the decoder is stuck and says so to a probe.
STUCK_SECONDS = Limits().wall_seconds + REQUEST_SECONDS + 20
#: Pictures in memory: one at work and one that waits. The next caller is turned away at once.
_PLACES = 2
_TICK_SECONDS = 0.1


class _NoLongerWanted:
    """Set as soon as the caller hangs up (that is how it cancels, and what its death looks like) or the server stops."""

    def __init__(self, line: socket.socket, stop: threading.Event) -> None:
        line.setblocking(False)
        self._line = line
        self._stop = stop

    def is_set(self) -> bool:
        if self._stop.is_set():
            return True
        # A caller sends nothing after its picture, so anything but silence ends the work.
        try:
            self._line.recv(1)
        except BlockingIOError:
            return False
        return True


def listen(path: str) -> socket.socket:
    """The listening socket, for this user and group only. One left by a crash is replaced, any other file is not."""
    with contextlib.suppress(FileNotFoundError):
        if stat.S_ISSOCK(os.lstat(path).st_mode):
            os.unlink(path)
    listener = socket.socket(socket.AF_UNIX)
    mask = os.umask(0o117)
    try:
        listener.bind(path)
        listener.listen()
    except BaseException:
        listener.close()
        raise
    finally:
        os.umask(mask)
    return listener


def serve(listener: socket.socket) -> None:
    """Serve callers until something ends it; then no thread and no child is left.

    Each caller has a thread, so that a probe is answered while a picture is at work.
    """
    desk = _Desk()
    threads: list[threading.Thread] = []
    try:
        while True:
            line, _ = listener.accept()
            threads = [thread for thread in threads if thread.is_alive()]
            threads.append(threading.Thread(target=desk.attend, args=(line,)))
            threads[-1].start()
    finally:
        desk.stop.set()
        for thread in threads:
            thread.join()


class _Desk:
    def __init__(self) -> None:
        self.stop = threading.Event()
        self._places = threading.BoundedSemaphore(_PLACES)
        self._work = threading.Lock()
        self._since: float | None = None

    def attend(self, line: socket.socket) -> None:
        # Whatever goes wrong with one caller, the next is served. A caller without an answer knows it is our fault.
        with line, contextlib.suppress(Exception):
            self._attend(line)

    def _attend(self, line: socket.socket) -> None:
        in_time = self._deadline()
        request = REQUEST.unpack(receive(line, REQUEST.size, in_time))
        magic, kind, pixels, memory, output, cpu, wall, length = request
        most = Limits()
        if magic == MAGIC and kind == PING:
            send(line, ANSWER.pack(MAGIC, int(self._is_stuck()), 0), in_time)
            return
        if magic != MAGIC or kind not in KINDS or length > most.max_bytes:
            return
        limits = Limits(
            max_pixels=min(most.max_pixels, pixels),
            max_memory=min(most.max_memory, memory),
            max_output=min(most.max_output, output),
            cpu_seconds=min(most.cpu_seconds, cpu),
            wall_seconds=min(most.wall_seconds, wall),
        )
        if not self._places.acquire(blocking=False):
            return
        try:
            data = receive(line, length, in_time)
            self._decode(line, data, KINDS[kind], limits)
        finally:
            self._places.release()

    def _decode(self, line: socket.socket, data: bytes, kind: str, limits: Limits) -> None:
        gone = _NoLongerWanted(line, self.stop)
        while not self._work.acquire(timeout=_TICK_SECONDS):
            if gone.is_set():
                return
        try:
            self._since = time.monotonic()
            status, said = spawn(data, kind, limits, gone)
            if status != 0:
                said = b""
            send(line, ANSWER.pack(MAGIC, status, len(said)) + said, self._deadline())
        finally:
            self._since = None
            self._work.release()

    def _is_stuck(self) -> bool:
        since = self._since
        return since is not None and time.monotonic() - since > STUCK_SECONDS

    def _deadline(self) -> Callable[[], None]:
        until = time.monotonic() + REQUEST_SECONDS

        def check() -> None:
            if self.stop.is_set() or time.monotonic() > until:
                raise BrokeOff

        return check


def _stop(*_: object) -> None:
    raise SystemExit(0)


def main(path: str) -> None:
    # As a container's first process it would otherwise ignore the signal until it is killed.
    signal.signal(signal.SIGTERM, _stop)
    with listen(path) as listener:
        serve(listener)


if __name__ == "__main__":  # pragma: no cover -- the tests start it as a process of its own
    main(sys.argv[1])
