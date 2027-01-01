"""The picture step for a process that holds a key: the same call, decoded in another container (``server.py``)."""

from __future__ import annotations

import socket
import time

from .outcome import Cancel, Cancelled, Limits, Pictures, PictureStepFault
from .step import through
from .wire import ANSWER, KINDS, MAGIC, REQUEST, BrokeOff, receive, send

#: What the way there and back may take on top of ``Limits.wall_seconds``, which the server itself keeps.
GRACE_SECONDS = 2.0
_KIND_ON_WIRE = {kind: name for name, kind in KINDS.items()}


class PictureDecoder:
    """The decoder that listens at ``path``."""

    def __init__(self, path: str) -> None:
        self._path = path

    def make_renditions(
        self,
        data: bytes,
        *,
        sha256: str | None = None,
        limits: Limits | None = None,
        cancel: Cancel | None = None,
    ) -> Pictures:
        """As ``app.pictures.make_renditions``. A decoder that is dead, late or cut off is a ``PictureStepFault``.

        The cheap checks run here and decode nothing. The answer is checked here too, as if the decoder were hostile.
        """
        return through(self._decode, data, sha256, limits or Limits(), cancel)

    def _decode(
        self, data: bytes, kind: str, limits: Limits, cancel: Cancel | None
    ) -> tuple[int, bytes]:
        until = time.monotonic() + limits.wall_seconds + GRACE_SECONDS

        def check() -> None:
            if cancel is not None and cancel.is_set():
                raise Cancelled
            if time.monotonic() > until:
                raise PictureStepFault("the decoder did not answer in time")

        asked = (*limits.for_child(), limits.wall_seconds, len(data))
        check()
        with socket.socket(socket.AF_UNIX) as line:
            # Without a time limit, connect waits for ever when the decoder's queue is full.
            line.settimeout(GRACE_SECONDS)
            try:
                line.connect(self._path)
            except OSError:
                raise PictureStepFault("the decoder is not reachable") from None
            try:
                send(line, REQUEST.pack(MAGIC, _KIND_ON_WIRE[kind], *asked), check)
                send(line, data, check)
                magic, status, length = ANSWER.unpack(receive(line, ANSWER.size, check))
                if magic != MAGIC or length > limits.max_output:
                    raise PictureStepFault("the decoder answered nonsense")
                return status, receive(line, length, check)
            except (BrokeOff, OSError):
                raise PictureStepFault("the decoder broke off") from None
