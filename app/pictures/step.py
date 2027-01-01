"""The parent's side of the picture step: cheap checks, one confined child, and a check of its answer."""

from __future__ import annotations

import hashlib
import os
import signal
import struct
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from .child import EXIT
from .clean import clean_size
from .outcome import (
    PIPELINE_VERSION,
    SIZES,
    Cancel,
    Cancelled,
    Code,
    Limits,
    Pictures,
    PictureStepFault,
    Refused,
    Rendition,
)
from .sniff import is_animated, picture_type

_ROOT = str(Path(__file__).resolve().parents[2])
BOOT = """\
import sys
sys.path.insert(0, sys.argv.pop(1))
from app.pictures.child import confine, run, seal, warm_up
run()
"""
#: The child's whole environment.
ENVIRONMENT = {"MALLOC_ARENA_MAX": "2", "VIPS_BLOCK_UNTRUSTED": "1", "VIPS_CONCURRENCY": "1"}
#: How often a waiting parent looks whether it was cancelled.
TICK_SECONDS = 0.1
#: The status of a child that used up its time, by either clock.
OUT_OF_TIME = -signal.SIGXCPU
_ENDS = {status: code for code, status in EXIT.items()} | {
    OUT_OF_TIME: Code.TIMED_OUT,
    -signal.SIGABRT: Code.UNDECODABLE,
    -signal.SIGBUS: Code.UNDECODABLE,
    -signal.SIGFPE: Code.UNDECODABLE,
    -signal.SIGILL: Code.UNDECODABLE,
    -signal.SIGSEGV: Code.UNDECODABLE,
    -signal.SIGTRAP: Code.UNDECODABLE,
}

#: Something that decodes: bytes, type, limits and cancel in; the child's exit status and answer out.
Decode = Callable[[bytes, str, Limits, Cancel | None], tuple[int, bytes]]


def make_renditions(
    data: bytes,
    *,
    sha256: str | None = None,
    limits: Limits | None = None,
    cancel: Cancel | None = None,
) -> Pictures:
    """The five clean files of the picture in ``data``, or ``Refused`` with one fixed code.

    ``sha256`` is the hash the sender announced, if any. Setting ``cancel`` (a ``threading.Event``) ends the work
    with ``Cancelled``. ``PictureStepFault`` means the step itself failed: the picture may be fine, and trying again
    may help. However it ends, no child process is left.
    """
    return through(spawn, data, sha256, limits or Limits(), cancel)


def through(
    decode: Decode, data: bytes, sha256: str | None, limits: Limits, cancel: Cancel | None
) -> Pictures:
    """The step with its decoding done by ``decode``. Neither the picture nor that answer is trusted."""
    if len(data) > limits.max_bytes:
        raise Refused(Code.TOO_MANY_BYTES)
    digest = hashlib.sha256(data).hexdigest()
    if sha256 is not None and sha256 != digest:
        raise Refused(Code.HASH_MISMATCH)
    kind = picture_type(data)
    if kind is None:
        raise Refused(Code.UNSUPPORTED_FORMAT)
    if is_animated(data, kind):
        raise Refused(Code.ANIMATED)
    status, said = decode(data, kind, limits, cancel)
    if status in _ENDS:
        raise Refused(_ENDS[status])
    if status == -signal.SIGSYS:
        # A hostile picture, or a new library that needs one more call (``child._ALLOWED``): somebody should look.
        raise PictureStepFault("the decoder made a forbidden call")
    if status != 0:
        raise PictureStepFault("the decoder ended abnormally")
    return Pictures(digest, PIPELINE_VERSION, _checked(said))


def spawn(
    data: bytes, kind: str, limits: Limits, cancel: Cancel | None = None, *, boot: str | None = None
) -> tuple[int, bytes]:
    """Run the child on ``data``: its exit status and its answer.

    Both go through memory files, never a disk or a pipe: the kernel stops an answer at ``max_output``, and neither
    side can block the other.
    """
    if cancel is not None and cancel.is_set():
        raise Cancelled
    command = [sys.executable, "-I", "-c", boot or BOOT, _ROOT, kind, *map(str, limits.for_child())]
    with (
        open(os.memfd_create("picture"), "w+b") as source,
        open(os.memfd_create("answer"), "w+b") as answer,
    ):
        source.write(data)
        source.seek(0)
        with subprocess.Popen(
            command,
            stdin=source,
            stdout=answer,
            stderr=subprocess.DEVNULL,
            env=ENVIRONMENT,
            cwd="/",
        ) as process:
            try:
                status = _wait(process, time.monotonic() + limits.wall_seconds, cancel)
            finally:
                process.kill()  # nothing happens to a child that has ended
        answer.seek(0)
        return status, answer.read()


def _wait(process: subprocess.Popen[bytes], until: float, cancel: Cancel | None) -> int:
    while True:
        left = until - time.monotonic()
        try:
            return process.wait(max(0.0, min(TICK_SECONDS, left)))
        except subprocess.TimeoutExpired:
            pass
        if cancel is not None and cancel.is_set():
            raise Cancelled
        if left <= 0:
            return OUT_OF_TIME


def _checked(said: bytes) -> tuple[Rendition, ...]:
    """The child has handled hostile bytes, so its answer is checked, not believed."""
    made, at = [], 0
    for size in SIZES:
        head = said[at : at + 12]
        width, height, length = struct.unpack(">III", head) if len(head) == 12 else (0, 0, 0)
        data = said[at + 12 : at + 12 + length]
        at += 12 + length
        fits = 0 < width <= size.edge and 0 < height <= size.edge and len(data) == length
        # Who opens the file later believes the size inside it, so that one must be the size we were told.
        if not fits or clean_size(size.mime, data) != (width, height):
            break
        made.append(Rendition(size.name, size.mime, width, height, data))
    if len(made) != len(SIZES) or at != len(said):
        raise PictureStepFault("the decoder's answer is not five clean files")
    return tuple(made)
