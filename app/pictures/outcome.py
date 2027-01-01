"""What the picture step takes and gives: its limits, the five files, the refusal codes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import NamedTuple, Protocol

#: Bump it when the same input would give other bytes.
PIPELINE_VERSION = "mm-picture-v1"


class Code(Enum):
    """Why a picture was refused. The code is all a caller or a log ever learns."""

    UNSUPPORTED_FORMAT = "UNSUPPORTED_FORMAT"
    TOO_MANY_BYTES = "TOO_MANY_BYTES"
    TOO_MANY_PIXELS = "TOO_MANY_PIXELS"
    UNDECODABLE = "UNDECODABLE"
    HASH_MISMATCH = "HASH_MISMATCH"
    ANIMATED = "ANIMATED"
    TIMED_OUT = "TIMED_OUT"


class Refused(Exception):
    """The picture's own fault: sending the same bytes again gives the same answer (TIMED_OUT aside)."""

    def __init__(self, code: Code) -> None:
        super().__init__(code.value)
        self.code = code


class PictureStepFault(RuntimeError):
    """Our fault, never the picture's: the decoder could not start, or answered nonsense."""


class Cancelled(Exception):
    """The caller's ``cancel`` was set before there was an answer."""


class Cancel(Protocol):
    """What the step asks of ``cancel``: a ``threading.Event`` has it."""

    def is_set(self) -> bool: ...


@dataclass(frozen=True)
class Limits:
    max_bytes: int = 20 * 1024 * 1024
    #: Width x height from the header. A 48 MP phone picture is 8064 x 6048 = 48.8 million.
    max_pixels: int = 50_000_000
    #: Address space of the decoder child.
    max_memory: int = 768 * 1024 * 1024
    #: All five files together.
    max_output: int = 32 * 1024 * 1024
    cpu_seconds: int = 30
    wall_seconds: float = 60

    def for_child(self) -> tuple[int, int, int, int]:
        return self.max_pixels, self.max_memory, self.max_output, self.cpu_seconds


class Size(NamedTuple):
    """One of the five files: ``edge`` is the longest side it may have."""

    name: str
    mime: str
    edge: int
    quality: int


#: The master comes first; the other four are made from its pixels.
SIZES = (
    Size("master-2048", "image/jpeg", 2048, 88),
    Size("webp-512", "image/webp", 512, 80),
    Size("webp-1024", "image/webp", 1024, 80),
    Size("webp-1600", "image/webp", 1600, 80),
    Size("jpeg-1024", "image/jpeg", 1024, 82),
)


@dataclass(frozen=True)
class Rendition:
    name: str
    mime: str
    width: int
    height: int
    data: bytes


@dataclass(frozen=True)
class Pictures:
    source_sha256: str
    pipeline_version: str
    #: In the order of ``SIZES``.
    renditions: tuple[Rendition, ...]
