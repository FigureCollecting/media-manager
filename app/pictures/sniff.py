"""What the bytes say they are. No name and no declared type is ever asked for, and nothing is decoded."""

from __future__ import annotations

from collections.abc import Iterator

#: HEIF major brands of one HEVC picture (``mif1`` names no codec), and of a sequence.
_HEIC_STILL = {b"heic", b"heix", b"heim", b"heis", b"mif1"}
_HEIF_SEQUENCE = {b"hevc", b"hevx", b"hevm", b"hevs", b"msf1"}
#: HEIF item types that hold pixels in another codec. The brand proves nothing: libvips itself reports
#: ``heif-compression`` from it, and calls AV1 in a ``heic`` file "hevc".
_NOT_HEVC = {b"av01", b"avc1", b"evc1", b"j2k1", b"jpeg", b"unci", b"vvc1"}


def picture_type(data: bytes) -> str | None:
    """``jpeg``, ``png``, ``webp`` or ``heic``; None for anything else."""
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[4:8] == b"ftyp" and data[8:12] in _HEIC_STILL | _HEIF_SEQUENCE:
        return None if any(kind in _NOT_HEVC for kind in _heif_item_types(data)) else "heic"
    return None


def is_animated(data: bytes, kind: str) -> bool:
    """Whether the file holds more than one frame."""
    if kind == "png":
        for name, start in _png_chunks(data):
            if name == b"acTL":
                return int.from_bytes(data[start : start + 4], "big") > 1
            if name == b"IDAT":
                return False
    if kind == "webp":
        return sum(name == b"ANMF" for name, _ in webp_chunks(data)) > 1
    return kind == "heic" and data[8:12] in _HEIF_SEQUENCE


def _heif_item_types(data: bytes) -> Iterator[bytes]:
    """The type of each item the file lists: meta > iinf > infe. Each search stays inside its box, so no byte is
    read more than three times however many boxes there are."""
    for meta, meta_end in _boxes(data, b"meta", 0, len(data)):
        for table, end in _boxes(data, b"iinf", meta + 4, meta_end):
            entries = table + (6 if data[table : table + 1] == b"\0" else 8)
            for entry, _ in _boxes(data, b"infe", entries, end):
                # version and flags (4), item id (2, or 4 from version 3), protection index (2)
                kind = entry + (10 if data[entry : entry + 1] == b"\3" else 8)
                yield data[kind : kind + 4]


def _boxes(data: bytes, wanted: bytes, at: int, end: int) -> Iterator[tuple[int, int]]:
    """Where each ``wanted`` box between ``at`` and ``end`` has its content, and where it ends."""
    while at + 8 <= end:
        size, head = int.from_bytes(data[at : at + 4], "big"), 8
        if size == 1:
            size, head = int.from_bytes(data[at + 8 : at + 16], "big"), 16
        if size == 0:
            size = end - at
        if size < head:
            return
        if data[at + 4 : at + 8] == wanted:
            yield at + head, min(at + size, end)
        at += size


def _png_chunks(data: bytes) -> Iterator[tuple[bytes, int]]:
    at = 8
    while at + 8 <= len(data):
        yield data[at + 4 : at + 8], at + 8
        at += 12 + int.from_bytes(data[at : at + 4], "big")


def webp_chunks(data: bytes) -> Iterator[tuple[bytes, int]]:
    """Each chunk's name and where it ends (a chunk of odd length has a padding byte)."""
    at = 12
    while at + 8 <= len(data):
        size = int.from_bytes(data[at + 4 : at + 8], "little")
        name = data[at : at + 4]
        at += 8 + size + size % 2
        yield name, at
