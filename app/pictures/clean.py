"""The parent's own look at each file the decoder child made: picture data and nothing else, of a size it can name.

It reads the file's structure, not its pixels, and allows only the segments a picture needs, so a kind of metadata
nobody thought of fails too. The answer may be hostile and its reader holds keys: nothing here keeps a list of what
it finds, and each look ends after a few segments.
"""

from __future__ import annotations

import re

from .sniff import webp_chunks

_APP0, _SOF0, _SOS, _EOI = 0xE0, 0xC0, 0xDA, 0xD9
#: Quantisation tables, frame header (baseline), Huffman tables, scan, restart interval.
_JPEG_PICTURE = {0xDB, _SOF0, 0xC4, _SOS, 0xDD}
#: A JFIF header is exactly this long when it holds no thumbnail.
_JFIF_BYTES = 16
#: Our own JPEGs have about ten.
_MOST_SEGMENTS = 32
#: The first marker after entropy-coded data: no stuffed byte and no restart.
_MARKER = re.compile(rb"\xff(?![\x00\xd0-\xd7])")


def clean_size(mime: str, data: bytes) -> tuple[int, int] | None:
    """The width and height the file itself claims, or None if it holds anything but one picture."""
    return _jpeg_size(data) if mime == "image/jpeg" else _webp_size(data)


def _jpeg_size(data: bytes) -> tuple[int, int] | None:
    if data[:2] != b"\xff\xd8":
        return None
    at, size = 2, None
    for _ in range(_MOST_SEGMENTS):
        if data[at : at + 2] == bytes((0xFF, _EOI)):
            return size if at + 2 == len(data) else None
        if at + 4 > len(data) or data[at] != 0xFF:
            return None
        marker, length = data[at + 1], int.from_bytes(data[at + 2 : at + 4], "big")
        jfif = marker == _APP0 and length == _JFIF_BYTES and data[at + 4 : at + 9] == b"JFIF\0"
        if marker not in _JPEG_PICTURE and not jfif:
            return None
        if marker == _SOF0:
            if size is not None or length < 8:
                return None
            height = int.from_bytes(data[at + 5 : at + 7], "big")
            size = int.from_bytes(data[at + 7 : at + 9], "big"), height
        at += 2 + length
        if marker == _SOS:
            following = _MARKER.search(data, at)
            at = following.start() if following else len(data)
    return None


def _webp_size(data: bytes) -> tuple[int, int] | None:
    """One lossy frame and no other chunk: a WebP with metadata or alpha has at least two."""
    whole = data[:4] == b"RIFF" and int.from_bytes(data[4:8], "little") + 8 == len(data)
    first = next(webp_chunks(data), None)
    # A key frame: 3 bytes of flags, a fixed mark, then 14 bits each of width and height.
    if not whole or data[8:12] != b"WEBP" or first != (b"VP8 ", len(data)):
        return None
    if data[23:26] != b"\x9d\x01\x2a" or len(data) < 30:
        return None
    width, height = (int.from_bytes(data[at : at + 2], "little") & 0x3FFF for at in (26, 28))
    return width, height
