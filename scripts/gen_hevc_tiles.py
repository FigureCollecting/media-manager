"""Encode the flat 512 px HEVC tiles the HEIC fixtures are assembled from.

Run once, where the ``kvazaar`` encoder (BSD) is installed, only to change the tiles:

    python scripts/gen_hevc_tiles.py tests/fixtures/pictures/hevc_tiles.json

The tests need no HEVC encoder: tests/picture_fixtures.py wraps these tiles in a HEIF container itself.
"""

from __future__ import annotations

import base64
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SIZE = 512
COLOURS = {
    "red": (200, 40, 40),
    "green": (40, 180, 60),
    "blue": (40, 60, 200),
    "yellow": (220, 210, 50),
    "cyan": (50, 200, 210),
    "grey": (120, 120, 120),
    "p3red": (185, 71, 65),
}


def ycc(rgb: tuple[int, int, int]) -> tuple[int, int, int]:
    """Full-range BT.601, as in a JPEG."""
    r, g, b = rgb
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return round(y), round(128 + (b - y) / 1.772), round(128 + (r - y) / 1.402)


def encode(rgb: tuple[int, int, int]) -> bytes:
    y, cb, cr = ycc(rgb)
    quarter = SIZE * SIZE // 4
    with tempfile.TemporaryDirectory() as tmp:
        raw, out = Path(tmp, "in.yuv"), Path(tmp, "out.hevc")
        raw.write_bytes(bytes([y]) * SIZE * SIZE + bytes([cb]) * quarter + bytes([cr]) * quarter)
        command = ["kvazaar", "-i", str(raw), "--input-res", f"{SIZE}x{SIZE}", "-o", str(out)]
        command += ["--qp", "12", "--period", "1", "--range", "pc", "--colormatrix", "smpte170m"]
        command += ["--no-info"]
        subprocess.run(command, check=True, capture_output=True)
        return out.read_bytes()


if __name__ == "__main__":
    tiles = {name: base64.b64encode(encode(rgb)).decode() for name, rgb in COLOURS.items()}
    document = {"size": SIZE, "colours": COLOURS, "annexb": tiles}
    Path(sys.argv[1]).write_text(json.dumps(document, indent=1) + "\n")
