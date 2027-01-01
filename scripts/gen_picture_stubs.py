"""Generate the Python stubs of the picture store's own proto.

    python scripts/gen_picture_stubs.py [REPO_ROOT]

Writes ``app/picture_store/v1/pictures_pb2.py``, ``pictures_pb2.pyi`` and
``pictures_pb2_grpc.py`` (git-ignored) from
``proto/media/pictures/v1/pictures.proto``. Needs grpcio-tools (a dev
dependency). As scripts/gen_spine_stubs.py does, the proto is staged under
the package's own path so that protoc emits package-relative imports; the
wire names do not change.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

PROTO = Path("proto/media/pictures/v1/pictures.proto")
PACKAGE = Path("app/picture_store/v1")


def main(argv: list[str]) -> int:
    from grpc_tools import protoc

    root = Path(argv[1] if len(argv) > 1 else Path(__file__).resolve().parent.parent)
    with tempfile.TemporaryDirectory() as scratch:
        staged = Path(scratch) / PACKAGE / PROTO.name
        staged.parent.mkdir(parents=True)
        staged.write_bytes((root / PROTO).read_bytes())
        rc = protoc.main(
            [
                "grpc_tools.protoc",
                f"-I{scratch}",
                f"--python_out={root}",
                f"--pyi_out={root}",
                f"--grpc_python_out={root}",
                str(staged),
            ]
        )
    if rc != 0:
        print(f"gen_picture_stubs: protoc exited {rc}", file=sys.stderr)
        return 1
    made = sorted(p.name for p in (root / PACKAGE).glob("pictures_pb2*"))
    print(f"gen_picture_stubs: wrote {made}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
