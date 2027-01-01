"""The smoke test of Dockerfile.pictures. It runs INSIDE the built image, with no network and a read-only root::

    python tests/picture_image_smoke.py write DIR   # outside: the made-up pictures of tests/picture_fixtures.py
    docker run ... -v DIR:/pictures:ro -v tests/picture_image_smoke.py:/smoke.py:ro IMAGE python /smoke.py

It starts both containers' commands as they are, except that the bucket is a dictionary, and sends pictures through
them. It uses only what the image holds. Exit status 0 and a last line ``smoke: ok`` mean it passed.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
import uuid
from hashlib import sha256
from pathlib import Path

#: None of these belongs in this image.
ABSENT = (
    "PIL alembic celery fastapi grpc_tools imagehash jwt kombu numpy pip psycopg2 redis scipy sqlalchemy starlette "
    "uvicorn app.main app.workers app.models"
).split()
CALLER = "pages-api.alpha.serviceaccount.identity.linkerd.mesh.test"
#: The store as it is, with a dictionary for a bucket.
STORE = """
import datetime as dt, io, os, sys
from app.picture_store import server
from botocore.exceptions import ClientError

class Memory:
    def __init__(self, tenant):
        self.held = {}
    def put_object(self, *, Key, Body, **_):
        self.held[Key] = Body
        return {}
    def delete_object(self, *, Key, **_):
        self.held.pop(Key, None)
        return {}
    def get_object(self, *, Key, **_):
        if Key not in self.held:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.held[Key])}
    def list_objects_v2(self, *, Prefix, StartAfter, **_):
        now = dt.datetime.now(dt.UTC)
        keys = sorted(k for k in self.held if k.startswith(Prefix) and k > StartAfter)
        return {"Contents": [{"Key": k, "LastModified": now} for k in keys]}

server.s3_client = Memory
sys.exit(server.main(os.environ, server.wait_for_signal))
"""


def check(true: bool, what: str) -> None:
    print("ok  " if true else "FAIL", what, flush=True)
    if not true:
        sys.exit(1)


def found(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def main() -> None:
    # This file lies outside /app, where the folder /app itself would pass for the package "app".
    sys.path[0] = "/app"
    check(os.getuid() != 0, "not root")
    check(found("app.picture_store.server") and found("app.pictures.server"), "both programs")
    check([name for name in ABSENT if found(name)] == [], "nothing of the other lanes")
    try:
        Path("/app/written").write_text("x")
        check(False, "the root is read-only")
    except OSError:
        check(True, "the root is read-only")
    # As shipped, without settings, it refuses to start and says why.
    bare = subprocess.run(
        [sys.executable, "-m", "app.picture_store.server"], capture_output=True, text=True, env={}
    )
    check(bare.returncode == 2 and "PICTURES_REPLICAS" in bare.stdout, "refuses without settings")

    import grpc
    from app.picture_store.v1 import pictures_pb2 as pb
    from app.picture_store.v1 import pictures_pb2_grpc as pb_grpc

    room = Path(tempfile.mkdtemp())
    (room / "tenants").mkdir()
    key = room / "key.json"
    key.write_text('{"access_key": "made", "secret_key": "up"}')
    key.chmod(0o440)
    tenant = {
        "identities": [CALLER],
        "endpoint_url": "https://storage.test",
        "region": "nowhere",
        "bucket": "made-up",
        "key_file": str(key),
        "decoder_socket": str(room / "decoder.sock"),
    }
    (room / "tenants" / "alpha.json").write_text(json.dumps(tenant))
    line = str(room / "decoder.sock")
    env = {
        "PICTURES_REPLICAS": "1",
        "PICTURES_TENANTS_DIR": str(room / "tenants"),
    }
    decoder = subprocess.Popen([sys.executable, "-m", "app.pictures.server", line], env={})
    store = subprocess.Popen([sys.executable, "-c", STORE], env=env)
    until = time.monotonic() + 30
    while True:
        try:
            with urllib.request.urlopen("http://127.0.0.1:8081/healthz", timeout=2) as answer:
                if answer.status == 200 and os.path.exists(line):
                    break
        except OSError:
            pass
        if time.monotonic() > until:
            check(False, "both processes start within 30 s")
        time.sleep(0.1)

    who = (("l5d-client-id", CALLER),)
    with grpc.insecure_channel("127.0.0.1:50051") as channel:
        stub = pb_grpc.PictureStoreServiceStub(channel)

        def put(picture_id: str, data: bytes) -> pb.PutPictureResponse:
            head = pb.PutPictureRequest.Head(
                picture_id=picture_id, size_bytes=len(data), sha256=sha256(data).digest()
            )
            sent = [pb.PutPictureRequest(head=head)]
            sent += [
                pb.PutPictureRequest(chunk=data[at : at + 65536])
                for at in range(0, len(data), 65536)
            ]
            return stub.PutPicture(iter(sent), metadata=who, timeout=75)

        pictures = sorted(Path("/pictures").iterdir())
        check(len(pictures) >= 30, f"{len(pictures)} pictures to send")
        for path in pictures:
            wanted, _, name = path.name.partition("~")
            picture_id, data = str(uuid.uuid4()), path.read_bytes()
            try:
                said = f"{len(put(picture_id, data).renditions)} files"
            except grpc.RpcError as error:
                said = str(error.details())
            check(said == (wanted if wanted != "ok" else "5 files"), f"{name}: {said}")
            if wanted == "ok":
                request = pb.GetRenditionRequest(
                    picture_id=picture_id, rendition=pb.RENDITION_JPEG_2048
                )
                first, *rest = stub.GetRendition(request, metadata=who, timeout=8)
                body = b"".join(m.chunk for m in rest)
                check(sha256(body).digest() == first.info.sha256, f"{name}: read back")
                check(b"PLANTED" not in body, f"{name}: nothing planted is left")
                gone = stub.DeletePicture(
                    pb.DeletePictureRequest(picture_id=picture_id), metadata=who, timeout=20
                )
                check(gone.objects_deleted == 6, f"{name}: erased")
    for process, name in ((store, "store"), (decoder, "decoder")):
        process.terminate()
        check(process.wait(30) == 0, f"the {name} stops when it is told to")
    print("smoke: ok")


def write(folder: Path) -> None:
    """Every picture of the harness table, as ``<the answer it must get>~<name>``. It needs Pillow and numpy."""
    from picture_fixtures import TABLE

    folder.mkdir(parents=True, exist_ok=True)
    for name, (make, code) in TABLE.items():
        label = name.replace(",", "").replace(" ", "-").replace("/", "-")
        (folder / f"{code or 'ok'}~{label}").write_bytes(make())


if __name__ == "__main__":
    write(Path(sys.argv[2])) if sys.argv[1:2] == ["write"] else main()
