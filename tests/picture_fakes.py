"""Stand-ins for the picture store's tests: a tapped S3 client, a picture step without a decoder, a running server.

Every picture here is invented bytes. The tenants are invented too, and one name is a prefix of the other on purpose.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import boto3
import grpc
from app.picture_store.bucket import Bucket
from app.picture_store.desk import Budget, Desk
from app.picture_store.identity import Tenants
from app.picture_store.service import PictureService, add_to_server
from app.picture_store.store import PictureStore
from app.picture_store.v1 import pictures_pb2 as pb
from app.picture_store.v1 import pictures_pb2_grpc as pb_grpc
from app.pictures import Cancelled, Code, Pictures, Refused, Rendition

ALPHA = "pages-api.alpha.serviceaccount.identity.linkerd.mesh.test"
BETA = "pages-api.alpha-x.serviceaccount.identity.linkerd.mesh.test"
TENANTS = {ALPHA: "alpha", BETA: "alpha-x"}
BUCKETS = {"alpha": "made-up-one", "alpha-x": "made-up-two"}
BUCKET = BUCKETS["alpha"]
NAMES = ("jpeg-1024", "master-2048", "webp-1024", "webp-1600", "webp-512")
ALL_NAMES = {*NAMES, "manifest"}
OPS = ("put_object", "get_object", "list_objects_v2", "delete_object")


def made_up_buckets() -> Any:
    """Call it inside ``mock_aws``: two buckets, no versions, each object its uploader's own."""
    client = boto3.client(
        "s3",
        region_name="us-east-1",
        aws_access_key_id="testing",
        aws_secret_access_key="testing",
    )
    for bucket in BUCKETS.values():
        client.create_bucket(Bucket=bucket, ObjectOwnership="ObjectWriter")
    return client


class Killed(BaseException):
    """The process died here: not an Exception, so no handler of the service can catch it as one."""


class TappedS3:
    """One tenant's S3 client: only the four calls the service may use, only its own bucket; recorded, and made to
    fail on demand."""

    def __init__(self, real: Any, tenant: str) -> None:
        self.real = real
        self.tenant = tenant
        self.calls: list[tuple[str, str]] = []
        self.before: Callable[[int, str, str], None] = lambda n, op, key: None
        self.after: Callable[[int, str, str], None] = lambda n, op, key: None
        #: A lying bucket: operation -> what answers in its place.
        self.instead: dict[str, Callable[..., Any]] = {}
        self._lock = threading.Lock()

    def __getattr__(self, op: str) -> Any:
        if op not in OPS:
            raise AssertionError(f"the service called S3 {op}, which nobody granted")

        def call(**kwargs: Any) -> Any:
            key = str(kwargs.get("Key", kwargs.get("Prefix")))
            with self._lock:
                self.calls.append((op, key))
                n = len(self.calls)
            assert kwargs["Bucket"] == BUCKETS[self.tenant] and key.startswith(f"{self.tenant}/")
            self.before(n, op, key)
            answer = (self.instead.get(op) or getattr(self.real, op))(**kwargs)
            self.after(n, op, key)
            return answer

        return call

    def forget(self) -> None:
        self.calls.clear()
        self.instead.clear()
        self.before = self.after = lambda n, op, key: None

    def die(self, at: int, *, done: bool) -> None:
        """Kill the process at its ``at``-th call from now, just before or just after it takes effect."""
        self.calls.clear()

        def before(n: int, op: str, key: str) -> None:
            if n > at or (n == at and not done):
                raise Killed

        def after(n: int, op: str, key: str) -> None:
            if n == at and done:
                raise Killed

        self.before, self.after = before, after


class FolderS3:
    """The four calls on a folder, for a test that really kills a process."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key.replace("/", "~")

    def put_object(self, *, Key: str, Body: bytes, **_: Any) -> dict[str, Any]:  # noqa: N803
        self._path(Key).write_bytes(Body)
        return {}

    def delete_object(self, *, Key: str, **_: Any) -> dict[str, Any]:  # noqa: N803
        self._path(Key).unlink(missing_ok=True)
        return {}

    def list_objects_v2(self, *, Prefix: str, StartAfter: str, **_: Any) -> dict[str, Any]:  # noqa: N803
        keys = sorted(p.name.replace("~", "/") for p in self.root.iterdir())
        now = dt.datetime.now(dt.UTC)
        found = [k for k in keys if k.startswith(Prefix) and k > StartAfter]
        return {"Contents": [{"Key": k, "LastModified": now} for k in found], "IsTruncated": False}


class FakeStep:
    """``make_renditions`` without a decoder. ``REFUSE <code>`` as the picture asks for that refusal."""

    def __init__(self) -> None:
        self.runs = 0
        self.wall_seconds: float | None = None
        self.started = threading.Event()
        self.go_on = threading.Event()
        self.go_on.set()
        self.error: Exception | None = None

    def __call__(self, data: bytes, *, limits: Any, cancel: threading.Event) -> Pictures:
        self.runs += 1
        self.wall_seconds = limits.wall_seconds
        self.started.set()
        while not self.go_on.wait(0.01):
            if cancel.is_set():
                raise Cancelled
        if self.error is not None:
            raise self.error
        if data.startswith(b"REFUSE "):
            raise Refused(Code(data.split()[1].decode()))
        digest = hashlib.sha256(data).hexdigest()
        files = []
        for at, name in enumerate(NAMES):
            kind = "webp" if name.startswith("webp") else "jpeg"
            body = f"clean {name} {digest} ".encode() * (1 if at else 900)
            files.append(Rendition(name, f"image/{kind}", 40 + at, 30, body))
        return Pictures(digest, "step-test", tuple(files))


def picture(text: str = "one") -> bytes:
    return (
        f"made-up picture {text} ".encode() * 5000
    )  # about 100 KB, so it takes more than one chunk


def new_id() -> str:
    return str(uuid.uuid4())


def head(
    picture_id: str, data: bytes, *, size: int | None = None, digest: bytes | None = None
) -> pb.PutPictureRequest:
    return pb.PutPictureRequest(
        head=pb.PutPictureRequest.Head(
            picture_id=picture_id,
            size_bytes=len(data) if size is None else size,
            sha256=hashlib.sha256(data).digest() if digest is None else digest,
        )
    )


def chunks(data: bytes, size: int = 65536) -> Iterator[pb.PutPictureRequest]:
    for at in range(0, len(data), size):
        yield pb.PutPictureRequest(chunk=data[at : at + size])


def whole(picture_id: str, data: bytes) -> list[pb.PutPictureRequest]:
    return [head(picture_id, data), *chunks(data)]


class Kit:
    """One server on a loopback port with two tenants, each with its own bucket, and calls as either of them."""

    def __init__(self, admin: Any, make: Any = None, **service: Any) -> None:
        self.admin = admin
        self.taps = {tenant: TappedS3(admin, tenant) for tenant in BUCKETS}
        self.s3 = self.taps["alpha"]
        self.steps = {tenant: FakeStep() for tenant in BUCKETS}
        self.step = self.steps["alpha"]
        self.make = make
        self.options = service
        self.server: grpc.Server | None = None
        self.start()

    def start(self) -> None:
        """A new process: empty memory, the same buckets."""
        self.stop()
        self.forget()
        self.desk = Desk()
        self.stores = {
            tenant: PictureStore(
                tenant,
                Bucket(tap, BUCKETS[tenant], tenant),
                self.desk,
                self.make(tenant) if self.make else self.steps[tenant],
            )
            for tenant, tap in self.taps.items()
        }
        self.store = self.stores["alpha"]
        tenants = Tenants({identity: self.stores[tenant] for identity, tenant in TENANTS.items()})
        self.service = PictureService(tenants, self.desk, **self.options)
        self.server, port = add_to_server(self.service, "127.0.0.1:0")
        self.server.start()
        self.channel = grpc.insecure_channel(f"127.0.0.1:{port}")
        self.stub = pb_grpc.PictureStoreServiceStub(self.channel)

    def stop(self) -> None:
        if self.server is not None:
            self.step.go_on.set()
            self.channel.close()
            self.server.stop(0).wait()

    def forget(self) -> None:
        for tap in self.taps.values():
            tap.forget()

    def untouched(self) -> bool:
        return not any(tap.calls for tap in self.taps.values())

    def keys(self, tenant: str = "alpha") -> list[str]:
        found = self.admin.list_objects_v2(Bucket=BUCKETS[tenant]).get("Contents", [])
        return [entry["Key"] for entry in found]

    def names(self, picture_id: str, tenant: str = "alpha") -> set[str]:
        prefix = f"{tenant}/{picture_id}/"
        return {k.removeprefix(prefix) for k in self.keys(tenant) if k.startswith(prefix)}

    def put(
        self, picture_id: str, data: bytes, who: str = ALPHA, timeout: float | None = 10
    ) -> pb.PutPictureResponse:
        return self.send(whole(picture_id, data), who, timeout)

    def send(self, messages: Any, who: str = ALPHA, timeout: float | None = 10) -> Any:
        return self.stub.PutPicture(iter(messages), metadata=as_caller(who), timeout=timeout)

    def put_later(self, messages: Any, who: str = ALPHA, timeout: float | None = 10) -> Any:
        return self.stub.PutPicture.future(iter(messages), metadata=as_caller(who), timeout=timeout)

    def get(
        self, picture_id: str, rendition: int = pb.RENDITION_WEBP_512, who: str = ALPHA
    ) -> tuple[pb.RenditionInfo, bytes, list[int]]:
        request = pb.GetRenditionRequest(picture_id=picture_id, rendition=rendition)
        first, *rest = list(self.stub.GetRendition(request, metadata=as_caller(who), timeout=10))
        assert first.WhichOneof("part") == "info"
        assert all(m.WhichOneof("part") == "chunk" for m in rest)
        return first.info, b"".join(m.chunk for m in rest), [len(m.chunk) for m in rest]

    def delete(self, picture_id: str, who: str = ALPHA, timeout: float = 10) -> int:
        request = pb.DeletePictureRequest(picture_id=picture_id)
        answer = self.stub.DeletePicture(request, metadata=as_caller(who), timeout=timeout)
        return answer.objects_deleted

    def page(self, size: int = 0, token: str = "", who: str = ALPHA) -> tuple[list[str], str]:
        request = pb.ListPicturesRequest(page_size=size, page_token=token)
        answer = self.stub.ListPictures(request, metadata=as_caller(who), timeout=10)
        return list(answer.picture_ids), answer.next_page_token

    def put_as_process(self, picture_id: str, data: bytes) -> None:
        """A put on this thread, without gRPC: a ``Killed`` from the bucket ends it as a dying process would."""
        with self.desk.put(("alpha", picture_id)) as ticket:
            self.store.put(picture_id, data, ticket, Budget(10))


def as_caller(who: str) -> tuple[tuple[str, str], ...]:
    return (("l5d-client-id", who),)


def answer_of(call: Callable[[], Any]) -> tuple[grpc.StatusCode, str]:
    """The status of a call that must fail."""
    try:
        call()
    except grpc.RpcError as error:
        return error.code(), error.details()
    raise AssertionError("the call was answered OK")


def ended(call: Any) -> tuple[grpc.StatusCode, str]:
    """The status of a call sent with ``put_later`` that must fail."""
    error = call.exception(timeout=10)
    assert error is not None, "the call was answered OK"
    return error.code(), error.details()


def wait_until(true: Callable[[], bool], seconds: float = 5) -> None:
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it never became true"
        time.sleep(0.005)
