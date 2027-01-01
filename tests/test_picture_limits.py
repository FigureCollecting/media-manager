"""What one tenant's faulty or hostile client can take from the store, and that the other tenant never notices.

Every limit is a tenant's own. The other tenant's calls run beside each attack and must keep their usual time.
"""

from __future__ import annotations

import datetime as dt
import gc
import hashlib
import json
import re
import subprocess
import sys
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import grpc
import pytest
from app.picture_store import service as service_module
from app.picture_store.bucket import Bucket, StorageError
from app.picture_store.v1 import pictures_pb2 as pb
from app.picture_store.v1 import pictures_pb2_grpc as pb_grpc
from app.pictures import Pictures, PictureStepFault, Rendition
from app.telemetry import Logger, use_logger
from moto import mock_aws

from picture_fakes import (
    ALPHA,
    BETA,
    BUCKET,
    NAMES,
    Kit,
    answer_of,
    as_caller,
    chunks,
    ended,
    head,
    made_up_buckets,
    new_id,
    picture,
    wait_until,
    whole,
)

Code = grpc.StatusCode
UNAVAILABLE = (Code.UNAVAILABLE, "UNAVAILABLE")
TIMED_OUT = (Code.DEADLINE_EXCEEDED, "TIMED_OUT")
SERVICE = pb.DESCRIPTOR.services_by_name["PictureStoreService"]
METHODS = [method.name for method in SERVICE.methods]
ROOT = Path(__file__).parents[1]
GOOD = picture()
#: No call of the other tenant may take longer than this while the first one misbehaves.
USUAL = 1.0


@pytest.fixture()
def lines() -> Iterator[list[str]]:
    written: list[str] = []
    before = use_logger(Logger(service="picture-store", sink=written.append, level="trace"))
    yield written
    use_logger(before)


@pytest.fixture()
def admin() -> Iterator[Any]:
    with mock_aws():
        yield made_up_buckets()


@pytest.fixture()
def kits(admin: Any, lines: list[str]) -> Iterator[Callable[..., Kit]]:
    running: list[Kit] = []

    def start(**options: Any) -> Kit:
        running.append(Kit(admin, **options))
        return running[-1]

    yield start
    for kit in running:
        kit.stop()


@pytest.fixture()
def kit(kits: Callable[..., Kit]) -> Kit:
    return kits(patience=0.6)


def open_silently(
    kit: Kit, method: str, hold: threading.Event, timeout: float | None = 25, who: str = ALPHA
) -> Any:
    """Open a call and send not one message, whatever kind of call the contract says it is."""

    def nothing() -> Iterator[Any]:
        hold.wait(25)
        yield from ()

    streams = SERVICE.methods_by_name[method].server_streaming
    kind = kit.channel.stream_stream if streams else kit.channel.stream_unary
    call = kind(
        f"/{SERVICE.full_name}/{method}",
        request_serializer=lambda message: message.SerializeToString(),
        response_deserializer=lambda data: data,
    )
    open_call = call if streams else call.future
    return open_call(nothing(), metadata=as_caller(who), timeout=timeout)


def the_other_tenant_works_as_usual(kit: Kit) -> None:
    picture_id = new_id()
    for call in (
        lambda: kit.put(picture_id, GOOD, who=BETA),
        lambda: kit.get(picture_id, who=BETA),
        lambda: kit.page(who=BETA),
        lambda: kit.delete(picture_id, who=BETA),
    ):
        began = time.monotonic()
        call()
        assert time.monotonic() - began < USUAL


# --- threads ------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_calls_that_say_nothing_never_hold_up_the_other_tenant(kit: Kit, method: str) -> None:
    hold = threading.Event()
    silent = [open_silently(kit, method, hold) for _ in range(150)]
    time.sleep(0.5)
    try:
        for _ in range(3):
            the_other_tenant_works_as_usual(kit)
    finally:
        hold.set()
        for call in silent:
            call.cancel()
    wait_until(kit.desk.idle)


def test_a_crowd_of_slow_lists_never_holds_up_the_other_tenant(kit: Kit) -> None:
    def slow(n: int, op: str, key: str) -> None:
        time.sleep(2)

    kit.s3.before = slow
    request = pb.ListPicturesRequest()
    crowd = [
        kit.stub.ListPictures.future(request, metadata=as_caller(ALPHA), timeout=20)
        for _ in range(200)
    ]
    time.sleep(0.2)
    the_other_tenant_works_as_usual(kit)
    codes = [call.exception(timeout=20) for call in crowd]
    assert {error.code() for error in codes if error} == {Code.UNAVAILABLE}
    assert codes.count(None) == service_module.CALLS["ListPictures"]


@pytest.mark.parametrize("method", [name for name in METHODS if name != "DeletePicture"])
def test_a_tenant_can_erase_whatever_its_other_calls_do(kit: Kit, method: str) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    hold = threading.Event()
    silent = [open_silently(kit, method, hold) for _ in range(150)]
    time.sleep(0.3)
    began = time.monotonic()
    assert kit.delete(picture_id) == 6
    assert time.monotonic() - began < USUAL
    hold.set()
    for call in silent:
        call.cancel()


def test_a_call_over_the_limit_is_refused_at_once_and_the_log_says_why(
    kit: Kit, lines: list[str]
) -> None:
    hold = threading.Event()
    most = service_module.CALLS["ListPictures"]
    silent = [open_silently(kit, "ListPictures", hold) for _ in range(most)]
    time.sleep(0.3)
    began = time.monotonic()
    assert answer_of(lambda: kit.page()) == UNAVAILABLE
    assert time.monotonic() - began < 0.5
    line = json.loads(lines[-1])
    assert (line["refused"], line["reason"]) == ("UNAVAILABLE", "full_ListPictures")
    hold.set()
    for call in silent:
        call.cancel()
    wait_until(kit.desk.idle)
    assert kit.page() == ([], "")


@pytest.mark.parametrize("tenants", [1, 2, 3, 10])
def test_every_tenant_at_all_its_limits_still_leaves_threads_free(tenants: int) -> None:
    assert set(service_module.CALLS) == set(METHODS)
    most = sum(service_module.CALLS.values()) * tenants
    assert service_module.threads_for(tenants) >= most + 16


def test_the_server_has_the_threads_for_its_tenants(kit: Kit) -> None:
    assert kit.service.threads == service_module.threads_for(2)


# --- time ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_a_call_that_says_nothing_ends_soon(
    kits: Callable[..., Kit], lines: list[str], method: str
) -> None:
    kit = kits(first=0.4)
    hold = threading.Event()
    began = time.monotonic()
    call = open_silently(kit, method, hold, timeout=None)
    assert answer_of(lambda: list(call) if method == "GetRendition" else call.result()) == TIMED_OUT
    assert 0.3 < time.monotonic() - began < 2
    hold.set()
    wait_until(kit.desk.idle)
    assert json.loads(lines[-1])["tenant"] == "alpha"


def test_a_caller_with_a_very_short_deadline_is_still_answered(kit: Kit) -> None:
    request = pb.ListPicturesRequest()
    answer = kit.stub.ListPictures(request, metadata=as_caller(ALPHA), timeout=0.45)
    assert list(answer.picture_ids) == []


def test_a_put_that_falls_silent_ends_soon_and_leaves_nothing(kits: Callable[..., Kit]) -> None:
    kit = kits(silence=0.4)
    hold = threading.Event()

    def stalls() -> Iterator[Any]:
        yield from whole(new_id(), GOOD)[:2]
        hold.wait(20)

    began = time.monotonic()
    assert answer_of(lambda: kit.send(stalls(), timeout=20)) == TIMED_OUT
    assert time.monotonic() - began < 2
    hold.set()
    wait_until(kit.desk.idle)
    assert kit.keys() == []


def test_a_slow_sender_that_never_falls_silent_is_served(kits: Callable[..., Kit]) -> None:
    kit = kits(silence=0.4)

    def slowly() -> Iterator[Any]:
        yield head(picture_id, GOOD)
        for message in chunks(GOOD, 20000):
            time.sleep(0.15)
            yield message

    picture_id = new_id()
    assert len(kit.send(slowly()).renditions) == 5


def test_a_tenants_fourth_picture_at_once_is_refused_before_it_is_read(kit: Kit) -> None:
    # Each one in progress may hold 20 MiB: this number is what the process's memory limit rests on.
    rest = threading.Event()

    def slowly() -> Iterator[Any]:
        yield from whole(new_id(), GOOD)[:2]
        rest.wait(20)

    three = [kit.put_later(slowly()) for _ in range(3)]
    time.sleep(0.3)
    began = time.monotonic()
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == UNAVAILABLE
    assert time.monotonic() - began < 0.3
    assert len(kit.put(new_id(), GOOD, who=BETA).renditions) == 5
    rest.set()
    assert {ended(call)[1] for call in three} == {"HASH_MISMATCH"}


@pytest.mark.parametrize("slow_ones", [1, 2])
def test_slow_uploads_never_hold_up_a_fast_one_of_the_same_tenant(
    kits: Callable[..., Kit], slow_ones: int
) -> None:
    kit = kits(patience=0.3)
    rest = threading.Event()

    def slowly(picture_id: str) -> Iterator[Any]:
        first, *more = whole(picture_id, GOOD)
        yield first
        yield more[0]
        rest.wait(20)
        yield from more[1:]

    ids = [new_id() for _ in range(slow_ones)]
    slow = [kit.put_later(slowly(picture_id), timeout=25) for picture_id in ids]
    wait_until(lambda: all(kit.desk.putting(("alpha", picture_id)) for picture_id in ids))
    time.sleep(0.5)  # longer than anybody waits for a place
    for _ in range(3):
        began = time.monotonic()
        assert len(kit.put(new_id(), GOOD).renditions) == 5
        assert time.monotonic() - began < USUAL
    assert not any(call.done() for call in slow)
    rest.set()
    assert all(len(call.result(timeout=10).renditions) == 5 for call in slow)


def test_every_put_that_was_let_in_gets_its_turn(kits: Callable[..., Kit]) -> None:
    kit = kits(patience=5)
    kit.step.go_on.clear()
    most = service_module.CALLS["PutPicture"]
    puts = [kit.put_later(whole(new_id(), GOOD)) for _ in range(most)]
    wait_until(lambda: kit.desk.waiting() == most - 1)
    assert kit.step.runs == 1
    kit.step.go_on.set()
    assert all(len(call.result(timeout=10).renditions) == 5 for call in puts)


def large(data: bytes, **_: Any) -> Pictures:
    """Files far larger than what gRPC and the kernel hold on the way: a reader must read to get them."""
    files = (Rendition(name, "image/jpeg", 9, 9, name.encode() * 800_000) for name in NAMES)
    return Pictures(hashlib.sha256(data).hexdigest(), "t", tuple(files))


def test_readers_that_never_read_are_cut_off(kits: Callable[..., Kit], lines: list[str]) -> None:
    kit = kits(patience=0.3, longest_read=1.5, make=lambda tenant: large)
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    request = pb.GetRenditionRequest(picture_id=picture_id, rendition=pb.RENDITION_JPEG_2048)
    held = [
        kit.stub.GetRendition(request, metadata=as_caller(ALPHA))
        for _ in range(service_module.READING.places)
    ]
    for call in held:
        next(call)
    assert answer_of(lambda: kit.get(picture_id)) == UNAVAILABLE
    wait_until(kit.desk.idle)
    assert len(kit.get(picture_id)[1]) == len("webp-512") * 800_000
    for call in held:
        assert answer_of(lambda call=call: list(call))[0] is Code.CANCELLED
    cut = [json.loads(line) for line in lines if "rpc.cut_off" in line]
    assert len(cut) == len(held)
    assert {(line["tenant"], line["picture_id"]) for line in cut} == {("alpha", picture_id)}


def test_a_reader_that_reads_is_not_cut_off_later(
    kits: Callable[..., Kit], lines: list[str]
) -> None:
    kit = kits(longest_read=0.4)
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    kit.get(picture_id)
    time.sleep(0.6)
    assert "rpc.cut_off" not in "".join(lines)


def test_the_times_are_these_unless_a_test_says_otherwise() -> None:
    times = service_module.Times()
    assert (times.patience, times.first, times.silence) == (10, 5, 15)
    assert (times.longest_put, times.longest_delete) == (300, 60)
    assert (times.longest_list, times.longest_read) == (30, 30)


# --- a listing without an end -------------------------------------------------------------------


def one_page(tenant: str, *names: str) -> dict[str, Any]:
    now = dt.datetime.now(dt.UTC)
    found = [{"Key": f"{tenant}/{name}", "LastModified": now} for name in names]
    return {"Contents": found, "IsTruncated": True}


def test_a_bucket_that_gives_the_same_page_again_is_an_error(kit: Kit, lines: list[str]) -> None:
    page = one_page("alpha", f"{new_id()}/manifest")

    def same(**_: Any) -> dict[str, Any]:
        # Read for ever, it would fill the memory: the entries of one picture are kept together.
        assert len(kit.s3.calls) < 50
        return page

    kit.s3.instead["list_objects_v2"] = same
    assert answer_of(lambda: kit.page()) == UNAVAILABLE
    assert json.loads(lines[-1])["reason"] == "endless_listing"
    assert len(kit.s3.calls) == 2


def test_a_page_that_starts_over_is_an_error() -> None:
    class Back:
        asked = 0

        def list_objects_v2(self, *, StartAfter: str, **_: Any) -> dict[str, Any]:  # noqa: N803
            self.asked += 1
            assert self.asked < 50
            return one_page("alpha", "1" if StartAfter.endswith("2") else "2")

    with pytest.raises(StorageError, match="endless_listing"):
        list(Bucket(Back(), "b", "alpha").list())


def test_a_listing_that_goes_on_and_on_is_timed_out(kits: Callable[..., Kit]) -> None:
    kit = kits(longest_list=1.5)
    asked = 0

    def more(**_: Any) -> dict[str, Any]:
        nonlocal asked
        asked += 1
        time.sleep(0.01)
        return one_page("alpha", f"{asked:08d}-0000-4000-8000-000000000000/webp-512")

    kit.s3.instead["list_objects_v2"] = more
    began = time.monotonic()
    request = pb.ListPicturesRequest()
    assert answer_of(lambda: kit.stub.ListPictures(request, metadata=as_caller(ALPHA))) == TIMED_OUT
    assert time.monotonic() - began < 3


# --- memory -------------------------------------------------------------------------------------

STORE = """
import os, sys, time
from pathlib import Path
import picture_fakes as fakes
from app.picture_store.bucket import Bucket
from app.picture_store.desk import Desk
from app.picture_store.identity import Tenants
from app.picture_store.service import PictureService, add_to_server
from app.picture_store.store import PictureStore
desk, folder = Desk(), fakes.FolderS3(Path(sys.argv[1]))
stores = {
    who: PictureStore(tenant, Bucket(folder, fakes.BUCKETS[tenant], tenant), desk, fakes.FakeStep())
    for who, tenant in fakes.TENANTS.items()
}
server, port = add_to_server(PictureService(Tenants(stores), desk), "127.0.0.1:0")
server.start()
print(port, flush=True)
os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # nobody reads the log, and a full pipe would stop the server
time.sleep(60)
"""

CROWD = """
import sys
import grpc
import picture_fakes as fakes
from app.picture_store.v1 import pictures_pb2 as pb
address, first, callers, size = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
big = pb.PutPictureRequest(chunk=b"x" * size).SerializeToString()
def sent():
    if first == "head":
        yield fakes.head(fakes.new_id(), b"x", size=20 * 1024 * 1024).SerializeToString()
    for _ in range(3):
        yield big
channel = grpc.insecure_channel(address)
put = channel.stream_unary("/media.pictures.v1.PictureStoreService/PutPicture")
who = fakes.as_caller(fakes.ALPHA)
calls = [put.future(sent(), metadata=who, timeout=20) for _ in range(callers)]
print(*{call.exception(timeout=25).code().name for call in calls})
"""


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="reads /proc")
@pytest.mark.parametrize(
    ("first", "callers", "megabytes"),
    # The many: each call leaves something in gRPC's own buffers, although none of it is read.
    [("chunk", 6, 20), ("head", 6, 20), ("chunk", 150, 1)],
    ids=["a chunk", "a chunk after the head", "many callers"],
)
def test_messages_that_are_too_large_take_no_memory(
    tmp_path: Path, first: str, callers: int, megabytes: int
) -> None:
    env = {"PYTHONPATH": f"{ROOT}:{ROOT / 'tests'}", "PATH": "/usr/bin:/bin"}
    process = subprocess.Popen(
        [sys.executable, "-c", STORE, str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=env,
    )

    def most_memory() -> int:
        status = Path(f"/proc/{process.pid}/status").read_text()
        return int(re.search(r"VmHWM:\s+(\d+)", status).group(1)) // 1024  # type: ignore[union-attr]

    try:
        assert process.stdout is not None
        address = f"127.0.0.1:{int(process.stdout.readline())}"
        with grpc.insecure_channel(address) as channel:
            stub = pb_grpc.PictureStoreServiceStub(channel)
            stub.ListPictures(pb.ListPicturesRequest(), metadata=as_caller(BETA), timeout=10)
            idle = most_memory()
            attack = [address, first, str(callers), str(megabytes * 1024 * 1024)]
            answers = subprocess.run(
                [sys.executable, "-c", CROWD, *attack],
                capture_output=True,
                text=True,
                timeout=25,
                env=env,
            ).stdout.split()
            assert answers and set(answers) <= {"UNAVAILABLE", "RESOURCE_EXHAUSTED"}
            assert most_memory() - idle < 40
            stub.ListPictures(pb.ListPicturesRequest(), metadata=as_caller(BETA), timeout=5)
    finally:
        process.kill()
        process.wait(10)


def too_late(kit: Kit, data: bytes) -> None:
    """Its turn does not come in time."""
    kit.step.go_on.clear()
    first = kit.put_later(whole(new_id(), GOOD))
    assert kit.step.started.wait(5)
    assert answer_of(lambda: kit.put(new_id(), data)) == UNAVAILABLE
    kit.step.go_on.set()
    first.result(timeout=10)


def given_up(kit: Kit, data: bytes) -> None:
    """Its caller goes away while the decoder works."""
    kit.step.started.clear()
    kit.step.go_on.clear()
    put = kit.put_later(whole(new_id(), data))
    assert kit.step.started.wait(5)
    put.cancel()
    wait_until(kit.desk.idle)
    kit.step.go_on.set()


def faulty(kit: Kit, data: bytes) -> None:
    kit.step.error = PictureStepFault("the decoder broke off")
    assert answer_of(lambda: kit.put(new_id(), data)) == UNAVAILABLE
    kit.step.error = None


def wrong_hash(kit: Kit, data: bytes) -> None:
    sent = [head(new_id(), data, digest=b"x" * 32), *chunks(data)]
    assert answer_of(lambda: kit.send(sent))[1] == "HASH_MISMATCH"


def no_bucket(kit: Kit, data: bytes) -> None:
    def fail(n: int, op: str, key: str) -> None:
        raise ConnectionResetError

    kit.s3.before = fail
    assert answer_of(lambda: kit.put(new_id(), data)) == UNAVAILABLE
    kit.forget()


@pytest.mark.parametrize(
    "fail", [too_late, given_up, faulty, wrong_hash, no_bucket], ids=lambda f: f.__name__
)
def test_a_put_that_fails_gives_its_memory_back_at_once(
    kits: Callable[..., Kit], fail: Callable[[Kit, bytes], None]
) -> None:
    kit = kits(patience=0.2)
    fail(kit, GOOD)  # whatever is made once is made now
    data = picture("large") * 30
    gc.collect()
    gc.disable()  # it would free them too, some day
    tracemalloc.start()
    try:
        for _ in range(4):
            fail(kit, data)
        wait_until(kit.desk.idle)
        wait_until(lambda: tracemalloc.get_traced_memory()[0] < len(data), 2)
    finally:
        tracemalloc.stop()
        gc.enable()


def test_a_file_sent_as_one_chunk_is_refused_by_grpc_itself(kit: Kit) -> None:
    data = b"x" * (5 * 1024 * 1024)
    sent = [head(new_id(), data), pb.PutPictureRequest(chunk=data)]
    assert answer_of(lambda: kit.send(sent))[0] is Code.RESOURCE_EXHAUSTED
    assert kit.keys() == []


def test_a_stored_file_larger_than_any_we_write_is_not_read_whole(
    kit: Kit, lines: list[str], monkeypatch: Any
) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    size = len(kit.get(picture_id, pb.RENDITION_JPEG_1024)[1])
    monkeypatch.setattr("app.picture_store.bucket.MAX_OBJECT", size)
    assert len(kit.get(picture_id, pb.RENDITION_JPEG_1024)[1]) == size
    monkeypatch.setattr("app.picture_store.bucket.MAX_OBJECT", size - 1)
    assert answer_of(lambda: kit.get(picture_id, pb.RENDITION_JPEG_1024)) == UNAVAILABLE
    assert json.loads(lines[-1])["reason"] == "object_too_large"


def test_the_decoder_may_answer_no_more_than_the_store_can_read_back(kit: Kit) -> None:
    given: list[int] = []
    make = kit.store._make

    def watched(data: bytes, *, limits: Any, cancel: Any) -> Any:
        given.append(limits.max_output)
        return make(data, limits=limits, cancel=cancel)

    kit.store._make = watched
    kit.put(new_id(), GOOD)
    assert given == [12 * 1024 * 1024]


# --- what the log says, and what leaves ---------------------------------------------------------


def fault_texts() -> set[str]:
    """Every text a PictureStepFault is raised with, read from the sources."""
    found: set[str] = set()
    for folder in ("pictures", "picture_store"):
        for path in (ROOT / "app" / folder).glob("*.py"):
            found.update(re.findall(r'PictureStepFault\(\s*"([^"]+)"', path.read_text()))
    return found


def test_every_fault_of_the_decoder_has_a_word_of_its_own(kit: Kit, lines: list[str]) -> None:
    texts = fault_texts()
    assert len(texts) >= 7
    words = set()
    for text in sorted(texts):
        kit.step.error = PictureStepFault(text)
        assert answer_of(lambda: kit.put(new_id(), GOOD)) == UNAVAILABLE
        words.add(json.loads(lines[-1])["reason"])
    assert len(words) == len(texts) and "decoder_fault" not in words
    assert all(re.fullmatch(r"decoder_[a-z_]+", word) for word in words)


def test_a_fault_with_a_text_we_do_not_know_is_not_quoted(kit: Kit, lines: list[str]) -> None:
    kit.step.error = PictureStepFault("PLANTED words")
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == UNAVAILABLE
    assert json.loads(lines[-1])["reason"] == "decoder_fault"
    assert "PLANTED" not in "".join(lines)


def test_the_log_says_which_wait_was_too_long(kit: Kit, lines: list[str]) -> None:
    kit.step.go_on.clear()
    first = kit.put_later(whole(new_id(), GOOD))
    assert kit.step.started.wait(5)
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == UNAVAILABLE
    assert json.loads(lines[-1])["reason"] == "full_putting"
    kit.step.go_on.set()
    first.result()


@pytest.mark.parametrize(
    "changed",
    [
        {"width": "40"},
        {"height": None},
        {"width": -1},
        {"width": 2**31},
        {"height": True},
        {"size_bytes": 1.5},
        {"mime_type": 7},
        {"sha256": "zz"},
        {"sha256": 5},
        {"name": ["webp-512"]},
    ],
    ids=str,
)
def test_a_manifest_with_a_wrong_type_is_unavailable_and_quotes_nothing(
    kit: Kit, lines: list[str], changed: dict[str, Any]
) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    key = f"alpha/{picture_id}/manifest"
    manifest = json.loads(kit.admin.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    for info in manifest["files"]:
        if info["name"] == "webp-512":
            info.update(changed)
    kit.admin.put_object(Bucket=BUCKET, Key=key, Body=json.dumps(manifest).encode())
    assert answer_of(lambda: kit.get(picture_id)) == UNAVAILABLE
    assert json.loads(lines[-1])["reason"] == "unreadable_manifest"


@pytest.mark.parametrize("changed", [{"pipeline_version": 3}, {"sha256": None}, {"size_bytes": ""}])
def test_the_manifests_own_fields_are_checked_too(kit: Kit, changed: dict[str, Any]) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    key = f"alpha/{picture_id}/manifest"
    manifest = json.loads(kit.admin.get_object(Bucket=BUCKET, Key=key)["Body"].read())
    body = json.dumps({**manifest, **changed}).encode()
    kit.admin.put_object(Bucket=BUCKET, Key=key, Body=body)
    assert answer_of(lambda: kit.put(picture_id, GOOD)) == UNAVAILABLE


def test_a_delete_that_only_leaves_a_marker_is_an_error() -> None:
    class Marks:
        def delete_object(self, **_: Any) -> dict[str, Any]:
            return {"DeleteMarker": True}

    with pytest.raises(StorageError, match="bucket_keeps_versions"):
        Bucket(Marks(), "b", "alpha").delete("x")


def test_a_put_stopped_while_it_waits_for_its_turn_leaves_the_queue(kit: Kit) -> None:
    kit.step.go_on.clear()
    first = kit.put_later(whole(new_id(), GOOD))
    assert kit.step.started.wait(5)
    waiting = new_id()
    second = kit.put_later(whole(waiting, GOOD))
    wait_until(lambda: kit.desk.putting(("alpha", waiting)))
    kit.delete(waiting)
    assert ended(second) == (Code.FAILED_PRECONDITION, "STOPPED_BY_DELETE")
    kit.step.go_on.set()
    first.result()
