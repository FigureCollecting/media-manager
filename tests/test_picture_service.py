"""The picture store over gRPC: who may call, what is refused, and that a tenant sees only its own pictures."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
import time
from collections.abc import Iterator
from typing import Any

import grpc
import pytest
from app.picture_store import service as service_module
from app.picture_store.bucket import Bucket, s3_client
from app.picture_store.config import TenantSettings
from app.picture_store.desk import Budget, Stopped, Ticket
from app.picture_store.identity import Tenants
from app.picture_store.store import PictureStore
from app.picture_store.v1 import pictures_pb2 as pb
from app.pictures import PictureStepFault
from app.telemetry import Logger, use_logger
from botocore.exceptions import ClientError, ReadTimeoutError
from moto import mock_aws

from picture_fakes import (
    ALL_NAMES,
    ALPHA,
    BETA,
    BUCKET,
    BUCKETS,
    NAMES,
    TENANTS,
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
MALFORMED = (Code.INVALID_ARGUMENT, "MALFORMED_REQUEST")
UNAVAILABLE = (Code.UNAVAILABLE, "UNAVAILABLE")
SERVICE = pb.DESCRIPTOR.services_by_name["PictureStoreService"]
RENDITIONS = [v for v in pb.Rendition.values() if v != pb.RENDITION_UNSPECIFIED]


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
def kit(admin: Any, lines: list[str]) -> Iterator[Kit]:
    running = Kit(admin, patience=0.6)
    yield running
    running.stop()


# --- who is calling -----------------------------------------------------------------------------


def every_call(kit: Kit, metadata: Any) -> dict[str, tuple[grpc.StatusCode, str]]:
    """Each call the proto has, so that a fifth one cannot be added without this test seeing it."""
    answers = {}
    for method in SERVICE.methods:
        request = getattr(pb, method.input_type.name)()
        call = getattr(kit.stub, method.name)
        message = iter([request]) if method.name == "PutPicture" else request

        def run(call: Any = call, message: Any = message) -> Any:
            answer = call(message, metadata=metadata, timeout=5)
            return list(answer) if hasattr(answer, "__iter__") else answer

        answers[method.name] = answer_of(run)
    return answers


def test_the_service_has_exactly_the_four_calls_and_no_tenant_field() -> None:
    assert [m.name for m in SERVICE.methods] == [
        "PutPicture",
        "GetRendition",
        "DeletePicture",
        "ListPictures",
    ]
    messages = list(pb.DESCRIPTOR.message_types_by_name.values())
    messages += [nested for m in messages for nested in m.nested_types]
    fields = {field.name for message in messages for field in message.fields}
    assert not {name for name in fields if "tenant" in name or "client" in name or "owner" in name}


@pytest.mark.parametrize(
    "metadata",
    [
        (),
        (("l5d-client-id", ""),),
        (("l5d-client-id", ALPHA), ("l5d-client-id", ALPHA)),
        (("l5d-client-id", ALPHA), ("l5d-client-id", BETA)),
        (("x-l5d-client-id", ALPHA), ("client-id", ALPHA)),
    ],
    ids=["absent", "empty", "twice the same", "two", "other header"],
)
def test_no_single_identity_is_unauthenticated_on_every_call(kit: Kit, metadata: Any) -> None:
    answers = every_call(kit, metadata)
    assert set(answers.values()) == {(Code.UNAUTHENTICATED, "UNAUTHENTICATED")}
    assert kit.untouched()


@pytest.mark.parametrize(
    "who",
    [
        "stranger.alpha.serviceaccount.identity.linkerd.mesh.test",
        ALPHA.upper(),
        ALPHA.replace("pages", "Pages"),
        f" {ALPHA}",
        f"{ALPHA} ",
        f"{ALPHA}.",
        ALPHA[:-1],
        f"{ALPHA}x",
        f"{ALPHA},{BETA}",
        "alpha",
    ],
)
def test_any_other_identity_is_denied_on_every_call(kit: Kit, who: str) -> None:
    answers = every_call(kit, as_caller(who))
    assert set(answers.values()) == {(Code.PERMISSION_DENIED, "PERMISSION_DENIED")}
    assert kit.untouched()


# --- two tenants --------------------------------------------------------------------------------


@pytest.mark.parametrize(("owner", "other"), [(ALPHA, BETA), (BETA, ALPHA)], ids=["a", "b"])
def test_another_tenants_picture_looks_exactly_like_a_missing_one(
    kit: Kit, owner: str, other: str
) -> None:
    theirs, missing = new_id(), new_id()
    kit.put(theirs, picture(), who=owner)
    ours = kit.taps[TENANTS[other]]
    seen = []
    for picture_id in (theirs, missing):
        kit.forget()
        got = answer_of(lambda picture_id=picture_id: kit.get(picture_id, who=other))
        erased = kit.delete(picture_id, who=other)
        # The same storage calls in the same order, so the time taken is of the same class too.
        seen.append(
            (got, erased, [(op, key.replace(picture_id, "<id>")) for op, key in ours.calls])
        )
        assert kit.taps[TENANTS[owner]].calls == []
    assert seen[0] == seen[1]
    assert seen[0][:2] == ((Code.NOT_FOUND, "NOT_FOUND"), 0)
    assert kit.page(who=other) == ([], "")
    assert kit.page(who=owner) == ([theirs], "")
    assert kit.names(theirs, TENANTS[owner]) == ALL_NAMES


def use(kit: Kit, method: str, who: str, picture_id: str) -> None:
    """One good call of each kind the proto has; KeyError for a fifth one nobody wrote a case for."""
    {
        "PutPicture": lambda: kit.put(new_id(), picture(), who=who),
        "GetRendition": lambda: kit.get(picture_id, who=who),
        "DeletePicture": lambda: kit.delete(picture_id, who=who),
        "ListPictures": lambda: kit.page(who=who),
    }[method]()


@pytest.mark.parametrize("who", [ALPHA, BETA], ids=["a", "b"])
@pytest.mark.parametrize("method", [m.name for m in SERVICE.methods])
def test_each_call_leaves_with_its_own_tenants_key_to_its_own_bucket(
    kit: Kit, method: str, who: str
) -> None:
    """Real clients, made from each tenant's settings; what counts is the request as it leaves."""
    sent: list[tuple[str, str, str]] = []

    def watch(request: Any, **_: Any) -> None:
        name = request.headers["Authorization"]
        name = name.decode() if isinstance(name, bytes) else name
        _, _, host, path = request.url.split("?")[0].split("/", 3)
        query = request.url.partition("?")[2]
        sent.append(
            (name.partition("Credential=")[2].split("/")[0], host.split(".")[0], path + query)
        )

    stores = {}
    for identity, tenant in TENANTS.items():
        settings = TenantSettings(
            name=tenant,
            identities=(identity,),
            endpoint_url="https://s3.amazonaws.com",
            region="us-east-1",
            bucket=BUCKETS[tenant],
            decoder_socket="/nowhere",
            access_key=f"key-of-{tenant}",
            secret_key="testing",
        )
        client = s3_client(settings)
        client.meta.events.register("before-send.s3", watch)
        bucket = Bucket(client, settings.bucket, tenant)
        stores[identity] = PictureStore(tenant, bucket, kit.desk, kit.step)
    kit.service._tenants = Tenants(stores)
    for identity in TENANTS:
        kit.put("0b0e9f0a-7c1d-4e55-9d0a-52f8b4d1c0fe", picture(), who=identity)
    sent.clear()
    use(kit, method, who, "0b0e9f0a-7c1d-4e55-9d0a-52f8b4d1c0fe")
    tenant = TENANTS[who]
    assert {(key, bucket) for key, bucket, _ in sent} == {(f"key-of-{tenant}", BUCKETS[tenant])}
    assert all(f"{tenant}/" in rest or f"{tenant}%2F" in rest for _, _, rest in sent)


def test_a_slow_sender_of_one_tenant_does_not_hold_up_another(kit: Kit) -> None:
    hold, slow = threading.Event(), new_id()
    put = kit.put_later(slowly(whole(slow, GOOD)[:2], hold))
    wait_until(lambda: kit.desk.putting(("alpha", slow)))
    time.sleep(0.05)
    assert len(kit.put(new_id(), GOOD, who=BETA).renditions) == 5
    hold.set()
    assert ended(put) == (Code.INVALID_ARGUMENT, "HASH_MISMATCH")


def test_a_tenants_stuck_decoder_holds_up_only_that_tenant(kit: Kit) -> None:
    kit.step.go_on.clear()
    first = kit.put_later(whole(new_id(), GOOD))
    assert kit.step.started.wait(5)
    assert len(kit.put(new_id(), GOOD, who=BETA).renditions) == 5
    assert kit.steps["alpha-x"].runs == 1
    assert kit.step.runs == 1 and not first.done()
    kit.step.go_on.set()
    assert len(first.result().renditions) == 5


def test_readers_of_one_tenant_are_bounded_and_wait_their_turn(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    now, most, lock = 0, 0, threading.Lock()

    def enter(n: int, op: str, key: str) -> None:
        nonlocal now, most
        with lock:
            now += 1
            most = max(most, now)
        time.sleep(0.02)

    def leave(n: int, op: str, key: str) -> None:
        nonlocal now
        with lock:
            now -= 1

    kit.s3.before, kit.s3.after = enter, leave
    failed: list[BaseException] = []

    def read() -> None:
        try:
            kit.get(picture_id)
        except BaseException as error:
            failed.append(error)

    readers = [threading.Thread(target=read) for _ in range(24)]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(10)
    assert failed == []
    assert 1 < most <= service_module.READING.places == 4


def test_the_same_id_belongs_to_each_tenant_apart(kit: Kit) -> None:
    shared = new_id()
    kit.put(shared, picture("of alpha"))
    kit.put(shared, picture("of beta"), who=BETA)
    ours, theirs = kit.get(shared)[1], kit.get(shared, who=BETA)[1]
    assert ours != theirs
    assert kit.delete(shared, who=BETA) == 6
    assert kit.get(shared)[1] == ours
    assert answer_of(lambda: kit.get(shared, who=BETA)) == (Code.NOT_FOUND, "NOT_FOUND")


def test_a_page_token_is_worth_nothing_to_another_tenant(kit: Kit) -> None:
    for text in "abc":
        kit.put(new_id(), picture(text))
        kit.put(new_id(), picture(text), who=BETA)
    first, token = kit.page(2)
    assert len(first) == 2 and token
    kit.forget()
    assert answer_of(lambda: kit.page(2, token, who=BETA)) == MALFORMED
    assert kit.untouched()


# --- put ----------------------------------------------------------------------------------------


def test_put_answers_with_five_renditions_and_get_gives_each_back(kit: Kit) -> None:
    picture_id = new_id()
    answer = kit.put(picture_id, picture())
    assert answer.picture_id == picture_id
    assert answer.pipeline_version == "step-test"
    assert [info.rendition for info in answer.renditions] == RENDITIONS
    assert kit.names(picture_id) == ALL_NAMES
    by_kind = {info.rendition: info for info in answer.renditions}
    assert by_kind[pb.RENDITION_JPEG_2048].mime_type == "image/jpeg"
    assert by_kind[pb.RENDITION_WEBP_512].mime_type == "image/webp"
    wanted = {
        pb.RENDITION_WEBP_512: b"clean webp-512 ",
        pb.RENDITION_WEBP_1024: b"clean webp-1024 ",
        pb.RENDITION_WEBP_1600: b"clean webp-1600 ",
        pb.RENDITION_JPEG_1024: b"clean jpeg-1024 ",
        pb.RENDITION_JPEG_2048: b"clean master-2048 ",
    }
    for rendition, start in wanted.items():
        info, data, sizes = kit.get(picture_id, rendition)
        assert info == by_kind[rendition]
        assert data.startswith(start)
        assert info.sha256 == hashlib.sha256(data).digest()
        assert info.size_bytes == len(data)
        assert max(sizes) <= 65536


def test_a_large_rendition_comes_in_chunks_of_at_most_64_kib(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, picture())
    info, data, sizes = kit.get(picture_id, pb.RENDITION_JPEG_1024)
    assert len(data) == info.size_bytes > 65536
    assert sizes[0] == 65536 and len(sizes) == 2


def test_the_same_bytes_again_give_the_same_answer_without_new_work(kit: Kit) -> None:
    picture_id = new_id()
    first = kit.put(picture_id, picture())
    kit.forget()
    assert kit.put(picture_id, picture()) == first
    assert kit.step.runs == 1
    assert {op for op, _ in kit.s3.calls} == {"list_objects_v2", "get_object"}


def test_other_bytes_for_a_known_id_are_refused_and_change_nothing(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, picture("one"))
    before = kit.get(picture_id)
    answer = answer_of(lambda: kit.put(picture_id, picture("two")))
    assert answer == (Code.ALREADY_EXISTS, "ALREADY_EXISTS")
    assert kit.get(picture_id) == before
    assert kit.step.runs == 1


@pytest.mark.parametrize(
    "refusal",
    ["UNSUPPORTED_FORMAT", "TOO_MANY_BYTES", "TOO_MANY_PIXELS", "UNDECODABLE", "ANIMATED"],
)
def test_the_steps_refusal_is_the_whole_message(kit: Kit, refusal: str) -> None:
    data = f"REFUSE {refusal}".encode()
    assert answer_of(lambda: kit.put(new_id(), data)) == (Code.INVALID_ARGUMENT, refusal)
    assert kit.keys() == []


def test_a_step_that_ran_out_of_time_is_timed_out(kit: Kit) -> None:
    answer = answer_of(lambda: kit.put(new_id(), b"REFUSE TIMED_OUT"))
    assert answer == (Code.DEADLINE_EXCEEDED, "TIMED_OUT")
    assert kit.keys() == []


GOOD = picture()
WRONG_HASH = hashlib.sha256(b"something else").digest()


@pytest.mark.parametrize(
    "messages",
    [
        lambda i: [head(i, GOOD, digest=WRONG_HASH), *chunks(GOOD)],
        lambda i: [head(i, GOOD), *chunks(GOOD[:-1])],
        lambda i: [head(i, GOOD)],
        lambda i: [head(i, GOOD), *chunks(GOOD), *chunks(b"x")],
        lambda i: [head(i, GOOD, size=len(GOOD) + 1), *chunks(GOOD)],
        lambda i: [head(i, GOOD, size=len(GOOD) - 1), *chunks(GOOD)],
        lambda i: [head(i, GOOD, size=0), *chunks(GOOD)],
    ],
    ids=["hash", "cut short", "no bytes", "longer", "size over", "size under", "size zero"],
)
def test_bytes_that_are_not_the_announced_ones_are_a_hash_mismatch(kit: Kit, messages: Any) -> None:
    answer = answer_of(lambda: kit.send(messages(new_id())))
    assert answer == (Code.INVALID_ARGUMENT, "HASH_MISMATCH")
    assert kit.step.runs == 0
    assert kit.keys() == []


def test_too_many_bytes_is_said_from_the_head_alone(kit: Kit) -> None:
    limit = 20 * 1024 * 1024
    over = [head(new_id(), b"", size=limit + 1)]
    assert answer_of(lambda: kit.send(over)) == (Code.INVALID_ARGUMENT, "TOO_MANY_BYTES")
    at_limit = [head(new_id(), b"", size=limit)]
    assert answer_of(lambda: kit.send(at_limit)) == (Code.INVALID_ARGUMENT, "HASH_MISMATCH")


def test_a_picture_of_exactly_the_limit_is_taken(kit: Kit, monkeypatch: Any) -> None:
    monkeypatch.setattr(service_module, "MAX_BYTES", len(GOOD))
    kit.put(new_id(), GOOD)
    too_many = answer_of(lambda: kit.put(new_id(), GOOD + b"x"))
    assert too_many == (Code.INVALID_ARGUMENT, "TOO_MANY_BYTES")


@pytest.mark.parametrize(
    "messages",
    [
        lambda i: [],
        lambda i: [pb.PutPictureRequest()],
        lambda i: list(chunks(GOOD)),
        lambda i: [head(i, GOOD), head(i, GOOD), *chunks(GOOD)],
        lambda i: [head(i, GOOD), *chunks(GOOD), head(i, GOOD)],
        lambda i: [head(i, GOOD), pb.PutPictureRequest(), *chunks(GOOD)],
        lambda i: [head(i, GOOD), *chunks(GOOD, 65537)],
        lambda i: [head(i, GOOD, digest=b""), *chunks(GOOD)],
        lambda i: [head(i, GOOD, digest=b"x" * 31), *chunks(GOOD)],
        lambda i: [head(i, GOOD, size=-1), *chunks(GOOD)],
        lambda i: [head("", GOOD), *chunks(GOOD)],
        lambda i: [head(i.upper(), GOOD), *chunks(GOOD)],
        lambda i: [head(f"{i}/../{i}", GOOD), *chunks(GOOD)],
        lambda i: [head(f"{i}\n", GOOD), *chunks(GOOD)],
    ],
    ids=[
        "nothing",
        "empty first",
        "no head",
        "second head",
        "late head",
        "empty part",
        "chunk over 64 KiB",
        "no hash",
        "short hash",
        "negative size",
        "no id",
        "id in capitals",
        "id with a path",
        "id with a newline",
    ],
)
def test_a_malformed_put_is_an_invalid_argument(kit: Kit, messages: Any) -> None:
    answer = answer_of(lambda: kit.send(messages("0b0e9f0a-7c1d-4e55-9d0a-52f8b4d1c0fe")))
    assert answer == MALFORMED
    assert kit.step.runs == 0
    assert kit.keys() == []


@pytest.mark.parametrize("bad", ["", "x", "../beta", "0B0E9F0A-7C1D-4E55-9D0A-52F8B4D1C0FE"])
def test_a_malformed_id_never_reaches_the_bucket(kit: Kit, bad: str) -> None:
    # A delete that answered OK to an id in capitals would tell its caller that a picture is gone while it is not.
    assert answer_of(lambda: kit.get(bad)) == MALFORMED
    assert answer_of(lambda: kit.delete(bad)) == MALFORMED
    assert kit.untouched()


@pytest.mark.parametrize("rendition", [0, 6, -1])
def test_an_unknown_rendition_is_an_invalid_argument(kit: Kit, rendition: int) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    answer = answer_of(lambda: kit.get(picture_id, rendition))
    assert answer == MALFORMED


# --- time ---------------------------------------------------------------------------------------


def slowly(first: list[Any], hold: threading.Event) -> Iterator[Any]:
    yield from first
    hold.wait(20)


def test_a_put_that_stalls_is_timed_out_while_its_caller_still_listens(kit: Kit) -> None:
    hold = threading.Event()
    started = time.monotonic()
    messages = slowly([head(new_id(), GOOD), *chunks(GOOD[:70000])], hold)
    answer = answer_of(lambda: kit.send(messages, timeout=2))
    hold.set()
    assert answer == (Code.DEADLINE_EXCEEDED, "TIMED_OUT")
    assert time.monotonic() - started < 2
    assert kit.keys() == []


def test_a_put_without_a_deadline_gets_the_services_own(admin: Any, lines: list[str]) -> None:
    running = Kit(admin, longest_put=1.0)
    hold = threading.Event()
    try:
        answer = answer_of(lambda: running.send(slowly([head(new_id(), GOOD)], hold), timeout=None))
        assert answer == (Code.DEADLINE_EXCEEDED, "TIMED_OUT")
    finally:
        hold.set()
        running.stop()


def test_the_step_gets_only_the_time_that_is_left(kit: Kit) -> None:
    # A decoder that hangs is given up 2 s after its time: the caller must still be there to hear it.
    for timeout, least, most in ((8, 4.5, 5.7), (2.5, 0.5, 1.2)):
        kit.put(new_id(), GOOD, timeout=timeout)
        assert kit.step.wall_seconds is not None and least < kit.step.wall_seconds <= most
    kit.put(new_id(), GOOD, timeout=500)
    assert kit.step.wall_seconds == 60


def test_a_put_that_runs_past_its_deadline_in_the_last_write_leaves_no_picture(kit: Kit) -> None:
    picture_id = new_id()

    def slow_commit(n: int, op: str, key: str) -> None:
        if op == "put_object" and key.endswith("/manifest"):
            time.sleep(1.2)

    kit.s3.after = slow_commit
    assert answer_of(lambda: kit.put(picture_id, GOOD, timeout=1.5))[0] == Code.DEADLINE_EXCEEDED
    wait_until(lambda: kit.keys() == [])
    kit.forget()
    assert answer_of(lambda: kit.get(picture_id)) == (Code.NOT_FOUND, "NOT_FOUND")


def test_a_caller_that_goes_away_leaves_no_picture_and_frees_the_place(kit: Kit) -> None:
    kit.step.go_on.clear()
    call = kit.put_later([head(new_id(), GOOD), *chunks(GOOD)])
    assert kit.step.started.wait(5)
    call.cancel()
    # The step is never let go: only its cancel event can end it.
    wait_until(lambda: kit.desk.idle())
    assert kit.keys() == []
    kit.step.go_on.set()
    kit.put(new_id(), GOOD)


def test_a_caller_that_goes_away_before_it_sent_anything(kit: Kit, lines: list[str]) -> None:
    hold = threading.Event()
    call = kit.put_later(slowly([], hold))
    time.sleep(0.1)
    call.cancel()
    hold.set()
    wait_until(lambda: len(lines) == 1)
    # gRPC shows a caller that has gone either as an error or as the plain end of its messages: a race inside it.
    assert json.loads(lines[0])["code"] in {"canceled", "invalid_argument"}
    assert kit.desk.idle() and kit.untouched()


def test_messages_that_break_off_stop_the_put() -> None:
    def broken() -> Iterator[Any]:
        yield from chunks(GOOD[:10])
        raise RuntimeError("PLANTED")

    inbox = service_module.Inbox(broken())
    assert inbox.next(Budget(5), Ticket()) is not None
    with pytest.raises(Stopped) as caught:
        inbox.next(Budget(5), Ticket())
    assert not caught.value.by_delete


def test_a_call_that_ended_before_the_put_was_announced_does_no_work(kit: Kit) -> None:
    class Ended:
        said: tuple[Any, str] | None = None

        def invocation_metadata(self) -> Any:
            return as_caller(ALPHA)

        def time_remaining(self) -> None:
            return None

        def add_callback(self, callback: Any) -> bool:
            return False  # what gRPC answers when the call is over already

        def abort(self, code: Any, details: str) -> None:
            self.said = (code, details)
            raise RuntimeError

    context = Ended()
    with pytest.raises(RuntimeError):
        kit.service.PutPicture(iter(whole(new_id(), GOOD)), context)
    assert context.said == (Code.CANCELLED, "CANCELLED")
    assert kit.untouched() and kit.desk.idle()


def test_messages_wait_while_nobody_reads_them_and_keep_their_order() -> None:
    sent = list(chunks(GOOD, 20000))
    inbox = service_module.Inbox(iter(sent))
    time.sleep(0.25)
    received = []
    while (message := inbox.next(Budget(5), Ticket())) is not None:
        received.append(message)
    assert received == sent and len(sent) > 4  # more than the two that the inbox holds


def test_a_caller_that_gives_up_reading_frees_its_place(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    request = pb.GetRenditionRequest(picture_id=picture_id, rendition=pb.RENDITION_JPEG_1024)
    call = kit.stub.GetRendition(request, metadata=as_caller(ALPHA), timeout=10)
    assert next(call).WhichOneof("part") == "info"
    call.cancel()
    wait_until(kit.desk.idle)


def test_a_second_put_waits_for_the_first(kit: Kit) -> None:
    kit.step.go_on.clear()
    first = kit.put_later([head(new_id(), GOOD), *chunks(GOOD)])
    assert kit.step.started.wait(5)
    second = kit.put_later([head(new_id(), GOOD), *chunks(GOOD)])
    wait_until(lambda: kit.desk.waiting() == 1)
    assert kit.step.runs == 1
    kit.step.go_on.set()
    assert len(first.result().renditions) == len(second.result().renditions) == 5


def test_a_second_put_waits_no_longer_than_its_limit(kit: Kit) -> None:
    kit.step.go_on.clear()
    first = kit.put_later([head(new_id(), GOOD), *chunks(GOOD)])
    assert kit.step.started.wait(5)
    started = time.monotonic()
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == (Code.UNAVAILABLE, "UNAVAILABLE")
    assert 0.5 < time.monotonic() - started < 3
    kit.step.go_on.set()
    first.result()


def test_a_crowd_is_sent_away_at_once_so_that_deletes_find_a_thread(kit: Kit) -> None:
    kit.step.go_on.clear()
    first = kit.put_later([head(new_id(), GOOD), *chunks(GOOD)])
    assert kit.step.started.wait(5)
    crowd = [kit.put_later([head(new_id(), GOOD), *chunks(GOOD)]) for _ in range(12)]
    began = time.monotonic()
    assert kit.delete(new_id()) == 0
    assert time.monotonic() - began < 0.5
    assert {call.exception().code() for call in crowd} == {Code.UNAVAILABLE}
    kit.step.go_on.set()
    first.result()


# --- storage that fails ---------------------------------------------------------------------------


def client_error(code: str) -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": "PLANTED provider words"}}, "Any")


FAULTS = [
    client_error("InternalError"),
    client_error("AccessDenied"),
    client_error("NoSuchBucket"),
    ReadTimeoutError(endpoint_url="https://storage.test"),
    ConnectionResetError("PLANTED reset"),
]


@pytest.mark.parametrize("fault", FAULTS, ids=lambda f: type(f).__name__ + str(f)[-12:])
@pytest.mark.parametrize("op", ["put_object", "get_object", "list_objects_v2", "delete_object"])
def test_a_storage_error_is_unavailable_and_never_half_a_picture(
    kit: Kit, lines: list[str], op: str, fault: Exception
) -> None:
    known = new_id()
    kit.put(known, GOOD)

    def fail(n: int, called: str, key: str) -> None:
        if called == op:
            raise fault

    calls = {
        "put_object": lambda: kit.put(new_id(), GOOD),
        "get_object": lambda: kit.get(known),
        "list_objects_v2": lambda: kit.page(),
        "delete_object": lambda: kit.delete(known),
    }
    kit.s3.before = fail
    assert answer_of(calls[op]) == (Code.UNAVAILABLE, "UNAVAILABLE")
    kit.forget()
    assert kit.page() == ([known], "")
    assert "PLANTED" not in "".join(lines)


def test_a_body_that_breaks_off_is_unavailable_before_a_single_chunk(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)

    class Breaks:
        def read(self, most: int) -> bytes:
            raise ConnectionResetError

    real = kit.s3.real

    class Half:
        def get_object(self, **kwargs: Any) -> Any:
            answer = real.get_object(**kwargs)
            return answer if kwargs["Key"].endswith("manifest") else {"Body": Breaks()}

    kit.s3.real = Half()
    request = pb.GetRenditionRequest(picture_id=picture_id, rendition=pb.RENDITION_WEBP_512)
    call = kit.stub.GetRendition(request, metadata=as_caller(ALPHA), timeout=5)
    with pytest.raises(grpc.RpcError) as caught:
        next(call)
    assert (caught.value.code(), caught.value.details()) == (Code.UNAVAILABLE, "UNAVAILABLE")


@pytest.mark.parametrize("body", [b"", b"clean but another file"])
def test_a_stored_file_that_does_not_match_its_manifest_is_never_sent(
    kit: Kit, admin: Any, body: bytes
) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    admin.put_object(Bucket=BUCKET, Key=f"alpha/{picture_id}/webp-512", Body=body)
    assert answer_of(lambda: kit.get(picture_id)) == (Code.UNAVAILABLE, "UNAVAILABLE")
    assert kit.get(picture_id, pb.RENDITION_WEBP_1024)[1]


@pytest.mark.parametrize(
    "body", [b"", b"[]", b"{}", b'{"v":2}', b'{"v":1,"files":[]}', b'{"v":1,"files":[{}]}', b"\xff"]
)
def test_a_manifest_that_cannot_be_read_is_unavailable_and_can_still_be_erased(
    kit: Kit, admin: Any, body: bytes
) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    admin.put_object(Bucket=BUCKET, Key=f"alpha/{picture_id}/manifest", Body=body)
    assert answer_of(lambda: kit.get(picture_id)) == (Code.UNAVAILABLE, "UNAVAILABLE")
    assert kit.delete(picture_id) == 6


def test_a_fault_of_the_step_is_unavailable(kit: Kit) -> None:
    kit.step.error = PictureStepFault("the decoder could not start")
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == (Code.UNAVAILABLE, "UNAVAILABLE")
    assert kit.keys() == []


def test_a_bug_answers_internal_and_quotes_nothing(kit: Kit, lines: list[str]) -> None:
    kit.step.error = ValueError("PLANTED words of a bug")
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == (Code.INTERNAL, "INTERNAL")
    assert kit.keys() == []
    assert "ValueError" in lines[-1] and "PLANTED" not in "".join(lines)


# --- list ---------------------------------------------------------------------------------------


def test_list_walks_every_picture_once_in_pages(kit: Kit) -> None:
    ids = sorted(new_id() for _ in range(5))
    for picture_id in ids:
        kit.put(picture_id, GOOD)
    seen, token, pages = [], "", 0
    while True:
        page, token = kit.page(2, token)
        seen += page
        pages += 1
        if not token:
            break
    assert (seen, pages) == (ids, 3)
    assert kit.page(5) == (ids, "")
    assert kit.page(0) == (ids, "")
    assert kit.page(2_000_000) == (ids, "")


@pytest.mark.parametrize(
    "token", ["x", "djE", "=", "\u00e9", "A" * 5000], ids=["x", "short", "pad", "accent", "long"]
)
def test_a_made_up_token_or_size_is_an_invalid_argument(kit: Kit, token: str) -> None:
    assert answer_of(lambda: kit.page(1, token)) == MALFORMED
    assert answer_of(lambda: kit.page(-1)) == MALFORMED


# --- what is written down -------------------------------------------------------------------------


def test_the_bytes_sent_touch_neither_a_disk_nor_the_bucket(kit: Kit) -> None:
    marker = b"PLANTED-RAW-BYTES"
    written: list[str] = []
    watching = True

    def audit(event: str, args: tuple[Any, ...]) -> None:
        if watching and event == "open" and not isinstance(args[0], int):
            mode, flags = args[1] or "", args[2] or 0
            if set(str(mode)) & set("wax+") or flags & 3:
                written.append(str(args[0]))

    sys.addaudithook(audit)
    kit.put(new_id(), marker * 6000)
    watching = False
    assert written == []
    stored = kit.keys()
    assert len(stored) == 6
    for key in stored:
        assert marker not in kit.admin.get_object(Bucket=BUCKET, Key=key)["Body"].read()


def test_a_log_line_names_the_call_and_never_what_was_in_it(kit: Kit, lines: list[str]) -> None:
    picture_id = new_id()
    data = b"PLANTED holiday.jpg GPS 12.34,56.78 " * 3000
    kit.put(picture_id, data)
    kit.get(picture_id)
    for _ in range(2):
        kit.put(new_id(), data + b"x")
    token = kit.page(1)[1]
    kit.page(1, token)
    answer_of(lambda: kit.put(picture_id, picture("PLANTED")))
    kit.delete(picture_id)
    answer_of(lambda: kit.page(who="stranger"))
    answer_of(lambda: kit.page(1, "PLANTED-token"))
    text = "".join(lines)
    for planted in ("PLANTED", "holiday", "GPS", "12.34", token, "clean "):
        assert planted not in text
    entries = [json.loads(line) for line in lines]
    put = entries[0]
    assert put["event"] == "rpc.in"
    assert put["call"] == "/media.pictures.v1.PictureStoreService/PutPicture"
    assert (put["code"], put["peer"], put["picture_id"]) == ("ok", ALPHA, picture_id)
    assert (put["bytes_in"], put["pipeline_version"]) == (len(data), "step-test")
    assert put["duration_ms"] >= 0 and len(put["trace_id"]) == 32
    assert [e["code"] for e in entries[-5:]] == [
        "ok",
        "already_exists",
        "ok",
        "permission_denied",
        "invalid_argument",
    ]
    assert entries[-3]["objects_deleted"] == 6


def test_every_line_names_its_tenant_and_the_counters_add_up(kit: Kit, lines: list[str]) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    kit.put(picture_id, GOOD)
    size = len(kit.get(picture_id)[1])
    answer_of(lambda: kit.get(picture_id, who=BETA))
    answer_of(lambda: kit.page(who="stranger"))
    wait_until(lambda: len(lines) == 5)
    entries = [json.loads(line) for line in lines]
    assert [e.get("tenant") for e in entries] == ["alpha", "alpha", "alpha", "alpha-x", None]
    lines.clear()
    kit.service.write_counters()
    kit.service.write_counters()
    counted = [json.loads(line) for line in lines]
    assert [(e["event"], e["tenant"]) for e in counted[:2]] == [
        ("app.counters", "alpha"),
        ("app.counters", "alpha-x"),
    ]
    alpha, beta = counted[:2]
    assert (alpha["put_picture_ok"], alpha["get_rendition_ok"]) == (2, 1)
    assert (alpha["bytes_in"], alpha["bytes_out"]) == (2 * len(GOOD), size)
    assert beta["get_rendition_not_found"] == 1 and "bytes_out" not in beta
    # Counts since the start of the process: the second writing says the same.
    assert [{**e, "time": ""} for e in counted[:2]] == [{**e, "time": ""} for e in counted[2:]]


def test_the_line_continues_the_callers_trace(kit: Kit, lines: list[str]) -> None:
    trace = "0af7651916cd43dd8448eb211c80319c"
    metadata = (*as_caller(ALPHA), ("traceparent", f"00-{trace}-b7ad6b7169203331-01"))
    kit.stub.ListPictures(pb.ListPicturesRequest(), metadata=metadata, timeout=5)
    assert json.loads(lines[-1])["trace_id"] == trace


def test_the_step_must_give_exactly_the_five_files(kit: Kit) -> None:
    make = kit.store._make

    def four(*args: Any, **kwargs: Any) -> Any:
        made = make(*args, **kwargs)
        return type(made)(made.source_sha256, made.pipeline_version, made.renditions[:4])

    kit.store._make = four
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == (Code.UNAVAILABLE, "UNAVAILABLE")
    assert kit.keys() == []
    assert len(NAMES) == len(RENDITIONS) == 5
