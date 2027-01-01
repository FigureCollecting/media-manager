"""Nothing half-made is ever seen, and an erased picture stays erased: races, kills, leftovers, the hourly sweep."""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import grpc
import pytest
from app.picture_store import desk as desk_module
from app.picture_store.bucket import Bucket, StorageError
from app.picture_store.desk import Budget, Busy, Desk, Room, Stopped
from app.picture_store.store import PictureStore
from app.telemetry import Logger, use_logger
from moto import mock_aws

from picture_fakes import (
    ALL_NAMES,
    ALPHA,
    BETA,
    BUCKET,
    FakeStep,
    FolderS3,
    Killed,
    Kit,
    answer_of,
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
GOOD = picture()
GONE = (Code.NOT_FOUND, "NOT_FOUND")
STOPPED = (Code.FAILED_PRECONDITION, "STOPPED_BY_DELETE")
UNAVAILABLE = (Code.UNAVAILABLE, "UNAVAILABLE")
HOUR = dt.timedelta(hours=1)


@pytest.fixture()
def lines() -> Iterator[list[str]]:
    written: list[str] = []
    before = use_logger(Logger(service="picture-store", sink=written.append))
    yield written
    use_logger(before)


@pytest.fixture()
def kit(lines: list[str]) -> Iterator[Kit]:
    with mock_aws():
        running = Kit(made_up_buckets())
        yield running
        running.stop()


def later(hours: float) -> dt.datetime:
    return dt.datetime.now(dt.UTC) + hours * HOUR


class Pause:
    """Stops the process at one S3 call until it is let go."""

    def __init__(self, kit: Kit, op: str, ending: str, *, after: bool = False) -> None:
        self.reached, self.go_on = threading.Event(), threading.Event()

        def hook(n: int, called: str, key: str) -> None:
            if called == op and key.endswith(ending):
                self.reached.set()
                self.go_on.wait(10)

        if after:
            kit.s3.after = hook
        else:
            kit.s3.before = hook


# --- a delete in the middle of a put --------------------------------------------------------------


@pytest.mark.parametrize("name", ["jpeg-1024", "webp-512", "manifest"])
@pytest.mark.parametrize("after", [False, True], ids=["before", "after"])
def test_a_delete_in_the_middle_of_a_put_wins(kit: Kit, name: str, after: bool) -> None:
    picture_id = new_id()
    writing = Pause(kit, "put_object", f"/{name}", after=after)
    put = kit.put_later(whole(picture_id, GOOD))
    assert writing.reached.wait(5)
    answered: list[int] = []
    delete = threading.Thread(target=lambda: answered.append(kit.delete(picture_id)))
    delete.start()
    time.sleep(0.2)
    assert answered == [], "it answered while the put could still write"
    writing.go_on.set()
    delete.join(5)
    assert len(answered) == 1
    assert kit.keys() == []
    assert ended(put) == STOPPED
    time.sleep(0.2)
    assert kit.keys() == []


def reading(picture_id: str, hold: threading.Event) -> Iterator[Any]:
    yield head(picture_id, GOOD)
    yield from chunks(GOOD[:65536])
    hold.wait(20)
    yield from chunks(GOOD[65536:])


def test_delete_stops_a_put_that_is_still_sending(kit: Kit) -> None:
    picture_id, hold = new_id(), threading.Event()
    put = kit.put_later(reading(picture_id, hold))
    wait_until(lambda: kit.desk.putting(("alpha", picture_id)))
    assert kit.delete(picture_id) == 0
    assert ended(put) == STOPPED
    hold.set()
    time.sleep(0.2)
    assert kit.keys() == []


def test_delete_stops_a_put_inside_the_picture_step(kit: Kit) -> None:
    picture_id = new_id()
    kit.step.go_on.clear()
    put = kit.put_later(whole(picture_id, GOOD))
    assert kit.step.started.wait(5)
    assert kit.delete(picture_id) == 0  # the step is never let go: the delete itself ends it
    assert ended(put) == STOPPED
    assert kit.keys() == []


def test_delete_stops_a_put_that_waits_for_its_turn(kit: Kit) -> None:
    kit.step.go_on.clear()
    first = kit.put_later(whole(new_id(), GOOD))
    assert kit.step.started.wait(5)
    waiting = new_id()
    second = kit.put_later(whole(waiting, GOOD))
    wait_until(lambda: kit.desk.waiting() == 1)
    assert kit.delete(waiting) == 0
    assert ended(second) == STOPPED
    kit.step.go_on.set()
    first.result()
    assert kit.names(waiting) == set()


def test_a_put_that_arrives_while_the_delete_runs_is_stopped_too(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    erasing = Pause(kit, "delete_object", "/manifest")
    answered: list[int] = []
    delete = threading.Thread(target=lambda: answered.append(kit.delete(picture_id)))
    delete.start()
    assert erasing.reached.wait(5)
    assert answer_of(lambda: kit.put(picture_id, GOOD)) == STOPPED
    erasing.go_on.set()
    delete.join(5)
    assert answered == [6]
    assert kit.keys() == []


def test_a_put_after_the_delete_in_the_same_process_is_stopped(kit: Kit) -> None:
    erased, unknown = new_id(), new_id()
    kit.put(erased, GOOD)
    assert (kit.delete(erased), kit.delete(unknown)) == (6, 0)
    kit.forget()
    for picture_id in (erased, unknown):
        assert answer_of(lambda picture_id=picture_id: kit.put(picture_id, GOOD)) == STOPPED
    assert kit.untouched()
    # Only this tenant's id is erased, and only this process knows it.
    assert len(kit.put(erased, GOOD, who=BETA).renditions) == 5
    kit.start()
    assert len(kit.put(erased, GOOD).renditions) == 5


def test_the_memory_of_erased_ids_has_an_end(monkeypatch: Any) -> None:
    monkeypatch.setattr(desk_module, "MOST_ERASED", 2)
    desk = Desk()
    for name in "abc":
        with desk.deleting(("t", name), 1):
            pass
    with desk.put(("t", "a")):
        pass
    for name in "bc":
        with pytest.raises(Stopped), desk.put(("t", name)):
            pass
    assert desk.idle()


def test_delete_that_cannot_wait_any_longer_is_unavailable(kit: Kit) -> None:
    picture_id = new_id()
    writing = Pause(kit, "put_object", "/jpeg-1024")
    put = kit.put_later(whole(picture_id, GOOD))
    assert writing.reached.wait(5)
    assert answer_of(lambda: kit.delete(picture_id, timeout=1.5)) == UNAVAILABLE
    writing.go_on.set()
    assert ended(put) == STOPPED
    kit.forget()
    assert kit.delete(picture_id) == 0


def test_a_delete_does_not_touch_the_same_id_of_another_tenant(kit: Kit) -> None:
    picture_id = new_id()
    kit.step.go_on.clear()
    put = kit.put_later(whole(picture_id, GOOD), who=ALPHA)
    assert kit.step.started.wait(5)
    assert kit.delete(picture_id, who=BETA) == 0
    kit.step.go_on.set()
    assert len(put.result().renditions) == 5


# --- erase --------------------------------------------------------------------------------------


def test_delete_removes_all_six_objects_and_says_so(kit: Kit) -> None:
    kept, erased = new_id(), new_id()
    kit.put(kept, GOOD)
    kit.put(erased, GOOD)
    kit.forget()
    assert kit.delete(erased) == 6
    deletes = [key.rsplit("/", 1)[1] for op, key in kit.s3.calls if op == "delete_object"]
    assert deletes[0] == "manifest"
    assert kit.s3.calls[-1] == ("list_objects_v2", f"alpha/{erased}/")
    assert answer_of(lambda: kit.get(erased)) == GONE
    assert kit.page() == ([kept], "")
    assert kit.delete(erased) == 0


def test_delete_without_a_manifest_still_removes_and_counts_the_leftovers(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    kit.admin.delete_object(Bucket=BUCKET, Key=f"alpha/{picture_id}/manifest")
    assert answer_of(lambda: kit.get(picture_id)) == GONE
    assert kit.page() == ([], "")
    assert kit.delete(picture_id) == 5
    assert kit.keys() == []


def test_delete_also_takes_an_object_it_does_not_know(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    kit.admin.put_object(Bucket=BUCKET, Key=f"alpha/{picture_id}/webp-9999", Body=b"x")
    assert kit.delete(picture_id) == 7
    assert kit.keys() == []


def test_delete_never_answers_ok_while_something_is_left(kit: Kit) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    key = f"alpha/{picture_id}/webp-512"

    def comes_back(n: int, op: str, called: str) -> None:
        if (op, called) == ("delete_object", key):
            kit.admin.put_object(Bucket=BUCKET, Key=key, Body=b"back")

    kit.s3.after = comes_back
    assert answer_of(lambda: kit.delete(picture_id)) == UNAVAILABLE


def test_a_bucket_that_keeps_old_versions_is_never_called_erased(
    kit: Kit, lines: list[str]
) -> None:
    # There a delete only hides the object: the listing is empty and the bytes are still held.
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    kit.admin.put_bucket_versioning(Bucket=BUCKET, VersioningConfiguration={"Status": "Enabled"})
    assert answer_of(lambda: kit.delete(picture_id)) == UNAVAILABLE
    assert json.loads(lines[-1])["reason"] == "bucket_keeps_versions"
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == UNAVAILABLE


# --- the process dies ---------------------------------------------------------------------------

# A first put makes one list, five files and the manifest. An erase makes one list, six deletes and one list.
PUT_CALLS, DELETE_CALLS = 7, 8


def test_the_number_of_steps_is_what_the_kill_tests_cover(kit: Kit) -> None:
    picture_id = new_id()
    kit.put_as_process(picture_id, GOOD)
    assert len(kit.s3.calls) == PUT_CALLS
    kit.forget()
    kit.store.delete(picture_id, 5)
    assert len(kit.s3.calls) == DELETE_CALLS


@pytest.mark.parametrize("done", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("at", range(1, PUT_CALLS + 1))
def test_a_put_killed_at_any_step_shows_all_or_nothing(kit: Kit, at: int, done: bool) -> None:
    picture_id = new_id()
    kit.s3.die(at, done=done)
    with pytest.raises(Killed):
        kit.put_as_process(picture_id, GOOD)
    kit.start()
    committed = at == PUT_CALLS and done
    left = kit.names(picture_id)
    assert ("manifest" in left) == committed
    if committed:
        assert kit.page() == ([picture_id], "")
        assert kit.get(picture_id)[1]
    else:
        assert kit.page() == ([], "")
        assert answer_of(lambda: kit.get(picture_id)) == GONE
    # The caller sends it again, and later erases it.
    assert len(kit.put(picture_id, GOOD).renditions) == 5
    assert kit.names(picture_id) == ALL_NAMES
    assert kit.delete(picture_id) == 6
    assert kit.keys() == []


@pytest.mark.parametrize("at", range(1, PUT_CALLS + 1))
def test_a_delete_after_a_killed_put_leaves_nothing(kit: Kit, at: int) -> None:
    picture_id = new_id()
    kit.s3.die(at, done=True)
    with pytest.raises(Killed):
        kit.put_as_process(picture_id, GOOD)
    kit.start()
    left = len(kit.names(picture_id))
    assert kit.delete(picture_id) == left == at - 1
    assert kit.keys() == []


@pytest.mark.parametrize("done", [False, True], ids=["before", "after"])
@pytest.mark.parametrize("at", range(1, DELETE_CALLS + 1))
def test_a_delete_killed_at_any_step_can_be_repeated(kit: Kit, at: int, done: bool) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    kit.s3.die(at, done=done)
    with pytest.raises(Killed):
        kit.store.delete(picture_id, 5)
    kit.start()
    left = kit.names(picture_id)
    if "manifest" in left:
        assert left == ALL_NAMES
        assert kit.page() == ([picture_id], "")
    else:
        assert kit.page() == ([], "")
        assert answer_of(lambda: kit.get(picture_id)) == GONE
    assert kit.delete(picture_id) == len(left)
    assert kit.keys() == []


def run_quietly(work: Any, *args: Any) -> None:
    try:
        work(*args)
    except (Killed, Stopped, StorageError):
        return


def test_killed_between_stopping_the_put_and_erasing(kit: Kit) -> None:
    picture_id = new_id()
    writing, go_on = threading.Event(), threading.Event()

    def before(n: int, op: str, key: str) -> None:
        if (op, key) == ("put_object", f"alpha/{picture_id}/manifest"):
            writing.set()
            go_on.wait(10)
            raise Killed  # the manifest never leaves the dying process

    kit.s3.before = before
    put = threading.Thread(target=run_quietly, args=(kit.put_as_process, picture_id, GOOD))
    put.start()
    assert writing.wait(5)
    delete = threading.Thread(target=run_quietly, args=(kit.store.delete, picture_id, 5))
    delete.start()
    time.sleep(0.1)
    kit.s3.die(0, done=False)
    go_on.set()
    put.join(5)
    delete.join(5)
    kit.start()
    assert kit.page() == ([], "")
    assert kit.delete(picture_id) == 5
    time.sleep(0.2)
    assert kit.keys() == []


def test_a_manifest_that_lands_after_the_erase_shows_no_picture(kit: Kit) -> None:
    # A write whose answer was lost can take effect after the process that sent it is gone.
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    key = f"alpha/{picture_id}/manifest"
    late = kit.admin.get_object(Bucket=BUCKET, Key=key)["Body"].read()
    kit.delete(picture_id)
    kit.admin.put_object(Bucket=BUCKET, Key=key, Body=late)
    assert kit.page() == ([], "")
    assert answer_of(lambda: kit.get(picture_id)) == GONE
    assert kit.store.sweep(later(2)) == 1
    assert kit.keys() == []


CHILD = """
import sys, time
sys.path[:0] = sys.argv[2:4]
from pathlib import Path
from picture_fakes import FakeStep, FolderS3, picture
from app.picture_store.bucket import Bucket
from app.picture_store.desk import Budget, Desk
from app.picture_store.store import PictureStore

class Stalls(FolderS3):
    def put_object(self, **call):
        if call["Key"].endswith("/manifest"):
            print("at the manifest", flush=True)
            time.sleep(60)
        return super().put_object(**call)

desk = Desk()
store = PictureStore("alpha", Bucket(Stalls(Path(sys.argv[1])), "b", "alpha"), desk, FakeStep())
with desk.put(("alpha", sys.argv[4])) as ticket:
    store.put(sys.argv[4], picture(), ticket, Budget(50))
"""


def test_a_process_really_killed_before_the_manifest_leaves_a_picture_nobody_sees(
    tmp_path: Path,
) -> None:
    picture_id = new_id()
    here = Path(__file__).resolve().parent
    folder = tmp_path / "bucket"
    folder.mkdir()
    process = subprocess.Popen(
        [sys.executable, "-c", CHILD, str(folder), str(here.parent), str(here), picture_id],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None
    assert process.stdout.readline() == "at the manifest\n"
    os.kill(process.pid, signal.SIGKILL)
    assert process.wait(10) == -signal.SIGKILL
    process.stdout.close()

    store = PictureStore("alpha", Bucket(FolderS3(folder), "b", "alpha"), Desk(), FakeStep())
    assert len(list(folder.iterdir())) == 5
    assert store.page(10, None, Budget(5)) == ([], False)
    assert store.delete(picture_id, 5) == 5
    time.sleep(0.3)
    assert list(folder.iterdir()) == []


# --- a put that fails -----------------------------------------------------------------------------


def test_a_failed_put_cleans_up_after_itself(kit: Kit) -> None:
    def fail(n: int, op: str, key: str) -> None:
        if op == "put_object" and key.endswith("/webp-1600"):
            raise ConnectionResetError

    kit.s3.before = fail
    assert answer_of(lambda: kit.put(new_id(), GOOD)) == UNAVAILABLE
    assert kit.keys() == []


def test_a_put_that_cannot_clean_up_says_so_in_the_log(kit: Kit, lines: list[str]) -> None:
    picture_id = new_id()

    def fail(n: int, op: str, key: str) -> None:
        if key.endswith("/webp-1600") or n > 6:
            raise ConnectionResetError

    kit.s3.before = fail
    assert answer_of(lambda: kit.put(picture_id, GOOD)) == UNAVAILABLE
    entries = [json.loads(line) for line in lines]
    left = [e for e in entries if e["event"] == "app.picture_left_behind"]
    assert [(e["tenant"], e["picture_id"]) for e in left] == [("alpha", picture_id)]
    kit.forget()
    assert kit.page() == ([], "")


def test_a_put_repairs_a_picture_with_a_file_missing(kit: Kit) -> None:
    picture_id = new_id()
    first = kit.put(picture_id, GOOD)
    kit.admin.delete_object(Bucket=BUCKET, Key=f"alpha/{picture_id}/webp-512")
    assert answer_of(lambda: kit.get(picture_id)) == GONE
    assert answer_of(lambda: kit.put(picture_id, picture("two")))[0] == Code.ALREADY_EXISTS
    assert kit.put(picture_id, GOOD) == first
    assert kit.names(picture_id) == ALL_NAMES


# --- the sweep ----------------------------------------------------------------------------------


def leftovers(kit: Kit) -> str:
    picture_id = new_id()
    kit.admin.put_object(Bucket=BUCKET, Key=f"alpha/{picture_id}/webp-512", Body=b"half")
    return picture_id


def test_the_sweep_takes_what_has_no_manifest_after_an_hour(kit: Kit) -> None:
    complete = new_id()
    kit.put(complete, GOOD)
    half = leftovers(kit)
    assert kit.store.sweep(later(0.98)) == 0
    assert kit.names(half) == {"webp-512"}
    assert kit.stores["alpha-x"].sweep(later(1.02)) == 0
    assert kit.store.sweep(later(1.02)) == 1
    assert kit.names(half) == set()
    assert kit.names(complete) == ALL_NAMES


def test_the_sweep_leaves_what_is_not_its_own(kit: Kit) -> None:
    others = ["alpha/readme", "alpha/not-a-uuid/webp-512", "gamma/x/webp-512"]
    for key in others:
        kit.admin.put_object(Bucket=BUCKET, Key=key, Body=b"x")
    assert kit.store.sweep(later(5)) == 0
    assert kit.keys() == sorted(others)
    assert kit.page() == ([], "")


def test_the_sweep_keeps_and_reports_a_picture_with_a_file_missing(
    kit: Kit, lines: list[str]
) -> None:
    picture_id = new_id()
    kit.put(picture_id, GOOD)
    kit.admin.delete_object(Bucket=BUCKET, Key=f"alpha/{picture_id}/webp-512")
    assert kit.store.sweep(later(5)) == 0
    assert len(kit.names(picture_id)) == 5
    entry = json.loads(lines[-1])
    assert (entry["event"], entry["picture_id"]) == ("app.picture_damaged", picture_id)


def test_the_sweep_never_touches_a_running_put(kit: Kit) -> None:
    picture_id = new_id()
    writing = Pause(kit, "put_object", "/manifest")
    put = kit.put_later(whole(picture_id, GOOD))
    assert writing.reached.wait(5)
    assert kit.store.sweep(later(5)) == 0
    assert len(kit.names(picture_id)) == 5
    writing.go_on.set()
    put.result()
    assert kit.names(picture_id) == ALL_NAMES


def test_the_sweep_looks_again_before_it_removes(kit: Kit) -> None:
    # The put ends between the sweep's listing and its turn on this id.
    picture_id = leftovers(kit)

    def finish(n: int, op: str, key: str) -> None:
        if (op, key) == ("list_objects_v2", "alpha/"):
            kit.s3.forget()
            kit.put(picture_id, GOOD)

    kit.s3.after = finish
    assert kit.store.sweep(later(5)) == 0
    assert kit.names(picture_id) == ALL_NAMES


def test_the_sweep_goes_on_after_a_storage_error(kit: Kit) -> None:
    for _ in range(3):
        leftovers(kit)
    failed: list[str] = []

    def fail_once(n: int, op: str, key: str) -> None:
        if op == "delete_object" and not failed:
            failed.append(key)
            raise ConnectionResetError

    kit.s3.before = fail_once
    assert kit.store.sweep(later(5)) == 2
    assert kit.keys() == failed


# --- the bucket's edges ---------------------------------------------------------------------------


class Pages:
    """A listing that arrives in pages of two."""

    def __init__(self, keys: list[str]) -> None:
        self.all = keys
        self.asked = 0

    def list_objects_v2(self, *, Prefix: str, StartAfter: str, **_: Any) -> dict[str, Any]:  # noqa: N803
        self.asked += 1
        found = [k for k in self.all if k.startswith(Prefix) and k > StartAfter]
        entries = [{"Key": k, "LastModified": dt.datetime.now(dt.UTC)} for k in found[:2]]
        return {"Contents": entries, "IsTruncated": len(found) > 2}


def test_a_long_listing_is_read_to_its_end() -> None:
    client = Pages([f"alpha/{n}" for n in range(5)] + ["alpha-x/9"])
    assert [entry.name for entry in Bucket(client, "b", "alpha").list()] == list("01234")
    assert client.asked == 3


def test_a_listing_that_promises_more_and_gives_nothing_is_an_error() -> None:
    class Empty:
        def list_objects_v2(self, **_: Any) -> dict[str, Any]:
            return {"IsTruncated": True}

    with pytest.raises(StorageError):
        list(Bucket(Empty(), "b", "alpha").list())


# --- the desk -----------------------------------------------------------------------------------


def test_a_room_takes_so_many_and_lets_so_many_wait() -> None:
    desk, room = Desk(), Room("r", places=1, waiting=0)
    with desk.place(room, 1):
        with pytest.raises(Busy), desk.place(room, 1):
            pass
        with desk.place(Room("other", 1, 0), 1):
            pass
    with desk.place(room, 0):
        pass
    assert desk.idle()


def test_a_budget_ends() -> None:
    assert Budget(0).left() == 0
    assert 0 < Budget(5).left() <= 5
