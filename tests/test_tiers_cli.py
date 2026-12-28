"""``python -m app.cli.tiers``: make the sizes of a list of photos (and their
masks), and count what is there. Every run here is on a sandbox: a SQLite
file and a directory of objects, synthetic pictures only."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import signal
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from app.cli import tiers as cli
from app.models import Base, ImageMask, ImageVersion, PublicObject, PublicTier, TierParent
from app.models import Image as ImageModel
from app.object_store import LocalObjectStore
from app.workers import tiers as maker
from app.workers.mask import encode_mask_png
from app.workers.mask_policy import ImageOrigin
from app.workers.mask_seed import register_public_object, seed_clean_image
from app.workers.tiers import mint_parent, tier_key
from botocore.exceptions import ClientError
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.exc import DBAPIError, OperationalError, ProgrammingError
from sqlalchemy.orm import Session


class Box:
    """A sandbox directory: ``masks.db`` and ``objects/``."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.engine = create_engine(f"sqlite:///{root / 'masks.db'}")
        Base.metadata.create_all(self.engine)
        self.store = LocalObjectStore(root / "objects")

    def db(self) -> Session:
        return Session(self.engine, expire_on_commit=False)

    def photo(self, n: int, width: int = 300, height: int = 200) -> str:
        arr = np.empty((height, width, 3), dtype=np.uint8)
        arr[..., 0] = np.linspace(0, 255, width, dtype=np.uint8)
        arr[..., 1] = np.linspace(0, 255, height, dtype=np.uint8)[:, None]
        arr[..., 2] = n * 9 % 256
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        with self.db() as db:
            sha = seed_clean_image(
                db,
                self.store,
                buf.getvalue(),
                origins=[ImageOrigin(url=f"https://a.example/{n}.png", source="amiami")],
                figure_id=f"f:{n}",
            ).sha256
            db.commit()
        return sha

    def mask(self, photo: str, n: int, status: str = "ok", version: str = "v1") -> str:
        """The mask ``n`` (its shape) of ``photo``, registered, in ``status``."""
        with self.db() as db:
            parent = db.get(PublicObject, photo)
            assert parent is not None
            alpha = np.zeros((parent.height, parent.width), dtype=np.uint8)
            alpha[10 : 60 + n, 20:90] = 255
            data = encode_mask_png(alpha)
            sha = hashlib.sha256(data).hexdigest()
            key = f"derived/{sha[:2]}/{sha}.png"
            self.store.put(key, data, "image/png")
            if db.get(PublicObject, sha) is None:
                register_public_object(
                    db,
                    sha256=sha,
                    kind="mask",
                    mime="image/png",
                    size=len(data),
                    width=parent.width,
                    height=parent.height,
                    storage_key=key,
                )
            db.add(
                ImageMask(
                    source_sha256=photo,
                    pipeline_version=version,
                    status=status,
                    mask_sha256=sha,
                    mask_storage_key=key,
                )
            )
            db.commit()
        return sha

    def edges(self) -> dict[str, list[int]]:
        with self.db() as db:
            rows = db.execute(select(PublicTier).order_by(PublicTier.long_edge_px)).scalars()
            found: dict[str, list[int]] = {}
            for row in rows:
                found.setdefault(row.parent_sha256, []).append(row.long_edge_px)
                assert hashlib.sha256(self.store.get(row.storage_key)).hexdigest() == row.sha256
            return found

    def ledger(self) -> dict[str, tuple[str, int]]:
        with self.db() as db:
            rows = db.execute(select(TierParent)).scalars()
            return {r.parent_sha256: (r.state, r.attempts) for r in rows}

    def everything(self) -> tuple[set[str], str]:
        return self.store.keys(), "\n".join(self.engine.raw_connection().iterdump())  # type: ignore[attr-defined]

    def list(self, *shas: str) -> str:
        path = self.root / "parents.txt"
        path.write_text("".join(f"{sha}\n" for sha in shas))
        return str(path)


@pytest.fixture()
def box(tmp_path: Path) -> Iterator[Box]:
    made = Box(tmp_path)
    yield made
    made.engine.dispose()


Lines = list[dict[str, Any]]
Run = Callable[..., tuple[int, Lines]]


@pytest.fixture()
def run(box: Box, capsys: pytest.CaptureFixture[str]) -> Run:
    def _run(command: str, *args: str) -> tuple[int, Lines]:
        capsys.readouterr()
        code = cli.main([command, *args, "--sandbox", str(box.root)])
        out = capsys.readouterr().out
        return code, [json.loads(line) for line in out.splitlines() if line.startswith("{")]

    return _run


def _end(lines: Lines) -> dict[str, Any]:
    (end,) = (x for x in lines if x["event"] == "job.end")
    return end


def _items(lines: Lines) -> set[tuple[str, str, str, str]]:
    return {
        (x["outcome"], x["kind"], x["sha256"], x["reason"])
        for x in lines
        if x["event"] == "app.item"
    }


def _sizes(box: Box, kind: str) -> dict[str, dict[str, int]]:
    """What the end line must say of ``kind``: counted here from the files."""
    by_name: dict[str, list[int]] = {}
    with box.db() as db:
        for row in db.execute(select(PublicTier).where(PublicTier.parent_kind == kind)).scalars():
            name = next(n for n in (128, 256, 512, 1024, 2048) if n >= row.long_edge_px)
            by_name.setdefault(str(name), []).append(len(box.store.get(row.storage_key)))
    return {
        name: {
            "count": len(sizes),
            "average_bytes": round(sum(sizes) / len(sizes)),
            "largest_bytes": max(sizes),
        }
        for name, sizes in by_name.items()
    }


# --------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------


class TestDryRun:
    def test_it_counts_and_writes_nothing(self, box: Box, run: Run) -> None:
        photos = [box.photo(n) for n in range(4)]
        mask = box.mask(photos[1], 1)
        with box.db() as db:
            mint_parent(db, box.store, photos[0])
            db.commit()
        before = box.everything()
        code, lines = run(
            "run", "--parents-file", box.list(*photos, "0" * 64, mask), "--with-masks"
        )
        end = _end(lines)
        assert code == 0 and end["applied"] is False
        assert (end["photos_to_make"], end["masks_to_make"]) == (3, 1)
        assert (end["photos_done"], end["masks_done"]) == (1, 0)
        assert end["unknown"] == 2  # an address nobody has, and a mask's, which is no photo
        assert _items(lines) == {
            ("unknown", "photo", "0" * 64, "not_a_registered_photo"),
            ("unknown", "photo", mask, "not_a_registered_photo"),
        }
        assert box.everything() == before

    def test_the_store_is_never_opened(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _never(*args: Any) -> None:
            raise AssertionError("the store was opened")

        monkeypatch.setattr(cli, "_media_store", _never)
        assert run("run", "--parents-file", box.list(box.photo(1)))[0] == 0


class TestApply:
    def test_every_listed_photo_gets_its_sizes_and_the_end_line_adds_them_up(
        self, box: Box, run: Run
    ) -> None:
        photos = [box.photo(1), box.photo(2, 850, 600), box.photo(3, 100, 90)]
        path = box.list(*photos, photos[0])  # twice on the list: once made
        code, lines = run("run", "--parents-file", path, "--apply")
        end = _end(lines)
        assert code == 0 and end["code"] == "ok"
        assert box.edges() == {
            photos[0]: [128, 256, 300],
            photos[1]: [128, 256, 512, 850],
            photos[2]: [100],
        }
        assert (end["photos_made"], end["photos_done"], end["photos_to_make"]) == (3, 3, 0)
        assert (end["sizes_made"], end["failed"], end["errors"]) == (8, 0, 0)
        assert json.loads(end["photo_sizes"]) == _sizes(box, "sanitized")
        assert {k: v["count"] for k, v in _sizes(box, "sanitized").items()} == {
            **{"128": 3, "256": 2, "512": 2, "1024": 1}
        }
        assert json.loads(end["mask_sizes"]) == {}
        assert end["why"] == "end of list"

        before = box.everything()
        code, lines = run("run", "--parents-file", path, "--apply")
        again = _end(lines)
        assert code == 0 and (again["photos_made"], again["photos_done"]) == (0, 3)
        assert again["photo_sizes"] == end["photo_sizes"]
        assert box.everything() == before

    def test_with_masks_makes_each_photos_published_masks_and_no_other(
        self, box: Box, run: Run
    ) -> None:
        photos = [box.photo(n) for n in range(3)]
        published = box.mask(photos[0], 1)
        box.mask(photos[1], 1)  # the same mask, of another photo
        withdrawn = box.mask(photos[1], 2, status="withdrawn", version="v2")
        held = box.mask(photos[2], 3, status="held")
        unlisted = box.mask(box.photo(9), 4)
        path = box.list(*photos)
        assert run("run", "--parents-file", path, "--apply")[0] == 0
        assert set(box.edges()) == set(photos)
        code, lines = run("run", "--parents-file", path, "--apply", "--with-masks")
        end = _end(lines)
        assert code == 0 and set(box.edges()) == {*photos, published}
        assert not {withdrawn, held, unlisted} & set(box.edges())
        assert (end["masks_made"], end["masks_done"], end["photos_made"]) == (1, 1, 0)
        assert json.loads(end["mask_sizes"]) == _sizes(box, "mask")

    def test_max_edge_makes_the_small_sizes_first_and_a_later_run_the_rest(
        self, box: Box, run: Run
    ) -> None:
        photo = box.photo(1, 850, 600)
        path = box.list(photo)
        _code, lines = run("run", "--parents-file", path, "--apply", "--max-edge", "512")
        assert box.edges() == {photo: [128, 256, 512]}
        assert set(json.loads(_end(lines)["photo_sizes"])) == {"128", "256", "512"}
        _code, lines = run("run", "--parents-file", path)
        assert _end(lines)["photos_to_make"] == 1
        _code, lines = run("run", "--parents-file", path, "--apply")
        assert box.edges() == {photo: [128, 256, 512, 850]}
        assert _end(lines)["sizes_made"] == 1

    def test_limit_stops_after_that_many_and_the_next_run_goes_on(self, box: Box, run: Run) -> None:
        photos = [box.photo(n) for n in range(5)]
        path = box.list(*photos)
        code, lines = run("run", "--parents-file", path, "--apply", "--limit", "2")
        end = _end(lines)
        assert code == 0 and len(box.edges()) == 2 and end["why"] == "limit"
        assert (end["photos_made"], end["photos_to_make"]) == (2, 3)
        assert set(box.edges()) == set(photos[:2])  # in the list's order
        run("run", "--parents-file", path, "--apply", "--limit", "2")
        code, lines = run("run", "--parents-file", path, "--apply", "--limit", "2")
        assert _end(lines)["why"] == "end of list" and set(box.edges()) == set(photos)

    def test_a_spent_budget_starts_nothing_new_and_is_no_error(self, box: Box, run: Run) -> None:
        photos = [box.photo(n) for n in range(3)]
        code, lines = run(
            "run", "--parents-file", box.list(*photos), "--apply", "--budget-seconds", "0.000001"
        )
        end = _end(lines)
        assert code == 0 and end["why"] == "budget"
        assert end["photos_to_make"] == 3 and box.edges() == {}

    def test_the_memory_arenas_are_bounded_before_the_first_picture(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without it six threads and a few giant parents pass 2 GB (measured)."""
        order: list[Any] = []
        real = maker.mint_parent

        class _Libc:
            @staticmethod
            def mallopt(what: int, value: int) -> int:
                order.append((what, value))
                return 1

        def _spy(*args: Any, **options: Any) -> Any:
            order.append("made")
            return real(*args, **options)

        monkeypatch.setattr(cli.ctypes, "CDLL", lambda name: _Libc)
        monkeypatch.setattr(cli, "mint_parent", _spy)
        path = box.list(box.photo(1))
        assert run("run", "--parents-file", path, "--apply")[0] == 0
        assert order == [(-8, 2), "made"]  # M_ARENA_MAX

    def test_a_system_without_that_call_runs_all_the_same(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cli.ctypes, "CDLL", lambda name: object())
        assert run("run", "--parents-file", box.list(box.photo(1)), "--apply")[0] == 0

    def test_all_threads_share_one_gate(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        gates, threads = set(), set()
        together = threading.Barrier(3, timeout=20)
        real = maker.mint_parent

        def _spy(*args: Any, **options: Any) -> Any:
            gates.add(id(options["gate"].shared))
            threads.add(threading.get_ident())
            together.wait()
            return real(*args, **options)

        monkeypatch.setattr(cli, "mint_parent", _spy)
        path = box.list(*[box.photo(n) for n in range(3)])
        assert run("run", "--parents-file", path, "--apply", "--threads", "3")[0] == 0
        assert len(gates) == 1 and len(threads) == 3 and len(box.edges()) == 3

    def test_no_transaction_is_open_while_the_store_is_used_or_a_picture_decoded(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """docs/SCHEMA-REVIEW.md rule 13: no bucket I/O inside a transaction;
        nor the wait for the gate and the decoding, which may take as long."""
        sessions: list[Session] = []
        real = cli._sessions

        def _spied(args: Any) -> Callable[[], Session]:
            make = real(args)

            def _make() -> Session:
                sessions.append(make())
                return sessions[-1]

            return _make

        open_at: list[tuple[str, bool]] = []
        for verb in ("get", "put"):
            call = getattr(LocalObjectStore, verb)

            def _io(self: Any, *args: Any, _verb: str = verb, _call: Any = call) -> Any:
                open_at.append((_verb, any(db.in_transaction() for db in sessions)))
                return _call(self, *args)

            monkeypatch.setattr(LocalObjectStore, verb, _io)
        decode, hold = maker._decode, maker.DecodedBytes.hold

        def _decode(image: Any) -> None:
            open_at.append(("decode", any(db.in_transaction() for db in sessions)))
            decode(image)

        def _hold(self: Any, size: int) -> Any:
            open_at.append(("wait", any(db.in_transaction() for db in sessions)))
            return hold(self, size)

        monkeypatch.setattr(maker, "_decode", _decode)
        monkeypatch.setattr(maker.DecodedBytes, "hold", _hold)
        photo = box.photo(1)
        path = box.list(photo)
        box.mask(photo, 1)
        open_at.clear()
        monkeypatch.setattr(cli, "_sessions", _spied)
        args = ("--parents-file", path, "--apply", "--with-masks", "--threads", "1")
        assert run("run", *args)[0] == 0
        steps = ("get", "wait", "decode", "put", "put", "put")
        assert open_at == [(step, False) for step in steps] * 2  # the photo, then its mask

    def test_a_mask_shared_by_photos_of_two_pages_is_made_and_counted_once(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cli, "PAGE", 1)
        a, b = box.photo(1, 200, 150), box.photo(2, 200, 150)
        assert box.mask(a, 1) == box.mask(b, 1)
        for apply in ([], ["--apply"], ["--apply"]):
            end = _end(run("run", "--parents-file", box.list(a, b), "--with-masks", *apply)[1])
            assert end["masks_to_make"] + end["masks_done"] == 1
        assert json.loads(end["mask_sizes"])["256"]["count"] == 1

    def test_a_first_phase_counts_only_its_own_sizes(self, box: Box, run: Run) -> None:
        path = box.list(box.photo(1, 1100, 700))
        run("run", "--parents-file", path, "--apply")
        end = _end(run("run", "--parents-file", path, "--max-edge", "512")[1])
        assert list(json.loads(end["photo_sizes"])) == ["128", "256", "512"]
        assert end["photos_done"] == 1

    def test_the_masks_of_two_mask_versions_are_made_and_an_unlisted_photos_is_not(
        self, box: Box, run: Run
    ) -> None:
        a, b = box.photo(1, 200, 150), box.photo(2, 200, 150)
        box.mask(b, 2)
        first, second = box.mask(a, 3, version="v1"), box.mask(a, 4, version="v2")
        run("run", "--parents-file", box.list(a), "--with-masks", "--apply")
        assert set(box.edges()) == {a, first, second}

    @pytest.mark.parametrize("row", [ImageModel, ImageVersion])
    def test_a_photo_that_was_taken_down_gets_no_sizes_nor_do_its_masks(
        self, box: Box, run: Run, row: type
    ) -> None:
        photos = [box.photo(n) for n in range(3)]
        own, shared = box.mask(photos[0], 1), box.mask(photos[0], 2, version="v2")
        assert box.mask(photos[2], 2) == shared  # a live photo's mask too
        with box.db() as db:
            copy = db.get(PublicObject, photos[0])
            assert copy is not None
            version = db.get(ImageVersion, copy.image_version_id)
            assert version is not None
            gone = version if row is ImageVersion else db.get(ImageModel, version.image_id)
            assert gone is not None
            gone.deleted_at = dt.datetime.now(dt.UTC)
            db.commit()
        path = box.list(*photos)
        for apply in ([], ["--apply"], ["--apply"]):
            code, lines = run("run", "--parents-file", path, "--with-masks", *apply)
            end = _end(lines)
            assert code == 0 and end["withheld"] == 1
            assert end["photos_to_make"] + end["photos_done"] == 2
            assert end["masks_to_make"] + end["masks_done"] == 1
            assert _items(lines) == {("withheld", "photo", photos[0], "not_live")}
        assert set(box.edges()) == {*photos[1:], shared} and own not in box.ledger()

    def test_a_photo_taken_down_after_its_sizes_were_made_stays_counted(
        self, box: Box, run: Run
    ) -> None:
        """Its sizes are stored and cost what they cost; a new mask of it is not made."""
        photo = box.photo(1)
        path = box.list(photo)
        run("run", "--parents-file", path, "--apply")
        box.mask(photo, 1)
        with box.db() as db:
            for image in db.execute(select(ImageModel)).scalars():
                image.deleted_at = dt.datetime.now(dt.UTC)
            db.commit()
        end = _end(run("run", "--parents-file", path, "--apply", "--with-masks")[1])
        assert (end["photos_done"], end["masks_made"], end["withheld"]) == (1, 0, 0)

    def test_a_list_longer_than_a_page_is_done_whole(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(cli, "PAGE", 2)
        photos = [box.photo(n) for n in range(5)]
        mask = box.mask(photos[0], 1)
        box.mask(photos[4], 1)  # the first page's mask again, on the last page
        code, lines = run("run", "--parents-file", box.list(*photos), "--apply", "--with-masks")
        assert code == 0 and set(box.edges()) == {*photos, mask}
        assert _end(lines)["masks_made"] == 1


class TestStoppedInTheMiddle:
    #: Runs the program and kills its process, no clean-up, at the 5th write to the store.
    KILLED = """
import os, signal, sys
from app.object_store import LocalObjectStore
from app.cli import tiers
real, count = LocalObjectStore.put, 0
def put(self, key, data, content_type):
    global count
    count += 1
    if count == 5:
        os.kill(os.getpid(), signal.SIGKILL)
    real(self, key, data, content_type)
LocalObjectStore.put = put
tiers.main(sys.argv[1:])
"""

    def test_a_killed_run_goes_on_from_the_ledger_and_makes_nothing_twice(
        self, box: Box, run: Run
    ) -> None:
        photos = [box.photo(n) for n in range(4)]  # three sizes each: killed in the second
        path = box.list(*photos)
        killed = subprocess.run(
            [sys.executable, "-c", self.KILLED, "run", "--parents-file", path, "--apply"]
            + ["--threads", "1", "--sandbox", str(box.root)],
            capture_output=True,
            timeout=100,
        )
        assert killed.returncode == -signal.SIGKILL, killed.stderr[-2000:]
        assert box.ledger() == {photos[0]: ("done", 1)}
        first = box.root / "objects"
        written = {
            key: (first / key).stat().st_mtime_ns
            for key in (tier_key(r) for r in self._shas(box, photos[0]))
        }
        code, lines = run("run", "--parents-file", path, "--apply")
        end = _end(lines)
        assert code == 0 and (end["photos_made"], end["photos_done"]) == (3, 4)
        assert box.ledger() == {photo: ("done", 1) for photo in photos}
        assert box.edges() == {photo: [128, 256, 300] for photo in photos}
        assert written == {key: (first / key).stat().st_mtime_ns for key in written}
        stored = {key for key in box.store.keys() if key.startswith("tiers/")}  # noqa: SIM118
        assert stored == {tier_key(sha) for photo in photos for sha in self._shas(box, photo)}

    @staticmethod
    def _shas(box: Box, photo: str) -> list[str]:
        with box.db() as db:
            return list(
                db.execute(select(PublicTier.sha256).where(PublicTier.parent_sha256 == photo))
                .scalars()
                .all()
            )


class TestFaults:
    def _break(
        self, monkeypatch: pytest.MonkeyPatch, box: Box, broken: set[str], exc: Exception
    ) -> None:
        """Reading any photo of ``broken`` raises ``exc``."""
        with box.db() as db:
            keys = {db.get(PublicObject, sha).storage_key for sha in broken}  # type: ignore[union-attr]
        real = LocalObjectStore.get

        def get(self: LocalObjectStore, key: str) -> bytes:
            if key in keys:
                raise exc
            return real(self, key)

        monkeypatch.setattr(LocalObjectStore, "get", get)

    def test_a_store_error_leaves_that_photo_open_and_the_rest_done(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        photos = [box.photo(n) for n in range(6)]
        path = box.list(*photos)
        with monkeypatch.context() as patch:
            self._break(patch, box, {photos[2]}, ConnectionError("s3://bucket/key"))
            code, lines = run("run", "--parents-file", path, "--apply")
        end = _end(lines)
        assert code == 3 and end["code"] == "error" and end["why"] == "end of list"
        assert (end["errors"], end["photos_done"], end["photos_to_make"]) == (1, 5, 1)
        assert _items(lines) == {("error", "photo", photos[2], "ConnectionError")}
        assert "s3://" not in json.dumps(lines)
        assert photos[2] not in box.ledger()
        assert run("run", "--parents-file", path, "--apply")[0] == 0
        assert set(box.edges()) == set(photos)

    def test_several_store_errors_in_a_row_stop_the_run(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        photos = [box.photo(n) for n in range(9)]
        self._break(monkeypatch, box, set(photos[1:]), TimeoutError())
        code, lines = run("run", "--parents-file", box.list(*photos), "--apply", "--threads", "1")
        end = _end(lines)
        assert code == cli.EXIT_STOPPED == 3 and end["code"] == "error"
        assert end["why"] == "errors in a row" and end["errors"] == cli.ERRORS_IN_A_ROW == 5
        assert set(box.ledger()) == {photos[0]}

    def test_errors_with_successes_between_them_do_not_stop_it(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        photos = [box.photo(n) for n in range(12)]
        self._break(monkeypatch, box, set(photos[::2]), TimeoutError())
        code, lines = run("run", "--parents-file", box.list(*photos), "--apply", "--threads", "1")
        assert (code, _end(lines)["why"], _end(lines)["errors"]) == (3, "end of list", 6)
        assert set(box.edges()) == set(photos[1::2])

    @pytest.mark.parametrize("how", ["missing in the bucket", "missing file", "other bytes"])
    def test_broken_objects_at_the_front_do_not_keep_the_rest_from_being_made(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch, how: str
    ) -> None:
        photos = [box.photo(n) for n in range(9)]
        broken = set(photos[:7])
        if how == "missing in the bucket":
            gone = ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
            self._break(monkeypatch, box, broken, gone)
        for sha in broken if how != "missing in the bucket" else ():
            with box.db() as db:
                key = db.get(PublicObject, sha).storage_key  # type: ignore[union-attr]
            if how == "missing file":
                (box.root / "objects" / key).unlink()
            else:
                box.store.put(key, b"other bytes", "image/jpeg")
        code, lines = run("run", "--parents-file", box.list(*photos), "--apply", "--threads", "1")
        assert (code, _end(lines)["why"], _end(lines)["errors"]) == (3, "end of list", 7)
        assert set(box.edges()) == set(photos[7:])

    def test_a_missing_object_neither_adds_to_a_row_of_errors_nor_ends_it(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        photos = [box.photo(n) for n in range(8)]
        self._break(monkeypatch, box, set(photos), TimeoutError())
        self._break(monkeypatch, box, {photos[2]}, FileNotFoundError())
        code, lines = run("run", "--parents-file", box.list(*photos), "--apply", "--threads", "1")
        assert (code, _end(lines)["why"], _end(lines)["errors"]) == (3, "errors in a row", 6)

    def test_photos_that_failed_before_are_made_last(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """More broken photos at the front than a run bears: the next run
        makes the good ones first."""
        monkeypatch.setattr(cli, "MAX_FAILED", 2)
        monkeypatch.setattr(cli, "PAGE", 3)
        photos = [box.photo(n) for n in range(8)]
        real = maker.mint_photo_tiers

        def _bug(parent: bytes, **options: Any) -> Any:
            if hashlib.sha256(parent).hexdigest() in photos[:3]:
                raise ZeroDivisionError
            return real(parent, **options)

        monkeypatch.setattr(maker, "mint_photo_tiers", _bug)
        args = ("run", "--parents-file", box.list(*photos), "--apply", "--threads", "1")
        code, lines = run(*args)
        assert (code, _end(lines)["why"], box.edges()) == (1, "failures", {})
        assert run(*args)[0] == 1
        assert set(box.edges()) == set(photos[3:])

    def test_a_limit_that_ends_with_the_list_is_the_lists_end(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """--limit 2 on two photos: an error is not hidden behind the limit."""
        photos = [box.photo(n) for n in range(2)]
        self._break(monkeypatch, box, {photos[0]}, TimeoutError())
        path = box.list(*photos)
        code, lines = run("run", "--parents-file", path, "--apply", "--limit", "2")
        assert (code, _end(lines)["why"]) == (3, "end of list")

    @pytest.mark.parametrize("verb", ["get", "put"])
    @pytest.mark.parametrize(
        ("bucket_code", "expected"),
        [("AccessDenied", (2, "configuration", 1)), ("NoSuchBucket", (2, "configuration", 1))]
        + [("InvalidAccessKeyId", (2, "configuration", 1)), ("SlowDown", (3, "errors in a row", 5))]
        + [("NoSuchKey", (3, "end of list", 8))],
    )
    def test_what_the_bucket_refuses(
        self,
        box: Box,
        run: Run,
        monkeypatch: pytest.MonkeyPatch,
        bucket_code: str,
        expected: tuple[int, str, int],
        verb: str,
    ) -> None:
        photos = [box.photo(n, 200, 150) for n in range(8)]

        def refuses(self: Any, *args: Any) -> Any:
            raise ClientError({"Error": {"Code": bucket_code}}, "Object")

        monkeypatch.setattr(LocalObjectStore, verb, refuses)
        code, lines = run("run", "--parents-file", box.list(*photos), "--apply", "--threads", "1")
        assert (code, _end(lines)["why"], _end(lines)["errors"]) == expected
        assert {reason for _o, _k, _s, reason in _items(lines)} == {bucket_code}
        assert box.ledger() == {}

    def test_a_fault_after_the_limit_outranks_it(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The last photo of a limit meets a missing right: exit 2, not 0."""
        limit_seen = threading.Event()
        real_next = cli._Run.next

        def following(self: Any) -> Any:
            got = real_next(self)
            if got is None:
                limit_seen.set()
            return got

        def refuses(self: Any, key: str) -> bytes:
            assert limit_seen.wait(20)  # the other thread has met the limit
            raise ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")

        path = box.list(*[box.photo(n, 200, 150) for n in range(4)])
        monkeypatch.setattr(cli._Run, "next", following)
        monkeypatch.setattr(LocalObjectStore, "get", refuses)
        args = ("--apply", "--threads", "2", "--limit", "1")
        code, lines = run("run", "--parents-file", path, *args)
        assert (code, _end(lines)["why"]) == (2, "configuration")

    def test_a_commit_that_fails_leaves_the_photo_open(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        photo = box.photo(1)

        def _commit(self: Session) -> None:
            raise OperationalError("COMMIT", None, Exception("server closed the connection"))

        with monkeypatch.context() as patch:
            patch.setattr(Session, "commit", _commit)
            code, lines = run("run", "--parents-file", box.list(photo), "--apply")
        assert code == 3 and _end(lines)["errors"] == 1 and _end(lines)["photos_done"] == 0
        assert box.ledger() == {} and box.edges() == {}

    def test_a_right_the_role_lacks_stops_it_at_once_as_a_configuration_fault(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _denied(*args: Any, **options: Any) -> None:
            raise ProgrammingError("INSERT", None, Exception("permission denied"))

        monkeypatch.setattr(cli, "mint_parent", _denied)
        photos = [box.photo(n) for n in range(4)]
        code, lines = run("run", "--parents-file", box.list(*photos), "--apply", "--threads", "1")
        assert code == cli.EXIT_CONFIG == 2
        assert _end(lines)["why"] == "configuration" and _end(lines)["errors"] == 1

    def test_a_database_that_does_not_answer_while_the_list_is_read_stops_it(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        photo = box.photo(1)
        asked: list[int] = []

        def _down(*args: Any) -> None:
            asked.append(1)
            raise OperationalError("SELECT", None, Exception("could not connect"))

        monkeypatch.setattr(cli, "_page", _down)
        for extra in ([], ["--apply"]):
            asked.clear()
            code, lines = run("run", "--parents-file", box.list(photo), *extra)
            assert code == 3 and _end(lines)["why"] == "errors in a row"
            assert len(asked) == 5

    def test_refused_photos_are_counted_by_reason_and_listed_on_every_run(
        self, box: Box, run: Run
    ) -> None:
        photos = [box.photo(n) for n in range(3)]
        with box.db() as db:
            wrong = db.get(PublicObject, photos[1])
            assert wrong is not None
            wrong.width += 1  # its row and its pixels disagree
            db.commit()
        path = box.list(*photos)
        for _ in range(2):
            code, lines = run("run", "--parents-file", path, "--apply")
            end = _end(lines)
            assert code == 0 and end["refused"] == 1 and end["photos_done"] == 2
            assert json.loads(end["refused_reasons"]) == {"parent_size_mismatch": 1}
            assert _items(lines) == {("refused", "photo", photos[1], "parent_size_mismatch")}
            assert end["photos_to_make"] == 0
        counted = _end(run("run", "--parents-file", path)[1])
        assert (counted["photos_to_make"], counted["refused"]) == (0, 1)
        assert box.ledger()[photos[1]] == ("refused", 1)

    def test_a_failed_photo_is_listed_and_tried_again_by_the_next_run(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        photo = box.photo(1)

        def _bug(*args: Any, **options: Any) -> None:
            raise ZeroDivisionError

        with monkeypatch.context() as patch:
            patch.setattr(maker, "mint_photo_tiers", _bug)
            code, lines = run("run", "--parents-file", box.list(photo), "--apply")
        assert (code, _end(lines)["why"], _end(lines)["failed"]) == (1, "end of list", 1)
        assert _end(lines)["photos_to_make"] == 1  # still open
        assert _items(lines) == {("failed", "photo", photo, "ZeroDivisionError")}
        assert run("run", "--parents-file", box.list(photo), "--apply")[0] == 0
        assert box.ledger() == {photo: ("done", 2)}

    def test_more_failures_than_a_few_stop_it(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _bug(*args: Any, **options: Any) -> None:
            raise ZeroDivisionError

        monkeypatch.setattr(maker, "mint_photo_tiers", _bug)
        monkeypatch.setattr(cli, "MAX_FAILED", 2)
        photos = [box.photo(n) for n in range(6)]
        code, lines = run("run", "--parents-file", box.list(*photos), "--apply", "--threads", "1")
        assert code == cli.EXIT_BREAKER == 1
        assert _end(lines)["failed"] == 3 and _end(lines)["why"] == "failures"

    def test_a_published_mask_with_no_registered_object_is_listed_as_unknown(
        self, box: Box, run: Run
    ) -> None:
        photo = box.photo(1)
        with box.db() as db:
            db.add(
                ImageMask(
                    source_sha256=photo, pipeline_version="v1", status="ok", mask_sha256="7" * 64
                )
            )
            db.commit()
        code, lines = run("run", "--parents-file", box.list(photo), "--with-masks")
        assert code == 0 and _end(lines)["unknown"] == 1
        assert _items(lines) == {("unknown", "mask", "7" * 64, "not_a_registered_mask")}

    @pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
    def test_a_thread_that_dies_is_no_ordinary_end(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _dies(*args: Any) -> None:
            raise RuntimeError

        monkeypatch.setattr(cli._Run, "make", _dies)
        code, lines = run("run", "--parents-file", box.list(box.photo(1)), "--apply")
        assert code == 1 and _end(lines)["why"] == "program:RuntimeError"


class TestArguments:
    @pytest.mark.parametrize(
        "text",
        ["{sha}\nnot a sha\n", "{sha}\n\n{sha}\n", "{upper}\n", "{sha} \n", "{sha},{sha}\n"]
        + ["", "\n", "{sha}0\n", "\ufeff{sha}\n", "\udcff\n"],
    )
    def test_a_bad_line_is_exit_2_and_nothing_is_done(self, box: Box, run: Run, text: str) -> None:
        sha = box.photo(1)
        path = box.root / "list"
        path.write_text(text.format(sha=sha, upper=sha.upper()), errors="surrogateescape")
        before = box.everything()
        code, lines = run("run", "--parents-file", str(path), "--apply")
        assert code == cli.EXIT_USAGE == 2 and _end(lines)["code"] == "error"
        assert box.everything() == before

    @pytest.mark.parametrize("ending", ["\n", "", "\r\n"])
    def test_the_last_line_may_end_or_not(self, box: Box, run: Run, ending: str) -> None:
        path = box.root / "list"
        path.write_bytes((box.photo(1) + ending).encode())
        assert run("run", "--parents-file", str(path), "--apply")[0] == 0
        assert len(box.edges()) == 1

    @pytest.mark.parametrize(
        "extra",
        [["--limit", "0"], ["--threads", "0"], ["--threads", "17"], ["--budget-seconds", "0"]]
        + [["--budget-seconds", "nan"], ["--parents-file", "/nonexistent/list"]],
    )
    def test_an_argument_out_of_range_is_exit_2(self, box: Box, run: Run, extra: list[str]) -> None:
        path = box.list(box.photo(1))
        assert run("run", "--parents-file", path, "--apply", *extra)[0] == 2
        assert box.edges() == {}

    def test_a_size_that_is_no_phase_is_refused_by_the_parser(self, box: Box, run: Run) -> None:
        with pytest.raises(SystemExit) as stopped:
            run("run", "--parents-file", box.list(box.photo(1)), "--max-edge", "1024")
        assert stopped.value.code == 2

    def test_a_sandbox_that_is_not_there_is_exit_2_and_not_made(self, tmp_path: Path) -> None:
        for args in (["status"], ["run", "--parents-file", "x"]):
            assert cli.main([*args, "--sandbox", str(tmp_path / "typo")]) == 2
        assert not (tmp_path / "typo").exists()

    def test_media_dir_holds_the_objects_elsewhere(
        self, box: Box, run: Run, tmp_path: Path
    ) -> None:
        photo = box.photo(1)
        (box.root / "objects").rename(tmp_path / "elsewhere")
        args = ["run", "--parents-file", box.list(photo), "--apply"]
        assert run(*args, "--media-dir", str(tmp_path / "elsewhere"))[0] == 0
        assert len(list((tmp_path / "elsewhere" / "tiers").rglob("*.webp"))) == 3
        assert not (box.root / "objects").exists()


def test_without_a_sandbox_it_is_the_configured_database_and_bucket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.db
    import app.s3
    from app.config import get_settings

    asked: list[dict[str, Any]] = []
    monkeypatch.setattr(app.s3, "s3_client", lambda **options: asked.append(options) or "client")
    args = cli._parser().parse_args(["run", "--parents-file", "x"])
    assert cli._sessions(args) is app.db.SessionLocal
    store = cli._media_store(args, 12)
    assert asked == [{"max_pool_connections": 12, **cli.BUCKET_CONFIG}]
    assert (store._client, store._bucket) == ("client", get_settings().s3_bucket)  # type: ignore[attr-defined]


# --------------------------------------------------------------------------
# status
# --------------------------------------------------------------------------


class TestStatus:
    def test_it_gives_the_whole_ledgers_numbers(self, box: Box, run: Run) -> None:
        photos = [box.photo(n) for n in range(4)] + [box.photo(9, 850, 600)]
        box.mask(photos[0], 1)
        with box.db() as db:
            wrong = db.get(PublicObject, photos[3])
            assert wrong is not None
            wrong.width += 1
            db.commit()
        run("run", "--parents-file", box.list(*photos), "--apply", "--with-masks")
        with box.db() as db:
            row = db.get(TierParent, (photos[2], maker.TIER_PIPELINE_VERSION))
            assert row is not None
            row.state, row.reason = "failed", "MemoryError"
            db.commit()
        code, lines = run("status")
        end = _end(lines)
        assert code == 0
        assert (end["photos_done"], end["masks_done"]) == (3, 1)
        assert (end["refused"], end["failed"]) == (1, 1)
        assert json.loads(end["refused_reasons"]) == {"parent_size_mismatch": 1}
        assert json.loads(end["photo_sizes"]) == _sizes(box, "sanitized")
        assert json.loads(end["mask_sizes"]) == _sizes(box, "mask")

    @pytest.mark.parametrize(
        ("fault", "expected", "why"),
        [
            (ProgrammingError, 2, "a right or a table is missing"),
            (OperationalError, 3, "the database does not answer"),
        ],
    )
    def test_what_the_database_refuses_is_said_in_words(
        self,
        run: Run,
        monkeypatch: pytest.MonkeyPatch,
        fault: type[DBAPIError],
        expected: int,
        why: str,
    ) -> None:
        def _refuses(*args: Any) -> None:
            raise fault("SELECT secret_column", None, PermissionError("host db.example"))

        monkeypatch.setattr(cli, "ledger_numbers", _refuses)
        code, lines = run("status")
        end = _end(lines)
        assert (code, end["code"], end["why"]) == (expected, "error", why)
        assert end["reason"] == "PermissionError"
        for kept_out in ("Traceback", "secret_column", "db.example"):
            assert kept_out not in json.dumps(lines)

    def test_an_empty_ledger_is_all_zero(self, run: Run) -> None:
        code, lines = run("status")
        end = _end(lines)
        assert code == 0 and end["photos_done"] == end["masks_done"] == end["refused"] == 0
        assert json.loads(end["photo_sizes"]) == {}


def test_the_numbers_of_a_run_and_of_the_status_agree(box: Box, run: Run) -> None:
    path = box.list(*[box.photo(n, 200 + 90 * n, 150) for n in range(6)])
    made = _end(run("run", "--parents-file", path, "--apply")[1])
    status = _end(run("status")[1])
    same = ("photos_done", "masks_done", "refused", "failed", "photo_sizes", "mask_sizes")
    assert {k: made[k] for k in same} == {k: status[k] for k in same}
    assert Counter(x for edges in box.edges().values() for x in edges)[128] == 6
