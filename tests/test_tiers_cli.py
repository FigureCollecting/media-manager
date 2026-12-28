"""``python -m app.cli.tiers``: make the sizes of a list of photos (and their
masks), and count what is there. Every run here is on a sandbox: a SQLite
file and a directory of objects, synthetic pictures only."""

from __future__ import annotations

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
from app.models import Base, ImageMask, PublicObject, PublicTier, TierParent
from app.object_store import LocalObjectStore
from app.workers import tiers as maker
from app.workers.mask import encode_mask_png
from app.workers.mask_policy import ImageOrigin
from app.workers.mask_seed import register_public_object, seed_clean_image
from app.workers.tiers import mint_parent, tier_key
from PIL import Image
from sqlalchemy import create_engine, select
from sqlalchemy.exc import OperationalError, ProgrammingError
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
            gates.add(id(options["gate"]))
            threads.add(threading.get_ident())
            together.wait()
            return real(*args, **options)

        monkeypatch.setattr(cli, "mint_parent", _spy)
        path = box.list(*[box.photo(n) for n in range(3)])
        assert run("run", "--parents-file", path, "--apply", "--threads", "3")[0] == 0
        assert len(gates) == 1 and len(threads) == 3 and len(box.edges()) == 3

    def test_no_transaction_is_open_while_the_store_is_read_or_written(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """docs/SCHEMA-REVIEW.md rule 13: no bucket I/O inside a transaction."""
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
        photo = box.photo(1)
        path = box.list(photo)
        box.mask(photo, 1)
        open_at.clear()
        monkeypatch.setattr(cli, "_sessions", _spied)
        args = ("--parents-file", path, "--apply", "--with-masks", "--threads", "1")
        assert run("run", *args)[0] == 0
        assert open_at == [("get", False), *[("put", False)] * 3] * 2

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
        assert code == 0 and (end["errors"], end["photos_done"], end["photos_to_make"]) == (1, 5, 1)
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
        assert code == 0 and _end(lines)["errors"] == 6
        assert set(box.edges()) == set(photos[1::2])

    def test_a_commit_that_fails_leaves_the_photo_open(
        self, box: Box, run: Run, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        photo = box.photo(1)

        def _commit(self: Session) -> None:
            raise OperationalError("COMMIT", None, Exception("server closed the connection"))

        with monkeypatch.context() as patch:
            patch.setattr(Session, "commit", _commit)
            code, lines = run("run", "--parents-file", box.list(photo), "--apply")
        assert code == 0 and _end(lines)["errors"] == 1 and _end(lines)["photos_done"] == 0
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
        assert code == 0 and _end(lines)["failed"] == 1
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
