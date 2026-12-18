"""SHOW-404 on a real postgres:17: what ``masks reevaluate`` does to the
database while it judges. It runs for an hour or more, twice a day: a
migration's ALTER must get its lock during it, and one dropped connection
must cost at most the row it was judging. docker is required (skipped
without it), as for the migration chain."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import pytest
from app.config import get_settings
from app.models import ImageMask
from app.publication import mask_row_refusal
from app.workers import mask_job
from app.workers.mask_job import reevaluate_masks
from app.workers.withdrawal_limit import WithdrawalLimit
from sqlalchemy import Engine, create_engine, event, select, text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from spine_fakes import sha
from test_migration_chain_replay import (  # noqa: F401  (fixtures)
    _run_alembic,
    empty_database_url,
    pg_admin_url,
    pytestmark,
)
from test_reevaluate_then_replay import ITEM, PIC, ParityFixture

APP = "reevaluate-under-test"


@pytest.fixture(autouse=True)
def _configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps({"gkloot": ["www.gkloot.com"]}))
    monkeypatch.setenv("MASK_STORE_REVOKED", "[]")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture()
def engines(empty_database_url: str) -> Iterator[tuple[Engine, Engine]]:  # noqa: F811
    """(the engine reevaluate runs on, another session's: autocommit)."""
    up = _run_alembic("upgrade", "head", database_url=empty_database_url)
    assert up.returncode == 0, up.stdout + up.stderr
    run = create_engine(empty_database_url, connect_args={"application_name": APP})
    other = create_engine(empty_database_url, isolation_level="AUTOCOMMIT")
    yield run, other
    run.dispose()
    other.dispose()


def _seed(engine: Engine, n_ok: int, n_refused: int = 0) -> None:
    with Session(engine, expire_on_commit=False) as db:
        f = ParityFixture(db)
        for i in range(n_refused):
            f.mask(f"r{i}", f.copy(f"r{i}", gallery=((PIC + f"r{i}", "mfc"),)))
        for i in range(n_ok):
            f.mask(f"k{i}", f.copy(f"k{i}", gallery=((ITEM + f"k{i}", "mfc"),)))
        db.commit()


def test_a_migration_gets_its_locks_while_the_run_judges(
    engines: tuple[Engine, Engine], monkeypatch: pytest.MonkeyPatch
) -> None:
    """500 rows at 3 ms or more a query: over 9 s of judging, longer than the
    migrate Job's lock_timeout (5 s), so one transaction over the whole run
    makes the ALTER fail. At 100 rows a transaction it waits about 2 s."""
    run, other = engines
    _seed(run, 500)
    judging, done = threading.Event(), threading.Event()
    altered: list[str] = []
    failed: list[Exception] = []

    @event.listens_for(run, "before_cursor_execute")
    def slow(*_: Any) -> None:
        time.sleep(0.003)

    def judged(*args: Any, **kwargs: Any) -> str | None:
        judging.set()
        return mask_row_refusal(*args, **kwargs)

    def migrate() -> None:
        try:
            assert judging.wait(30)
            with other.connect() as conn:
                conn.execute(text("SET lock_timeout = '5s'"))
                for table in ("image_masks", "figure_galleries", "images"):
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN show404_probe int"))
                    if not done.is_set():
                        altered.append(table)
        except Exception as exc:  # noqa: BLE001 -- shown by the assertion below
            failed.append(exc)

    monkeypatch.setattr(mask_job, "mask_row_refusal", judged)
    migration = threading.Thread(target=migrate, daemon=True)
    migration.start()
    with Session(run, expire_on_commit=False) as db:
        report = reevaluate_masks(db, dry_run=True, limit=WithdrawalLimit())
        done.set()
    migration.join(30)
    assert failed == []
    assert altered == ["image_masks", "figure_galleries", "images"]
    assert (report["unchanged"], report["errors"], report["stopped"]) == (500, [], None)


def _terminate(other: Engine) -> None:
    """Kill the run's backend and wait until it is gone."""
    gone = text("SELECT count(*) FROM pg_stat_activity WHERE application_name = :app")
    with other.connect() as conn:
        conn.execute(
            text(
                "SELECT pg_terminate_backend(pid) FROM pg_stat_activity"
                " WHERE application_name = :app"
            ),
            {"app": APP},
        )
        deadline = time.monotonic() + 10
        while conn.execute(gone, {"app": APP}).scalar_one():
            assert time.monotonic() < deadline
            time.sleep(0.01)


def _kill_after(monkeypatch: pytest.MonkeyPatch, judgment: int, kill: Callable[[], None]) -> None:
    calls = 0

    def judged(*args: Any, **kwargs: Any) -> str | None:
        nonlocal calls
        calls += 1
        refusal = mask_row_refusal(*args, **kwargs)
        if calls == judgment:
            kill()
        return refusal

    monkeypatch.setattr(mask_job, "mask_row_refusal", judged)


def test_a_backend_killed_between_any_two_judgments_costs_at_most_one_row(
    engines: tuple[Engine, Engine], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pages of 4 and transactions of 3 over 12 rows, the backend killed
    after each judgment in turn: before a judgment, before the rollback that
    starts a transaction, and before a page is read. The run goes on to the
    end and the row it was judging is counted; a page is read again, so it
    costs none."""
    run, other = engines
    _seed(run, 11, n_refused=1)
    monkeypatch.setattr(mask_job, "JUDGED_PER_TRANSACTION", 3)
    for judgment in range(1, 13):
        _kill_after(monkeypatch, judgment, lambda: _terminate(other))
        with Session(run, expire_on_commit=False) as db:
            report = reevaluate_masks(db, dry_run=True, batch_size=4, limit=WithdrawalLimit())
        page_read = judgment % 4 == 0  # the next statement reads a page (or finds no more)
        lost = len(report["errors"])
        assert lost == (0 if page_read else 1), judgment
        assert report["withdrawal_reasons"] == {"user_photo": 1}, judgment
        assert report["unchanged"] == 11 - lost, judgment


def test_a_backend_killed_while_writing_leaves_the_row_for_the_next_run(
    engines: tuple[Engine, Engine], monkeypatch: pytest.MonkeyPatch
) -> None:
    run, other = engines
    _seed(run, 0, n_refused=3)
    calls = 0

    def judged(*args: Any, **kwargs: Any) -> str | None:
        nonlocal calls
        calls += 1
        if calls == 5:  # 3 judged, the first written; now the second row's write
            _terminate(other)
        return mask_row_refusal(*args, **kwargs)

    monkeypatch.setattr(mask_job, "mask_row_refusal", judged)
    everything = WithdrawalLimit(allowed=3)
    with Session(run, expire_on_commit=False) as db:
        first = reevaluate_masks(db, dry_run=False, limit=everything)
        assert first["withdrawn"] == [sha("copyr0"), sha("copyr2")]
        assert (first["errors"], first["stopped"]) == ([sha("copyr1")], None)
        second = reevaluate_masks(db, dry_run=False, limit=everything)
        assert second["withdrawn"] == [sha("copyr1")]
        assert set(db.execute(select(ImageMask.status)).scalars()) == {"withdrawn"}


def test_a_fault_that_is_not_a_lost_connection_ends_the_run(
    engines: tuple[Engine, Engine],
) -> None:
    """A page that cannot be read (a column renamed under the code) is not
    read again: the run raises and writes nothing."""
    run, other = engines
    _seed(run, 0, n_refused=1)
    with other.connect() as conn:
        conn.execute(text("ALTER TABLE image_masks RENAME COLUMN mask_sha256 TO renamed"))
    reads: list[str] = []

    @event.listens_for(run, "before_cursor_execute")
    def count(conn: Any, cursor: Any, statement: str, *rest: Any) -> None:
        reads.append(statement)

    with Session(run) as db, pytest.raises(ProgrammingError, match="mask_sha256"):
        reevaluate_masks(db, dry_run=False, limit=WithdrawalLimit(allowed=1))
    assert len(reads) == 1 and "FROM image_masks" in reads[0]
    with other.connect() as conn:
        assert conn.execute(text("SELECT status FROM image_masks")).scalars().all() == ["ok"]
