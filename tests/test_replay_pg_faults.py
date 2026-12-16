"""SHOW-404 B2 in the replay, on a real postgres:17: a database fault while
the replay judges a mask is NEVER a refusal. A dropped connection and a
column renamed under the code (an image and a migration out of step) both
end the run with the error, and nothing is withdrawn: no WithdrawMask, no
``spine_mask_withdrawals`` row, every mask still published on the spine.
Checked without a withdrawal limit (the library's default, which sends a
withdrawal in its batch: the worst case) and with the one mm-report sets.
docker is required (skipped without it), as for the migration chain."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import pytest
from app import publication
from app.config import get_settings
from app.models import SpineMaskWithdrawal
from app.spine import replay as rp
from app.spine.media_client import RetryPolicy, SpineMediaClient, open_channel
from app.workers.withdrawal_limit import WithdrawalLimit
from sqlalchemy import create_engine, select, text
from sqlalchemy.exc import OperationalError, ProgrammingError
from sqlalchemy.orm import Session

from spine_fakes import FakeSpine, seed_copy, serve
from test_migration_chain_replay import (  # noqa: F401  (fixtures)
    _run_alembic,
    empty_database_url,
    pg_admin_url,
    pytestmark,
)

TAGS = ("pa", "pb", "pc", "pd")
LIMITS = [None, WithdrawalLimit()]
LIMIT_IDS = ["no-limit", "mm-report-limit"]


@pytest.fixture(autouse=True)
def _configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps({"gkloot": ["www.gkloot.com"]}))
    monkeypatch.setenv("MASK_STORE_REVOKED", "[]")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture()
def published(empty_database_url: str) -> Iterator[tuple[str, FakeSpine, str, list[str]]]:  # noqa: F811
    """Four MFC item copies (their own mask bytes), migrated to head, all
    published on a fake spine by one healthy run, one original a batch."""
    up = _run_alembic("upgrade", "head", database_url=empty_database_url)
    assert up.returncode == 0, up.stdout + up.stderr
    engine = create_engine(empty_database_url)
    fake = FakeSpine()
    masks: list[str] = []
    with Session(engine, expire_on_commit=False) as db:
        for tag in TAGS:
            seeded = seed_copy(db, tag, masks=(("mask-v1", "ok", tag),))
            fake.depict(seeded["origin"])
            masks += seeded["masks"]
    with serve(fake) as url:
        with Session(engine, expire_on_commit=False) as db:
            code, lines = _replay(db, url, None)
        assert code == rp.EXIT_DONE, lines
        assert all(fake.published(m) for m in masks)
        fake.calls.clear()
        yield empty_database_url, fake, url, masks
    engine.dispose()


def _replay(
    db: Session, url: str, limit: WithdrawalLimit | None
) -> tuple[int, list[dict[str, Any]]]:
    lines: list[dict[str, Any]] = []
    code = rp.run_replay(
        db,
        rp.ReplayConfig(batch_size=1, withdrawal_limit=limit, restart=True),
        connect=lambda: SpineMediaClient(
            open_channel(url),
            policy=RetryPolicy(max_attempts=2, initial_backoff=0.01),
            sleep=lambda s: None,
        ),
        emit=lines.append,
    )
    return code, lines


def _nothing_withdrawn(database_url: str, fake: FakeSpine, masks: list[str]) -> None:
    assert fake.sent("WithdrawMask") == []
    assert all(fake.published(m) for m in masks)
    engine = create_engine(database_url)
    with Session(engine) as db:
        assert db.execute(select(SpineMaskWithdrawal)).scalars().all() == []
    engine.dispose()


@pytest.mark.parametrize("limit", LIMITS, ids=LIMIT_IDS)
def test_a_dropped_connection_while_judging_withdraws_nothing(
    published: tuple[str, FakeSpine, str, list[str]],
    monkeypatch: pytest.MonkeyPatch,
    limit: WithdrawalLimit | None,
) -> None:
    """The replay's own backend is terminated (pg_terminate_backend) just
    before its third judgment: the earlier batches have been sent, the
    third one's judgment fails, and the run ends with the error."""
    database_url, fake, url, masks = published
    admin = create_engine(database_url, isolation_level="AUTOCOMMIT")
    real = publication.mask_judgments
    calls: list[str] = []

    def judgments(db: Session, mask_sha256: str, *args: Any, **kwargs: Any) -> Any:
        calls.append(mask_sha256)
        if len(calls) == 3:
            pid = db.execute(text("SELECT pg_backend_pid()")).scalar_one()
            with admin.connect() as conn:
                conn.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": pid})
        return real(db, mask_sha256, *args, **kwargs)

    monkeypatch.setattr(publication, "mask_judgments", judgments)
    engine = create_engine(database_url)
    try:
        with Session(engine, expire_on_commit=False) as db, pytest.raises(OperationalError):
            _replay(db, url, limit)
        assert len(calls) == 3
        assert len(fake.sent("ReportMask")) == 2  # the two batches before the fault
        _nothing_withdrawn(database_url, fake, masks)
    finally:
        engine.dispose()
        admin.dispose()


@pytest.mark.parametrize("limit", LIMITS, ids=LIMIT_IDS)
def test_a_renamed_column_withdraws_nothing(
    published: tuple[str, FakeSpine, str, list[str]], limit: WithdrawalLimit | None
) -> None:
    """figure_galleries.source_class renamed (the origin rule reads it on
    every judgment): the first judgment fails, nothing is sent."""
    database_url, fake, url, masks = published
    admin = create_engine(database_url, isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.execute(text("ALTER TABLE figure_galleries RENAME COLUMN source_class TO sc_old"))
    admin.dispose()
    engine = create_engine(database_url)
    try:
        with (
            Session(engine, expire_on_commit=False) as db,
            pytest.raises(ProgrammingError, match="source_class"),
        ):
            _replay(db, url, limit)
        assert fake.sent("ReportMask") == []
        _nothing_withdrawn(database_url, fake, masks)
    finally:
        engine.dispose()
