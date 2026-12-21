"""MM-REPORT-1: the replay runs under exactly the grants its Job's role gets
(fc-infra ``media-grants``; ~/tmp/mm-report-1/JOB.md section 2): SELECT on
three tables, COLUMN grants on ``images`` (id, sha256, deleted_at) and
``image_versions`` (id, image_id, deleted_at), and its own ledger. Postgres
checks column privileges on every column a query names, ``SELECT *`` inside
an EXISTS included, so this runs on a real postgres:17 (docker; skipped
without it), migrated to head."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from app.spine import replay as rp
from app.spine.media_client import SpineMediaClient, open_channel
from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from spine_fakes import FakeSpine, seed_copy, serve
from test_migration_chain_replay import (  # noqa: F401  (fixtures)
    _run_alembic,
    empty_database_url,
    pg_admin_url,
    pytestmark,
)

#: The Job role's grants, as JOB.md section 2 writes them (by name, fail closed).
GRANTS = """
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM media_report;
REVOKE ALL ON ALL SEQUENCES IN SCHEMA public FROM media_report;
GRANT USAGE ON SCHEMA public TO media_report;
GRANT SELECT (id, sha256, deleted_at) ON images TO media_report;
GRANT SELECT (id, image_id, deleted_at) ON image_versions TO media_report;
GRANT SELECT ON public_objects, public_object_images, image_masks TO media_report;
GRANT SELECT, INSERT, UPDATE ON spine_report_runs TO media_report;
GRANT SELECT, INSERT, DELETE ON spine_mask_withdrawals TO media_report;
GRANT SELECT, INSERT ON spine_mask_acks TO media_report;
GRANT UPDATE (mask_sha256, acked_at, run_id) ON spine_mask_acks TO media_report;
GRANT USAGE ON SEQUENCE spine_report_runs_id_seq TO media_report;
"""

#: MMREPORT-DELTA: the lines fc-infra's grants.sql carries for the ack ledger.
#: The ack is INSERT ... ON CONFLICT DO UPDATE SET mask_sha256, acked_at,
#: run_id: UPDATE on exactly those columns, so the key is never rewritten,
#: and no DELETE.
ACK_INSERT_GRANT = "GRANT SELECT, INSERT ON spine_mask_acks TO media_report;"
ACK_UPDATE_GRANT = (
    "GRANT UPDATE (mask_sha256, acked_at, run_id) ON spine_mask_acks TO media_report;"
)
ACK_GRANTS = (ACK_INSERT_GRANT, ACK_UPDATE_GRANT)


def _no_channel() -> SpineMediaClient:
    raise AssertionError("a dry run opens no channel")


def _grant(database_url: str, grants: str) -> str:
    """Migrate to head, grant ``grants`` to media_report; its URL."""
    up = _run_alembic("upgrade", "head", database_url=database_url)
    assert up.returncode == 0, up.stdout + up.stderr
    owner = create_engine(database_url, isolation_level="AUTOCOMMIT")
    with owner.connect() as conn:
        conn.execute(
            text(
                "DO $$ BEGIN IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'media_report') "
                "THEN CREATE ROLE media_report LOGIN PASSWORD 'r'; END IF; END $$"
            )
        )
        for statement in filter(str.strip, grants.split(";")):
            conn.execute(text(statement))
    owner.dispose()
    return database_url.replace("postgres:postgres@", "media_report:r@", 1)


@pytest.fixture()
def as_media_report(empty_database_url: str) -> Iterator[tuple[str, str]]:  # noqa: F811
    yield empty_database_url, _grant(empty_database_url, GRANTS)


def test_the_ack_grants_are_the_two_lines_grants_sql_carries() -> None:
    acks = [line for line in GRANTS.splitlines() if "spine_mask_acks" in line]
    assert acks == list(ACK_GRANTS)


def test_the_replay_reads_only_what_the_jobs_role_is_granted(
    as_media_report: tuple[str, str],
) -> None:
    owner_url, report_url = as_media_report
    owner = create_engine(owner_url)
    fake = FakeSpine()
    with Session(owner, expire_on_commit=False) as db:
        live = seed_copy(db, "pg-live", extra_originals=("pg-live2",))
        seed_copy(db, "pg-dead", deleted=True)  # the liveness EXISTS clauses run on rows
        withdrawn = seed_copy(db, "pg-w", masks=(("mask-v1", "withdrawn", "pg-mw"),))
    for origin in (live["origin"], live["others"][0], withdrawn["origin"]):
        fake.depict(origin)
    owner.dispose()

    report = create_engine(report_url)
    lines: list[dict[str, Any]] = []
    try:
        with serve(fake) as url, Session(report, expire_on_commit=False) as db:
            code = rp.run_replay(
                db,
                rp.ReplayConfig(),
                connect=lambda: SpineMediaClient(open_channel(url)),
                emit=lines.append,
            )
            assert code == rp.EXIT_DONE, lines
            batch = next(line for line in lines if line["event"] == "batch")
            assert batch["matched"] == 3 and batch["ReportMask"]["stored"] == 1
            assert batch["ReportMask"]["acked_now"] == 1
            dry = rp.run_replay(
                db, rp.ReplayConfig(dry_run=True), connect=_no_channel, emit=lines.append
            )
            assert dry == rp.EXIT_DONE
            # MMREPORT-DELTA: a new capture of the copy makes run 2 send its acked
            # mask again (R2), so the upsert meets its own row: ON CONFLICT DO UPDATE
            fake.depict(live["origin"])
            lines.clear()
            code = rp.run_replay(
                db,
                rp.ReplayConfig(),
                connect=lambda: SpineMediaClient(open_channel(url)),
                emit=lines.append,
            )
            assert code == rp.EXIT_DONE, lines
            batch = next(line for line in lines if line["event"] == "batch")
            assert batch["ReportMask"]["calls"] == 1 and batch["ReportMask"]["acked_now"] == 1
            acks = db.execute(text("SELECT run_id FROM spine_mask_acks")).scalars().all()
            assert acks == [2]  # the row run 1 wrote, updated by run 2
        with report.connect() as conn:
            for column, table in (("mime", "images"), ("storage_key", "image_versions")):
                with pytest.raises(ProgrammingError, match="permission denied"):
                    conn.execute(text(f"SELECT {column} FROM {table} LIMIT 1"))
                conn.rollback()
    finally:
        report.dispose()


@pytest.mark.parametrize(
    ("line", "short"),
    [
        (ACK_INSERT_GRANT, "GRANT SELECT ON spine_mask_acks TO media_report;"),  # no INSERT
        (ACK_UPDATE_GRANT, ""),  # no UPDATE
    ],
)
def test_the_ack_needs_insert_and_update_on_spine_mask_acks(
    empty_database_url: str,  # noqa: F811
    line: str,
    short: str,
) -> None:
    assert line in GRANTS
    report_url = _grant(empty_database_url, GRANTS.replace(line, short))
    owner = create_engine(empty_database_url)
    fake = FakeSpine()
    with Session(owner, expire_on_commit=False) as db:
        live = seed_copy(db, "pg-ack")
    fake.depict(live["origin"])
    owner.dispose()
    report = create_engine(report_url)
    try:
        with (
            serve(fake) as url,
            Session(report, expire_on_commit=False) as db,
            pytest.raises(ProgrammingError, match="permission denied for table spine_mask_acks"),
        ):
            rp.run_replay(
                db,
                rp.ReplayConfig(),
                connect=lambda: SpineMediaClient(open_channel(url)),
                emit=lambda _line: None,
            )
    finally:
        report.dispose()


def test_the_ack_grant_refuses_a_key_rewrite_and_a_delete(
    as_media_report: tuple[str, str],
) -> None:
    owner_url, report_url = as_media_report
    owner = create_engine(owner_url)
    with owner.begin() as conn:
        conn.execute(text("INSERT INTO spine_mask_acks VALUES ('a', 'mask-v1', 'm', now(), 1)"))
        # the read-back U3 runs before the repin (U3-grants.md section 4)
        table = conn.execute(
            text(
                "SELECT p, has_table_privilege('media_report', 'spine_mask_acks', p)"
                " FROM unnest(ARRAY['SELECT', 'INSERT', 'UPDATE', 'DELETE']) AS p"
            )
        ).all()
        columns = conn.execute(
            text(
                "SELECT c, has_column_privilege('media_report', 'spine_mask_acks', c, 'UPDATE')"
                " FROM unnest(ARRAY['source_sha256', 'pipeline_version', 'mask_sha256',"
                " 'acked_at', 'run_id']) AS c"
            )
        ).all()
    owner.dispose()
    assert dict(table) == {"SELECT": True, "INSERT": True, "UPDATE": False, "DELETE": False}
    assert dict(columns) == {
        "source_sha256": False,
        "pipeline_version": False,
        "mask_sha256": True,
        "acked_at": True,
        "run_id": True,
    }
    report = create_engine(report_url)
    try:
        with report.connect() as conn:
            conn.execute(text("UPDATE spine_mask_acks SET mask_sha256 = 'n', run_id = 2"))
            conn.rollback()  # the upsert's own columns: allowed
            for statement in (
                "UPDATE spine_mask_acks SET source_sha256 = 'x'",
                "UPDATE spine_mask_acks SET pipeline_version = 'x'",
                "DELETE FROM spine_mask_acks",
            ):
                with pytest.raises(ProgrammingError, match="permission denied"):
                    conn.execute(text(statement))
                conn.rollback()
    finally:
        report.dispose()
