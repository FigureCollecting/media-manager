"""MM-REPORT-1: the replay runs under exactly the grants its Job's role gets
(fc-infra ``media-grants``; ~/tmp/mm-report-1/JOB.md section 2): SELECT on
five tables, COLUMN grants on ``images`` (id, sha256, deleted_at) and
``image_versions`` (id, image_id, deleted_at), and its own ledger. Two of the
five are SHOW-404's: ``figure_galleries`` and ``mask_store_revocations``, which
the origin's mask judgment reads (app.publication.mask_judgments); without
them the replay stops before it sends anything. Postgres
checks column privileges on every column a query names, ``SELECT *`` inside
an EXISTS included, so this runs on a real postgres:17 (docker; skipped
without it), migrated to head."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from app.models import MaskStoreRevocation
from app.spine import replay as rp
from app.spine.media_client import SpineMediaClient, open_channel
from sqlalchemy import create_engine, text
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from spine_fakes import AT, FakeSpine, seed_copy, serve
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
GRANT SELECT ON figure_galleries, mask_store_revocations TO media_report;
GRANT SELECT, INSERT, UPDATE ON spine_report_runs TO media_report;
GRANT SELECT, INSERT, DELETE ON spine_mask_withdrawals TO media_report;
GRANT USAGE ON SEQUENCE spine_report_runs_id_seq TO media_report;
"""

#: SHOW-404's statement: the two tables the origin's mask judgment reads.
JUDGMENT_GRANT = "GRANT SELECT ON figure_galleries, mask_store_revocations TO media_report"


def _no_channel() -> SpineMediaClient:
    raise AssertionError("a dry run opens no channel")


def _as_role(database_url: str, grants: str) -> tuple[str, str]:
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
    report_url = database_url.replace("postgres:postgres@", "media_report:r@", 1)
    return database_url, report_url


@pytest.fixture()
def as_media_report(empty_database_url: str) -> Iterator[tuple[str, str]]:  # noqa: F811
    yield _as_role(empty_database_url, GRANTS)


@pytest.fixture()
def without_the_judgment_grant(
    empty_database_url: str,  # noqa: F811
) -> Iterator[tuple[str, str]]:
    assert JUDGMENT_GRANT in GRANTS
    yield _as_role(empty_database_url, GRANTS.replace(JUDGMENT_GRANT, "SELECT 1"))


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
        # an ok mask the origin refuses (no origin left): the judgment's own reads
        drifted = seed_copy(db, "pg-d", masks=(("mask-v1", "ok", "pg-md"),), origins=False)
        db.add(MaskStoreRevocation(source="pg-store", revoked_at=AT))
        db.commit()
    for origin in (live["origin"], live["others"][0], withdrawn["origin"], drifted["origin"]):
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
            assert batch["matched"] == 4 and batch["ReportMask"]["stored"] == 1
            assert fake.published(live["masks"][0])
            assert fake.tombstones[bytes.fromhex(drifted["masks"][0])] == "no_origin"
            dry = rp.run_replay(
                db, rp.ReplayConfig(dry_run=True), connect=_no_channel, emit=lines.append
            )
            assert dry == rp.EXIT_DONE
        with report.connect() as conn:
            for column, table in (
                ("mime", "images"),
                ("storage_key", "image_versions"),
                ("count(*)", "user_image_links"),
                ("count(*)", "service_clients"),
            ):
                with pytest.raises(ProgrammingError, match="permission denied"):
                    conn.execute(text(f"SELECT {column} FROM {table} LIMIT 1"))
                conn.rollback()
    finally:
        report.dispose()


def test_without_the_judgment_grant_the_replay_stops_before_it_sends_anything(
    without_the_judgment_grant: tuple[str, str],
) -> None:
    """The order in production: the grant first, then the image. The other
    way round the replay must fail loudly -- never read 'permission denied'
    as 'the origin refuses it' and withdraw every mask on the spine."""
    owner_url, report_url = without_the_judgment_grant
    owner = create_engine(owner_url)
    fake = FakeSpine()
    with Session(owner, expire_on_commit=False) as db:
        live = seed_copy(db, "pg-live")
    fake.depict(live["origin"])
    owner.dispose()

    report = create_engine(report_url)
    try:
        with serve(fake) as url, Session(report, expire_on_commit=False) as db:
            for dry_run in (True, False):
                with pytest.raises(ProgrammingError, match="permission denied"):
                    rp.run_replay(
                        db,
                        rp.ReplayConfig(dry_run=dry_run),
                        connect=lambda: SpineMediaClient(open_channel(url)),
                        emit=lambda line: None,
                    )
                db.rollback()
        assert fake.sent("WithdrawMask") == [] and fake.sent("ReportMask") == []
        assert fake.sent("ReportDerivative") == []
    finally:
        report.dispose()
