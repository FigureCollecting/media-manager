"""The export and the repair on a real postgres:17: from the spine's rows through the printed
queries and the export's file to the verdict; and a removal that is under
way while the repair writes. docker is required (skipped without it)."""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from app.cli.origin_export import (
    OriginExport,
    empty_originals_sql,
    origins_outcomes_sql,
    origins_worklist_sql,
)
from app.models import FigureGallery
from app.models import Image as ImageModel
from app.object_store import LocalObjectStore
from app.routes.gallery_routes import delete_gallery_image
from app.workers import origin_repair as rep
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import Session

from test_display_copy import GRANTS, MFC_ITEM, STORE, _photo, _pid
from test_display_copy_held_guard import _resaved
from test_migration_chain_replay import (  # noqa: F401  (fixtures)
    _run_alembic,
    empty_database_url,
    pg_admin_url,
    pytestmark,
)
from test_origin_repair import AFTER, _mixed, _World

#: The spine's columns the origin queries read, as its migrations 0001, 0005,
#: 0026 and 0027 define them.
SPINE = """
CREATE SCHEMA raw;
CREATE TABLE source (id int PRIMARY KEY, site text NOT NULL);
CREATE TYPE product_status AS ENUM ('active','soft_hidden','merged');
CREATE TABLE product (id uuid PRIMARY KEY, status product_status NOT NULL,
  redirect_to_product_id uuid,
  CHECK ((status = 'merged') = (redirect_to_product_id IS NOT NULL)));
CREATE TABLE raw.blob (sha256 bytea PRIMARY KEY, storage_key text NOT NULL,
  codec text NOT NULL DEFAULT 'identity', visibility text NOT NULL DEFAULT 'visible');
CREATE TABLE raw.url (id bigint PRIMARY KEY, url text NOT NULL);
CREATE TABLE raw.capture (id uuid, fetched_at timestamptz, url_id bigint NOT NULL,
  PRIMARY KEY (id, fetched_at));
CREATE TABLE product_image (id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  product_id uuid NOT NULL REFERENCES product(id), source_id int NOT NULL,
  blob_sha256 bytea NOT NULL,
  origin_capture_id uuid, origin_captured_at timestamptz, position int,
  state text NOT NULL DEFAULT 'derived', suppressed_at timestamptz, source_class text);
CREATE TABLE not_a_photo (sha256 bytea PRIMARY KEY, removed_at timestamptz);
INSERT INTO source VALUES (1, 'mfc'), (2, 'amiami'), (3, 'unlisted');
"""


@pytest.fixture()
def world(
    empty_database_url: str,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[_World]:
    monkeypatch.setattr("app.workers.mask_policy.configured_store_grants", lambda: GRANTS)
    up = _run_alembic("upgrade", "head", database_url=empty_database_url)
    assert up.returncode == 0, up.stdout + up.stderr
    engine = create_engine(empty_database_url)
    with Session(engine, expire_on_commit=False) as db:
        yield _World(db, LocalObjectStore(tmp_path / "media"))
    engine.dispose()


def _rows(world: _World, printed: str) -> list[Any]:
    """The first column of every row a printed script gives, or its rows, in
    one transaction as psql runs it; psql's own commands are left out."""
    skip = ("\\", "BEGIN", "ROLLBACK", "--")
    sql = "\n".join(line for line in printed.splitlines() if not line.startswith(skip))
    engine = world.db.get_bind()
    rows: list[Any] = []
    with engine.connect() as conn:
        for statement in sql.split(";\n"):
            if statement.strip():
                rows += [tuple(row) for row in conn.exec_driver_sql(statement)]
    return rows


def _listed(world: _World) -> list[str]:
    return [sha for (sha,) in _rows(world, empty_originals_sql())]


def _figure(db: Session, first: str, chain: tuple[str, ...]) -> None:
    """The figure ``first`` and where its merges lead: a status each, the
    next one merged into; ``loop``: back to the first."""
    ids = [
        first,
        *(str(uuid.uuid5(uuid.NAMESPACE_OID, f"{first}{i}")) for i in range(1, len(chain))),
    ]
    for i, status in enumerate(chain):
        into = ids[i + 1] if status == "merged" else first if status == "loop" else None
        db.execute(
            text(
                "INSERT INTO product VALUES (CAST(:id AS uuid), CAST(:status AS product_status),"
                " CAST(:into AS uuid)) ON CONFLICT DO NOTHING"
            ),
            {"id": ids[i], "status": "merged" if into else status, "into": into},
        )


def _depict(
    db: Session,
    row: rep.OriginRow,
    *,
    suppressed: bool = False,
    hidden: bool = False,
    address: str = "given",
    figure: tuple[str, ...] = ("active",),
    listed: str = "",
) -> None:
    """The spine's rows for one capture; ``listed``: its original is listed as
    no photo (``now``), or was (``off``)."""
    _figure(db, row.product_id, figure)
    if listed:
        db.execute(
            text(
                "INSERT INTO not_a_photo VALUES (decode(:sha, 'hex'),"
                " CASE WHEN :off THEN now() END) ON CONFLICT DO NOTHING"
            ),
            {"sha": row.blob_sha256, "off": listed == "off"},
        )
    n = db.execute(text("SELECT count(*) + 1 FROM product_image")).scalar_one()
    values = {
        "n": n, "sha": row.blob_sha256, "url": "" if address == "blank" else row.url,
        "product": row.product_id, "site": row.source, "class": row.source_class,
        "address": address != "none", "visibility": "suppressed" if hidden else "visible",
        "state": "suppressed" if suppressed else "derived",
    }  # fmt: skip
    capture = "md5(CAST(:n AS text))::uuid, '2026-11-01Z'::timestamptz"
    for sql in (
        "INSERT INTO raw.blob (sha256, storage_key, visibility)"
        " VALUES (decode(:sha, 'hex'), 'raw/' || :sha, :visibility) ON CONFLICT DO NOTHING",
        "INSERT INTO raw.url VALUES (:n, :url)",
        f"INSERT INTO raw.capture VALUES ({capture}, :n)",
        "INSERT INTO product_image (product_id, source_id, blob_sha256, state, suppressed_at,"
        " source_class, origin_capture_id, origin_captured_at)"
        " SELECT CAST(:product AS uuid), s.id, decode(:sha, 'hex'), :state,"
        " CASE WHEN :state = 'suppressed' THEN now() END, :class,"
        " CASE WHEN :address THEN c.id END, CASE WHEN :address THEN c.at END"
        f" FROM source s, (SELECT {capture}) c(id, at) WHERE s.site = :site",
    ):
        db.execute(text(sql), values)
    db.commit()


HIDDEN_FIGURE = {"figure": ("soft_hidden",)}
#: name -> (the empty image's captures, the outcome counted for it)
CASES: dict[str, tuple[list[dict[str, Any]], str]] = {
    "live": ([{}], "complete"),
    "live-twice": ([{}, {}], "complete"),
    "merged": ([{"figure": ("merged", "active")}], "complete"),
    "merged-twice": ([{"figure": ("merged", "merged", "active")}], "complete"),
    "suppressed": ([{"suppressed": True}], "suppressed"),
    "live-and-suppressed": ([{}, {"suppressed": True}], "suppressed"),
    "hidden": ([{"hidden": True}], "hidden"),
    "no-address": ([{"address": "none"}], "no_address"),
    "blank-address": ([{"address": "blank"}], "no_address"),
    "live-and-no-address": ([{}, {"address": "none"}], "no_address"),
    "hidden-figure": ([HIDDEN_FIGURE], "inactive_figure"),
    "live-and-hidden-figure": ([{}, HIDDEN_FIGURE], "inactive_figure"),
    "merged-into-hidden": ([{"figure": ("merged", "soft_hidden")}], "inactive_figure"),
    "merged-in-a-loop": ([{"figure": ("merged", "loop")}], "inactive_figure"),
    "no-capture": ([], "no_capture"),
    "listed": ([{"listed": "now"}], "not_a_photo"),
    "listed-twice": ([{"listed": "now"}, {}], "not_a_photo"),
    "listed-once": ([{"listed": "off"}], "complete"),
}
SERVED = {"live", "live-twice", "merged", "merged-twice", "listed-once"}


def test_only_what_the_spine_places_whole_is_served_again(world: _World, tmp_path: Path) -> None:
    """Each picture has a good image and an empty one: only the empty one
    whose every capture is live, has an address and belongs to an active
    figure gets its links; every other picture stays refused."""
    db = world.db
    db.execute(text("SELECT 1"))
    with db.get_bind().begin() as conn:
        conn.exec_driver_sql(SPINE)
    copies = {}
    for n, (name, (captures, _outcome)) in enumerate(CASES.items(), 1):
        copies[name] = world.published(n)
        for i, capture in enumerate(captures or [{}]):
            data, product = _resaved(_photo(n)), n + 100 * i
            if i == 0:
                world.empty(data, product, MFC_ITEM.format(n=n), "mfc")
            else:
                world.export(data, product, MFC_ITEM.format(n=n), "mfc")
            if captures:
                _depict(db, world.rows[-1], **capture)
    assert {world.why(copy) for copy in copies.values()} == {"no_origin"}

    empty = _listed(world)
    outcomes = dict(_rows(world, origins_outcomes_sql(empty)))
    expected = [outcome for _captures, outcome in CASES.values()]
    assert outcomes == {outcome: expected.count(outcome) for outcome in set(expected)}
    assert sum(outcomes.values()) == len(empty) == len(CASES)

    worklist = tmp_path / "origins.jsonl"
    lines = [json.dumps(row) for (row,) in _rows(world, origins_worklist_sql())]
    worklist.write_text("\n".join(lines))
    export = OriginExport([worklist])
    world.rows = list(export)
    assert export.summary["ranges"] == "0 1 2 3 4 5 6 7 8 9 a b c d e f"
    assert export.summary["left_out_suppressed"] == 2
    assert export.summary["left_out_inactive_figure"] == 4
    assert world.exported() == world.rows  # the counts are the database's, not this test's
    families = sorted((len(row.family), row.merged) for row in world.rows)
    assert families[-2:] == [(2, True), (3, True)] and set(families[:-2]) == {(0, False)}

    report = rep.record_missing_origins(db, OriginExport([worklist]), dry_run=False)

    assert (report["written"], report["counts"]["links_for_merged_figures"]) == (6, 2)
    assert {name for name, copy in copies.items() if world.why(copy) is None} == SERVED
    assert {world.why(copies[name]) for name in CASES.keys() - SERVED} == {"no_origin"}
    assert report["kept_refused_by"] == {
        "published_no_address_beside_a_live_capture": 1,
        "published_no_address_at_all": 2,
        "published_inactive_figure": 1,
        "other_no_address_beside_a_live_capture": 0,
        "other_no_address_at_all": 0,
        "other_inactive_figure": 0,
    }
    statuses = db.execute(
        text(
            "SELECT p.status::text FROM figure_galleries g"
            " JOIN product p ON p.id::text = g.figure_id WHERE g.image_id IN"
            " (SELECT i.id FROM images i WHERE i.sha256 = ANY(:empty)) ORDER BY 1"
        ),
        {"empty": empty},
    ).scalars()
    # each under the figure it was captured for, merged since or not
    assert list(statuses) == ["active"] * 4 + ["merged"] * 2


def test_every_figure_of_a_family_names_all_of_it(world: _World, tmp_path: Path) -> None:
    """91 and 92 were merged into 90, 80 into nothing: a capture of 90 itself
    names the family too, and a removal under 92 stops 90 and 91."""
    db = world.db
    with db.get_bind().begin() as conn:
        conn.exec_driver_sql(SPINE)
    into = "INSERT INTO product VALUES (CAST(:id AS uuid), 'merged', CAST(:into AS uuid))"
    _figure(db, _pid(90), ("active",))
    for old in (91, 92):
        db.execute(text(into), {"id": _pid(old), "into": _pid(90)})
    url = STORE.format(n=9)
    world.seed(_photo(9), 92, url, "amiami")
    world.remove(FigureGallery.figure_id == _pid(92))
    for n, figure in enumerate((80, 90, 91), 1):
        world.empty(_photo(n), figure, url, "amiami")
        _depict(db, world.rows[-1])
    lines = [json.dumps(row) for (row,) in _rows(world, origins_worklist_sql())]
    (tmp_path / "origins.jsonl").write_text("\n".join(lines))
    world.rows = list(OriginExport([tmp_path / "origins.jsonl"]))
    whole = tuple(sorted(_pid(n) for n in (90, 91, 92)))
    assert {row.product_id: (row.merged, row.family) for row in world.rows} == {
        _pid(80): (False, ()), _pid(90): (False, whole), _pid(91): (True, whole),
    }  # fmt: skip
    report = world.repair()
    assert (report["written"], report["counts"]["links_not_written_removed"]) == (1, 2)


def test_the_export_and_the_repair_agree(world: _World) -> None:
    db = world.db
    copies = _mixed(world)
    db.add(ImageModel(sha256="f" * 64))  # an upload: no capture route recorded it
    db.commit()
    unknown = hashlib.sha256(_resaved(_photo(4))).hexdigest()
    listed = _listed(world)
    fine = {hashlib.sha256(_photo(n)).hexdigest() for n in range(1, 6)}
    assert listed == sorted({*(r.blob_sha256 for r in world.rows), unknown} - fine)
    dry = world.repair(apply=False)
    assert _listed(world) == listed
    assert world.repair() == {**dry, "dry_run": False, "written": 4}
    assert {name: world.why(copy) for name, copy in copies.items()} == AFTER
    assert _listed(world) == [unknown] == dry["without_origin"]


@pytest.mark.parametrize("by", ["put back", "another figure's link"])
def test_a_removed_only_link_can_be_lifted_by_hand(world: _World, by: str) -> None:
    """The runbook's statements: the image's other origins are recorded again."""
    copy = world.published(1, url=STORE, source="amiami")
    world.seed(_photo(1), 1, STORE.format(n=2), "amiami")
    world.export(_photo(1), 90, MFC_ITEM.format(n=1), "mfc")
    world.remove(FigureGallery.figure_id == _pid(1))
    assert world.repair()["written"] == 0 and world.why(copy) == "no_origin"
    statement = (
        "UPDATE figure_galleries SET deleted_at = NULL, updated_at = now()"
        f" WHERE figure_id = '{_pid(1)}' AND deleted_at IS NOT NULL"
        " AND image_id = (SELECT id FROM images WHERE sha256 = :sha)"
        if by == "put back"
        else "INSERT INTO figure_galleries (figure_id, source_url, image_id, position, source,"
        " source_class, created_at, updated_at)"
        f" SELECT '{_pid(91)}', '{STORE.format(n=91)}', id, 0, 'amiami', NULL, now(), now()"
        " FROM images WHERE sha256 = :sha"
    )
    done = world.db.execute(text(statement), {"sha": hashlib.sha256(_photo(1)).hexdigest()})
    assert getattr(done, "rowcount", None) == (2 if by == "put back" else 1)
    world.db.commit()
    world.db.expire_all()
    assert world.repair()["written"] == 1 and world.why(copy) is None


def test_a_delete_while_the_run_writes_waits_and_takes_its_link_too(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run has checked its images and writes a second link of the same
    figure: one delete, sent then, takes both. Nor do they deadlock, though
    the delete asks for the image between the check and the write."""
    copy = world.published(1, url=STORE, source="amiami")
    world.export(_photo(1), 1, STORE.format(n=77), "amiami")
    image = world.db.execute(select(FigureGallery.image_id)).scalar_one()
    real = rep.record_origin
    deleted: list[Future[int]] = []

    def delete() -> int:
        with Session(world.db.get_bind()) as own:
            return delete_gallery_image(_pid(1), image, own, None).removed  # type: ignore[arg-type]

    with ThreadPoolExecutor(1) as pool:

        def after_a_delete_was_sent(*args: Any) -> Any:
            deleted.append(pool.submit(delete))
            time.sleep(0.5)
            assert not deleted[0].done()
            return real(*args)

        monkeypatch.setattr(rep, "record_origin", after_a_delete_was_sent)
        assert world.repair()["written"] == 1
        assert deleted[0].result(timeout=20) == 2
    world.db.expire_all()
    assert world.why(copy) == "no_origin"


def test_a_removal_under_way_when_the_run_writes_is_waited_for(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The removal has not committed when the run checks: it waits, sees it
    and writes nothing for that image."""
    copy = world.published(1, url=STORE, source="amiami")
    world.export(_photo(1), 90, MFC_ITEM.format(n=1), "mfc")
    real, waited = rep._forbidden, []
    with world.db.get_bind().connect() as remover, ThreadPoolExecutor(1) as pool:

        def while_it_is_open(*args: Any) -> Any:
            remover.execute(
                text("UPDATE figure_galleries SET deleted_at = now() WHERE figure_id = :f"),
                {"f": _pid(1)},
            )

            def commit_later() -> None:
                time.sleep(0.5)
                remover.commit()

            done = pool.submit(commit_later)
            start = time.monotonic()
            forbidden = real(*args)
            waited.append(time.monotonic() - start)
            done.result()
            return forbidden

        monkeypatch.setattr(rep, "_forbidden", while_it_is_open)
        report = world.repair()
    assert waited[0] > 0.3
    assert (report["written"], report["counts"]["images_skipped_removed_meanwhile"]) == (0, 1)
    links = world.db.execute(select(FigureGallery.figure_id)).scalars()
    assert list(links) == [_pid(1)] and world.why(copy) == "no_origin"
