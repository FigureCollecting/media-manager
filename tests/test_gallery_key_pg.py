"""Migration 0013 on a real postgres:17: the gallery key widened by image_id
without losing a row, a lock wait or the way back. docker is required
(skipped without it), as for the migration chain."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from app.models import FigureGallery
from app.routes.gallery_routes import delete_gallery_image
from app.workers.mask_policy import ImageOrigin
from app.workers.mask_seed import link_state, record_origin
from sqlalchemy import Engine, create_engine, select, text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from test_migration_chain_replay import (  # noqa: F401  (fixtures)
    REPO_ROOT,
    _run_alembic,
    empty_database_url,
    pg_admin_url,
    pytestmark,
)

BEFORE, AFTER = "0012_add_spine_mask_acks", "0013_gallery_link_per_image"
OLD = "UNIQUE (figure_id, source_url)"
NEW = "UNIQUE (figure_id, source_url, image_id)"
ROWS = 3000


def _migrate(url: str, *args: str, lock_timeout: str = "5s") -> subprocess.CompletedProcess[str]:
    """alembic as the migrate Job runs it: under a lock timeout."""
    return subprocess.run(
        ["alembic", *args],
        cwd=REPO_ROOT,
        env={**os.environ, "DATABASE_URL": url, "PGOPTIONS": f"-c lock_timeout={lock_timeout}"},
        capture_output=True,
        text=True,
        timeout=60,
    )


def _keys(engine: Engine) -> dict[str, tuple[str, bool]]:
    """The table's unique constraints: name -> (definition, its index valid)."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT c.conname, pg_get_constraintdef(c.oid), i.indisvalid"
                " FROM pg_constraint c JOIN pg_index i ON i.indexrelid = c.conindid"
                " WHERE c.conrelid = 'figure_galleries'::regclass AND c.contype = 'u'"
            )
        )
        return {name: (definition, valid) for name, definition, valid in rows}


def _version(engine: Engine) -> str:
    with engine.connect() as conn:
        return str(conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one())


def _link(engine: Engine, figure: str, url: str, image: int) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO figure_galleries (figure_id, source_url, image_id, position, source,"
                " created_at, updated_at) VALUES (:f, :u, :i, 0, 'mfc', now(), now())"
            ),
            {"f": figure, "u": url, "i": image},
        )


@pytest.fixture()
def filled(empty_database_url: str) -> Iterator[tuple[str, Engine]]:  # noqa: F811
    """0012's schema with ROWS images, each with its link."""
    up = _run_alembic("upgrade", BEFORE, database_url=empty_database_url)
    assert up.returncode == 0, up.stdout + up.stderr
    engine = create_engine(empty_database_url)
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO images (id, sha256, created_at)"
                " SELECT g, md5(g::text) || md5(g::text), now() FROM generate_series(1, :n) g"
            ),
            {"n": ROWS},
        )
        conn.execute(
            text(
                "INSERT INTO figure_galleries (figure_id, source_url, image_id, position, source,"
                " created_at, updated_at) SELECT 'f' || g / 4, 'https://a.example/' || g, g, 0,"
                " 'mfc', now(), now() FROM generate_series(1, :n) g"
            ),
            {"n": ROWS},
        )
    yield empty_database_url, engine
    engine.dispose()


def test_the_key_takes_the_image_in_and_goes_back(filled: tuple[str, Engine]) -> None:
    url, engine = filled
    assert _keys(engine) == {"uq_figure_source_url": (OLD, True)}
    up = _migrate(url, "upgrade", AFTER)
    assert up.returncode == 0, up.stdout + up.stderr
    assert _keys(engine) == {"uq_figure_source_url_image": (NEW, True)}
    _link(engine, "f0", "https://a.example/1", 2)  # another image at the same URL
    with pytest.raises(IntegrityError):
        _link(engine, "f0", "https://a.example/1", 2)

    down = _migrate(url, "downgrade", BEFORE)
    assert down.returncode != 0
    assert "1 gallery links share a figure_id and source_url" in down.stderr
    assert _keys(engine) == {"uq_figure_source_url_image": (NEW, True)}
    assert _version(engine) == AFTER

    with engine.begin() as conn:
        conn.execute(text("DELETE FROM figure_galleries WHERE image_id = 2 AND figure_id = 'f0'"
                          " AND source_url = 'https://a.example/1'"))  # fmt: skip
    down = _migrate(url, "downgrade", BEFORE)
    assert down.returncode == 0, down.stdout + down.stderr
    assert _keys(engine) == {"uq_figure_source_url": (OLD, True)}
    with engine.connect() as conn:
        count = conn.execute(text("SELECT count(*) FROM figure_galleries")).scalar_one()
    assert count == ROWS


def test_a_swap_that_gets_no_lock_changes_nothing_and_a_rerun_ends_it(
    filled: tuple[str, Engine],
) -> None:
    """A transaction that read the table, opened after the build and left
    open: the ALTER gives up after its own 3 s, with no limit from the
    caller, so a write queued behind it goes on; the old key still stands."""
    url, engine = filled
    index = "uq_figure_source_url_image"
    with create_engine(url, isolation_level="AUTOCOMMIT").connect() as conn:
        conn.execute(
            text(
                f"CREATE UNIQUE INDEX CONCURRENTLY {index}"
                " ON figure_galleries (figure_id, source_url, image_id)"
            )
        )
    swapping = text(
        "SELECT count(*) FROM pg_stat_activity WHERE datname = current_database()"
        " AND query LIKE 'ALTER TABLE figure_galleries%' AND wait_event_type = 'Lock'"
    )
    with (
        engine.connect() as reader,
        create_engine(url, isolation_level="AUTOCOMMIT").connect() as watch,
        ThreadPoolExecutor(1) as pool,
    ):
        reader.execute(text("SELECT 1 FROM figure_galleries LIMIT 1"))
        try:
            run = pool.submit(_migrate, url, "upgrade", AFTER, lock_timeout="0")
            deadline = time.monotonic() + 30
            while not watch.execute(swapping).scalar_one() and time.monotonic() < deadline:
                time.sleep(0.05)
            watch.execute(text("SET lock_timeout = '10s'"))  # a hang fails, never blocks the test
            start = time.monotonic()
            watch.execute(
                text(
                    "INSERT INTO figure_galleries (figure_id, source_url, image_id, position,"
                    " source, created_at, updated_at)"
                    " VALUES ('queued', 'https://a.example/q', 1, 0, 'mfc', now(), now())"
                )
            )
            waited = time.monotonic() - start
        finally:
            reader.rollback()
        failed = run.result()
    assert 0.5 < waited < 5  # it did queue behind the ALTER
    assert failed.returncode != 0 and "lock timeout" in failed.stderr
    assert _keys(engine) == {"uq_figure_source_url": (OLD, True)}
    assert _version(engine) == BEFORE
    again = _migrate(url, "upgrade", AFTER)
    assert again.returncode == 0, again.stdout + again.stderr
    assert _keys(engine) == {index: (NEW, True)}


def test_an_index_a_cut_short_build_left_invalid_is_rebuilt(filled: tuple[str, Engine]) -> None:
    url, engine = filled
    builder = create_engine(url, isolation_level="AUTOCOMMIT")
    with engine.connect() as writer, builder.connect() as conn:
        writer.execute(text("LOCK TABLE figure_galleries IN ROW EXCLUSIVE MODE"))
        conn.execute(text("SET lock_timeout = '300ms'"))
        with pytest.raises(OperationalError, match="lock timeout"):
            conn.execute(
                text(
                    "CREATE UNIQUE INDEX CONCURRENTLY uq_figure_source_url_image"
                    " ON figure_galleries (figure_id, source_url, image_id)"
                )
            )
        writer.rollback()
    builder.dispose()
    up = _migrate(url, "upgrade", AFTER)
    assert up.returncode == 0, up.stdout + up.stderr
    assert _keys(engine) == {"uq_figure_source_url_image": (NEW, True)}


def test_a_run_that_ended_before_its_version_was_written_is_finished(
    filled: tuple[str, Engine],
) -> None:
    url, engine = filled
    assert _migrate(url, "upgrade", AFTER).returncode == 0
    with engine.begin() as conn:
        conn.execute(text("UPDATE alembic_version SET version_num = :v"), {"v": BEFORE})
    again = _migrate(url, "upgrade", AFTER)
    assert again.returncode == 0, again.stdout + again.stderr
    assert _version(engine) == AFTER
    assert _keys(engine) == {"uq_figure_source_url_image": (NEW, True)}


REMOVE = text("UPDATE figure_galleries SET deleted_at = now() WHERE image_id = 1")
ELSEWHERE = ImageOrigin(url="https://a.example/elsewhere", source="mfc")


def _links_of_one(engine: Engine) -> list[bool]:
    """Image 1's links, each whether it was removed."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT deleted_at IS NOT NULL FROM figure_galleries WHERE image_id = 1 ORDER BY id"
            )
        )
        return list(rows.scalars())


def test_a_removal_before_the_seeds_commit_waits_for_it(filled: tuple[str, Engine]) -> None:
    """The seed read a live link and is about to write a second: the removal
    waits, then takes both."""
    url, engine = filled
    assert _migrate(url, "upgrade", "head").returncode == 0
    with Session(engine) as seed, engine.connect() as remover:
        assert record_origin(seed, 1, "f9", ELSEWHERE) == "free"
        seed.flush()
        remover.execute(text("SET lock_timeout = '300ms'"))
        with pytest.raises(OperationalError, match="lock timeout"):
            remover.execute(REMOVE)
        remover.rollback()
        # another seeder deciding about the same image does not wait
        with Session(engine) as other:
            other.execute(text("SET LOCAL lock_timeout = '300ms'"))
            assert link_state(other, 1, "f8", "https://a.example/third", lock=True)[0] == "free"
        seed.commit()
        assert remover.execute(REMOVE).rowcount == 2
        remover.commit()
    assert _links_of_one(engine) == [True, True]


def test_a_removal_under_way_is_waited_for_and_seen(filled: tuple[str, Engine]) -> None:
    """The removal came first and commits while the seed waits: no link is
    written, though the seed's session had read the link live."""
    url, engine = filled
    assert _migrate(url, "upgrade", "head").returncode == 0
    with Session(engine) as seed, engine.connect() as remover, ThreadPoolExecutor(1) as pool:
        assert link_state(seed, 1, "f9", ELSEWHERE.url or "")[0] == "free"  # as it stood
        in_session = seed.execute(
            select(FigureGallery).where(FigureGallery.image_id == 1)
        ).scalars()
        as_it_stood = list(in_session)  # kept, so the session has it still
        remover.execute(REMOVE)
        decided = pool.submit(record_origin, seed, 1, "f9", ELSEWHERE)
        time.sleep(0.5)
        waited = not decided.done()
        remover.commit()
        assert decided.result(timeout=20) == "removed" and waited
        assert as_it_stood[0].deleted_at is not None  # read again, over what the session had
        seed.commit()
    assert _links_of_one(engine) == [True]


def _figure_of_one(engine: Engine) -> str:
    with engine.connect() as conn:
        query = text("SELECT figure_id FROM figure_galleries WHERE image_id = 1")
        return str(conn.execute(query).scalar_one())


def _delete(session: Session, figure: str) -> int:
    """The gallery's delete route, in its own session."""
    return delete_gallery_image(figure, 1, session, None).removed  # type: ignore[arg-type]


def test_a_delete_sees_the_link_a_writer_has_not_committed(filled: tuple[str, Engine]) -> None:
    """The writer's second link is a NEW row: a delete that only waited for
    the first one's lock would never look for it."""
    url, engine = filled
    assert _migrate(url, "upgrade", "head").returncode == 0
    figure = _figure_of_one(engine)
    with Session(engine) as seed, Session(engine) as own, ThreadPoolExecutor(1) as pool:
        assert record_origin(seed, 1, figure, ELSEWHERE) == "free"
        deleted = pool.submit(_delete, own, figure)
        time.sleep(0.5)
        waited = not deleted.done()
        seed.commit()
        assert deleted.result(timeout=20) == 2 and waited
    assert _links_of_one(engine) == [True, True]


def test_a_delete_between_a_writers_look_and_its_link_does_not_deadlock(
    filled: tuple[str, Engine],
) -> None:
    """The insert needs the image row (its foreign key): were it not held
    since the look, the delete would have it and wait for the link."""
    url, engine = filled
    assert _migrate(url, "upgrade", "head").returncode == 0
    figure = _figure_of_one(engine)
    with Session(engine) as seed, Session(engine) as own, ThreadPoolExecutor(1) as pool:
        assert link_state(seed, 1, figure, ELSEWHERE.url or "", lock=True)[0] == "free"
        deleted = pool.submit(_delete, own, figure)
        time.sleep(0.5)
        assert record_origin(seed, 1, figure, ELSEWHERE) == "free"
        seed.commit()
        assert deleted.result(timeout=20) == 2
    assert _links_of_one(engine) == [True, True]


def test_a_writer_waits_for_a_delete_that_has_only_read(filled: tuple[str, Engine]) -> None:
    """The delete knows its links and has marked none yet: the writer must
    not slip one in that it does not know."""
    url, engine = filled
    assert _migrate(url, "upgrade", "head").returncode == 0
    figure = _figure_of_one(engine)
    with Session(engine) as seed, ThreadPoolExecutor(1) as pool:

        def write() -> str:
            state = record_origin(seed, 1, figure, ELSEWHERE)
            seed.commit()
            return state

        class Paused(Session):
            def commit(self) -> None:  # its marks are not flushed yet
                self.writer = pool.submit(write)
                time.sleep(0.5)
                self.waited = not self.writer.done()
                super().commit()

        with Paused(engine, autoflush=False) as own:
            assert _delete(own, figure) == 1
            assert own.writer.result(timeout=20) == "removed" and own.waited
    assert _links_of_one(engine) == [True]


def test_two_seeders_setting_one_class_do_not_deadlock(filled: tuple[str, Engine]) -> None:
    """The second waits for the first and keeps its class; neither holds the
    link in a way the other must wait for before it asks."""
    url, engine = filled
    assert _migrate(url, "upgrade", "head").returncode == 0
    with engine.connect() as conn:
        figure, address = conn.execute(
            text("SELECT figure_id, source_url FROM figure_galleries WHERE image_id = 1")
        ).one()

    def origin(source_class: str) -> ImageOrigin:
        return ImageOrigin(url=address, source="mfc", source_class=source_class)

    with Session(engine) as one, Session(engine) as two, ThreadPoolExecutor(1) as pool:
        for seeder in (one, two):  # each has read the link without a class
            assert link_state(seeder, 1, figure, address)[0] == "own"
        assert record_origin(one, 1, figure, origin("manufacturer_press")) == "own"
        second = pool.submit(record_origin, two, 1, figure, origin("unknown"))
        time.sleep(0.5)
        assert not second.done()
        one.commit()
        assert second.result(timeout=20) == "own"
        two.commit()
    with engine.connect() as conn:
        classes = conn.execute(text("SELECT source_class FROM figure_galleries WHERE image_id = 1"))
        assert list(classes.scalars()) == ["manufacturer_press"]


def test_two_seeders_that_both_read_first_do_not_deadlock(filled: tuple[str, Engine]) -> None:
    """Both have read the link and now ask for its lock: were either holding
    it FOR SHARE, each would wait for the other."""
    url, engine = filled
    assert _migrate(url, "upgrade", "head").returncode == 0
    with engine.connect() as conn:
        figure, address = conn.execute(
            text("SELECT figure_id, source_url FROM figure_galleries WHERE image_id = 1")
        ).one()
    both_have_read = threading.Barrier(2, timeout=10)

    class Seeder(Session):
        def refresh(self, *args: Any, **kwargs: Any) -> None:
            both_have_read.wait()
            super().refresh(*args, **kwargs)

    def seed(source_class: str) -> str:
        with Seeder(engine, autoflush=False) as session:
            origin = ImageOrigin(url=address, source="mfc", source_class=source_class)
            state = record_origin(session, 1, figure, origin)
            session.commit()
            return state

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(seed, ["manufacturer_press", "unknown"])) == ["own", "own"]


def test_it_renders_as_offline_sql(pg_admin_url: str) -> None:  # noqa: F811
    out = _run_alembic("upgrade", f"{BEFORE}:{AFTER}", "--sql", database_url=pg_admin_url)
    assert out.returncode == 0, out.stdout + out.stderr
    build = out.stdout.index("CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS")
    swap = out.stdout.index("ALTER TABLE figure_galleries ADD CONSTRAINT")
    assert out.stdout.index("SET lock_timeout = 0") < build
    assert build < out.stdout.index("SET lock_timeout = '3s'") < swap
    assert swap < out.stdout.index("RESET lock_timeout")
