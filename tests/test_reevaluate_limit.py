"""SHOW-404 B1 and the consecutive-error stop in ``reevaluate_masks``.

Run unattended twice a day (the media-masks-reevaluate CronJob), reevaluate
JUDGES EVERY ROW FIRST, then checks the withdrawal limit, then writes. A
store dropped from MASK_STORE_GRANTS, its list emptied or its name
misspelled turns every mask of that store ``not_granted``: over the limit,
nothing is written (no withdrawal, no restore). A lasting database error
stops the run after a few judgments in a row, and nothing is written."""

from __future__ import annotations

import datetime as dt
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from app.models import ImageMask
from app.object_store import LocalObjectStore
from app.workers import mask_job
from app.workers.mask_job import reevaluate_masks, run_mask_batch
from app.workers.mask_policy import ImageOrigin
from app.workers.mask_seed import seed_clean_image
from app.workers.withdrawal_limit import WithdrawalLimit
from sqlalchemy import Update, event, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from test_mask_job import (  # noqa: F401  (stores_registered: a fixture)
    ITEM,
    OTHER,
    SHOP,
    _masks,
    _Model,
    _photo,
    stores_registered,
)

pytestmark = pytest.mark.usefixtures("stores_registered")


@pytest.fixture()
def store(tmp_path: Path) -> LocalObjectStore:
    return LocalObjectStore(tmp_path / "objects")


#: the configured grants (stores_registered) and three wrong ones
GOOD = {"shop": ["shop.example"], "other": ["other.example"]}
DROPPED = {"other": ["other.example"]}
EMPTIED = {"shop": [], "other": ["other.example"]}
MISSPELLED = {"shopp": ["shop.example"], "other": ["other.example"]}
#: every source revoked: every row is a withdrawal
EVERY_SOURCE = frozenset({"shop", "other", "mfc"})


def _seed(db: Session, store: LocalObjectStore, n: int, url: str, source: str) -> str:
    return seed_clean_image(
        db,
        store,
        _photo((31 + 10 * n, 30, 90), seed=n),
        origins=[ImageOrigin(url=url.format(n=n), source=source)],
        figure_id=f"{source}:{n}",
    ).sha256


def _settle(db: Session, store: LocalObjectStore) -> dict[str, str]:
    """Two shop masks, one other-store mask, one MFC item mask; all ok."""
    shas = {
        "shop1": _seed(db, store, 1, SHOP, "shop"),
        "shop2": _seed(db, store, 2, SHOP, "shop"),
        "other": _seed(db, store, 3, OTHER, "other"),
        "item": _seed(db, store, 4, ITEM, "mfc"),
    }
    run_mask_batch(db, store, backend=_Model(), dry_run=False)
    assert {r.status for r in _masks(db)} == {"ok"}
    return shas


def _state(db: Session) -> list[tuple[int, str, str | None]]:
    db.expire_all()
    return [(r.id, r.status, r.reason) for r in _masks(db)]


class _Writes:
    """Every UPDATE of image_masks the code under test sends."""

    def __init__(self, db: Session) -> None:
        self.engine = db.get_bind()
        self.seen: list[str] = []

    def __enter__(self) -> _Writes:
        event.listen(self.engine, "before_cursor_execute", self._count)
        return self

    def __exit__(self, *_: object) -> None:
        event.remove(self.engine, "before_cursor_execute", self._count)

    def _count(self, conn: Any, cursor: Any, statement: str, *rest: Any) -> None:
        if statement.lstrip().upper().startswith("UPDATE IMAGE_MASKS"):
            self.seen.append(statement)


@pytest.mark.parametrize(
    "grants", [DROPPED, EMPTIED, MISSPELLED], ids=["dropped", "emptied", "misspelled"]
)
@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "apply"])
def test_a_store_missing_from_the_grants_hits_the_limit_and_nothing_is_written(
    db_session: Session, store: LocalObjectStore, grants: dict[str, list[str]], dry_run: bool
) -> None:
    shas = _settle(db_session, store)
    # a withdrawn row that qualifies again: a restore that must not be written either
    row = next(r for r in _masks(db_session) if r.source_sha256 == shas["item"])
    row.status, row.reason = "withdrawn", "no_origin"
    db_session.commit()
    before = _state(db_session)
    with _Writes(db_session) as writes:
        report = reevaluate_masks(
            db_session, dry_run=dry_run, store_grants=grants, limit=WithdrawalLimit()
        )
    assert writes.seen == []
    assert _state(db_session) == before
    assert (report["withdrawn"], report["restored"]) == ([], [])
    assert report["stopped"] == "2 withdrawals is more than 1 % of the 4 rows judged"


def test_under_the_limit_the_run_writes_what_it_judged(
    db_session: Session, store: LocalObjectStore
) -> None:
    shas = _settle(db_session, store)
    limit = WithdrawalLimit(max_count=2, max_percent=50)  # at both: 2 of 4
    report = reevaluate_masks(db_session, dry_run=False, store_grants=DROPPED, limit=limit)
    assert report["stopped"] is None
    assert sorted(report["withdrawn"]) == sorted([shas["shop1"], shas["shop2"]])
    status = {r.source_sha256: (r.status, r.reason) for r in _masks(db_session)}
    assert status[shas["shop1"]] == ("withdrawn", "not_granted")
    assert status[shas["other"]] == ("ok", None)


@pytest.mark.parametrize(("allowed", "written"), [(2, True), (1, False)], ids=["at", "below"])
def test_an_allowance_writes_that_many_and_no_more(
    db_session: Session, store: LocalObjectStore, allowed: int, written: bool
) -> None:
    """The one-run override: exactly the dry run's count passes; left on for a
    later run that would withdraw more, it refuses."""
    _settle(db_session, store)
    before = _state(db_session)
    report = reevaluate_masks(
        db_session, dry_run=False, store_grants=DROPPED, limit=WithdrawalLimit(allowed=allowed)
    )
    assert (len(report["withdrawn"]) == 2) == written
    assert (_state(db_session) != before) == written
    if not written:
        assert report["stopped"] == "2 withdrawals is more than --allow-withdrawals 1"


def test_zero_rows_pass_the_limit(db_session: Session) -> None:
    report = reevaluate_masks(db_session, dry_run=False, limit=WithdrawalLimit())
    assert report == {
        "dry_run": False,
        "withdrawn": [],
        "restored": [],
        "unchanged": 0,
        "errors": [],
        "stopped": None,
        "withdrawal_reasons": {},
    }


def test_the_right_grants_pass_the_limit(db_session: Session, store: LocalObjectStore) -> None:
    _settle(db_session, store)
    report = reevaluate_masks(db_session, dry_run=False, store_grants=GOOD, limit=WithdrawalLimit())
    assert (report["withdrawn"], report["unchanged"], report["stopped"]) == ([], 4, None)


def test_without_a_limit_a_store_command_withdraws_as_before(
    db_session: Session, store: LocalObjectStore
) -> None:
    """revoke-store and restore-store pass no limit: withdrawing a whole store
    is what they are for."""
    shas = _settle(db_session, store)
    report = reevaluate_masks(db_session, dry_run=False, store_grants=DROPPED)
    assert sorted(report["withdrawn"]) == sorted([shas["shop1"], shas["shop2"]])


def _raising(monkeypatch: pytest.MonkeyPatch, fails: Callable[[str], bool]) -> list[str]:
    real = mask_job.mask_row_refusal
    calls: list[str] = []

    def refusal(db: Session, mask: Any, sha256: str, *args: object, **kwargs: object) -> object:
        calls.append(sha256)
        if fails(sha256):
            raise RuntimeError("column figure_galleries.source_class does not exist")
        return real(db, mask, sha256, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mask_job, "mask_row_refusal", refusal)
    return calls


@pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "apply"])
def test_a_lasting_error_stops_the_run_after_a_few_rows_and_writes_nothing(
    db_session: Session,
    store: LocalObjectStore,
    monkeypatch: pytest.MonkeyPatch,
    dry_run: bool,
) -> None:
    """The first row is judged (a withdrawal: every source revoked), then
    every judgment raises: the run stops after MAX_CONSECUTIVE_ERRORS of
    them in a row, never judges the rest, and writes nothing, the judged
    withdrawal included."""
    _settle(db_session, store)
    monkeypatch.setattr(mask_job, "MAX_CONSECUTIVE_ERRORS", 2)
    first = _masks(db_session)[0].source_sha256
    calls = _raising(monkeypatch, lambda sha: sha != first)
    before = _state(db_session)
    with _Writes(db_session) as writes:
        report = reevaluate_masks(db_session, dry_run=dry_run, revoked=EVERY_SOURCE, batch_size=2)
    assert len(calls) == 3  # one judged, two errors in a row, the fourth row never judged
    assert len(report["errors"]) == 2
    assert report["stopped"] == "2 judgments in a row raised RuntimeError: the run stopped"
    assert (report["withdrawn"], report["restored"]) == ([], [])
    assert writes.seen == []
    assert _state(db_session) == before


def test_the_default_stop_is_five_in_a_row() -> None:
    assert mask_job.MAX_CONSECUTIVE_ERRORS == 5


def test_errors_that_are_not_in_a_row_do_not_stop_the_run(
    db_session: Session, store: LocalObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An isolated error (one dropped connection) leaves its row and the run
    goes on: the second and the fourth row raise, two in a row never do."""
    _settle(db_session, store)
    monkeypatch.setattr(mask_job, "MAX_CONSECUTIVE_ERRORS", 2)
    rows = [r.source_sha256 for r in _masks(db_session)]
    bad = {rows[1], rows[3]}
    calls = _raising(monkeypatch, lambda sha: sha in bad)
    report = reevaluate_masks(db_session, dry_run=False, revoked=EVERY_SOURCE)
    assert report["stopped"] is None
    assert len(calls) == 4 + 2  # every row judged, and the two written judged again
    assert report["errors"] == [rows[1], rows[3]]
    assert report["withdrawn"] == [rows[0], rows[2]]
    status = {r.source_sha256: r.status for r in _state_rows(db_session)}
    assert [status[s] for s in rows] == ["withdrawn", "ok", "withdrawn", "ok"]


def test_a_row_held_after_its_judgment_is_not_overwritten(
    db_session: Session, store: LocalObjectStore
) -> None:
    """Writes come after every row is judged, so each one is written only if
    the row still has the status it was judged in: a row held by hand
    meanwhile stays held."""
    shas = _settle(db_session, store)

    def scope(index: int, judge: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        part = judge()
        db_session.execute(
            update(ImageMask)
            .where(ImageMask.source_sha256 == shas["shop1"])
            .values(status="held", reason="full_frame")
        )
        db_session.commit()
        return part

    report = reevaluate_masks(db_session, dry_run=False, store_grants=DROPPED, batch_scope=scope)
    assert (report["withdrawn"], report["unchanged"]) == ([shas["shop2"]], 3)
    status = {r.source_sha256: (r.status, r.reason) for r in _state_rows(db_session)}
    assert status[shas["shop1"]] == ("held", "full_frame")
    assert status[shas["shop2"]] == ("withdrawn", "not_granted")


def test_a_row_that_qualifies_again_before_its_write_is_not_withdrawn(
    db_session: Session, store: LocalObjectStore
) -> None:
    """Each write judges its row again: a store granted again between the
    judgment and the write keeps its masks."""
    shas = _settle(db_session, store)
    grants = dict(DROPPED)

    def scope(index: int, judge: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        part = judge()
        grants.update(GOOD)
        return part

    report = reevaluate_masks(db_session, dry_run=False, store_grants=grants, batch_scope=scope)
    assert (report["withdrawn"], report["unchanged"]) == ([], 4)
    status = {r.source_sha256: r.status for r in _state_rows(db_session)}
    assert (status[shas["shop1"]], status[shas["shop2"]]) == ("ok", "ok")


def test_a_withdrawal_is_written_with_the_refusal_found_at_the_write(
    db_session: Session, store: LocalObjectStore
) -> None:
    """The write re-judges the row: a row still refused is withdrawn with the
    reason that holds when it is written."""
    shas = _settle(db_session, store)
    grants: dict[str, list[str]] = dict(DROPPED)

    def scope(index: int, judge: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        part = judge()
        from app.models import MaskStoreRevocation

        db_session.add(MaskStoreRevocation(source="shop"))
        db_session.commit()
        return part

    report = reevaluate_masks(
        db_session, dry_run=False, store_grants=grants, revoked=None, batch_scope=scope
    )
    assert sorted(report["withdrawn"]) == sorted([shas["shop1"], shas["shop2"]])
    status = {r.source_sha256: (r.status, r.reason) for r in _state_rows(db_session)}
    assert status[shas["shop1"]] == ("withdrawn", "store_revoked")


def test_an_error_at_the_write_leaves_the_row_and_is_counted(
    db_session: Session, store: LocalObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    shas = _settle(db_session, store)
    real = mask_job.mask_row_refusal
    seen: dict[str, int] = {}

    def refusal(db: Session, mask: Any, sha256: str, *args: object, **kwargs: object) -> object:
        seen[sha256] = seen.get(sha256, 0) + 1
        if sha256 == shas["shop1"] and seen[sha256] == 2:  # its second judgment: the write's
            raise RuntimeError("server closed the connection unexpectedly")
        return real(db, mask, sha256, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mask_job, "mask_row_refusal", refusal)
    report = reevaluate_masks(db_session, dry_run=False, store_grants=DROPPED)
    assert report["errors"] == [shas["shop1"]]
    assert report["withdrawn"] == [shas["shop2"]]
    status = {r.source_sha256: r.status for r in _state_rows(db_session)}
    assert (status[shas["shop1"]], status[shas["shop2"]]) == ("ok", "withdrawn")


def test_a_lasting_error_at_the_write_stops_the_writes(
    db_session: Session, store: LocalObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    shas = _settle(db_session, store)
    monkeypatch.setattr(mask_job, "MAX_CONSECUTIVE_ERRORS", 1)
    real = mask_job.mask_row_refusal
    judged: set[str] = set()

    def refusal(db: Session, mask: Any, sha256: str, *args: object, **kwargs: object) -> object:
        if sha256 in judged:  # every write's judgment raises
            raise RuntimeError("terminating connection due to administrator command")
        judged.add(sha256)
        return real(db, mask, sha256, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(mask_job, "mask_row_refusal", refusal)
    report = reevaluate_masks(db_session, dry_run=False, store_grants=DROPPED)
    first_shop = next(
        r.source_sha256
        for r in _masks(db_session)
        if r.source_sha256 in (shas["shop1"], shas["shop2"])
    )
    assert report["stopped"] == "1 judgments in a row raised RuntimeError: the run stopped"
    assert (report["withdrawn"], report["errors"]) == ([], [first_shop])
    assert {r.status for r in _state_rows(db_session)} == {"ok"}


def _state_rows(db: Session) -> list[ImageMask]:
    db.expire_all()
    return _masks(db)


def _failing_updates(
    monkeypatch: pytest.MonkeyPatch, db: Session, fails: Callable[[int], bool], log: list[str]
) -> None:
    """The session's UPDATEs (1-based) for which ``fails`` holds raise what a
    lost connection raises; every UPDATE tried is noted in ``log``."""
    real = db.execute

    def execute(statement: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(statement, Update):
            tried = sum(1 for x in log if x == "update") + 1
            log.append("update")
            if fails(tried):
                raise OperationalError(
                    "UPDATE image_masks",
                    {},
                    Exception("server closed the connection unexpectedly"),
                    connection_invalidated=True,
                )
        return real(statement, *args, **kwargs)

    monkeypatch.setattr(db, "execute", execute)


def test_a_database_error_at_the_update_leaves_the_row_and_is_counted(
    db_session: Session, store: LocalObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CHAL S1: a connection lost between a row's write judgment and its
    UPDATE costs that row, as a judgment error does; the run goes on."""
    shas = _settle(db_session, store)
    shops = [
        r.source_sha256
        for r in _masks(db_session)
        if r.source_sha256 in (shas["shop1"], shas["shop2"])
    ]
    log: list[str] = []
    _failing_updates(monkeypatch, db_session, lambda n: n == 1, log)
    report = reevaluate_masks(db_session, dry_run=False, store_grants=DROPPED)
    assert (report["errors"], report["withdrawn"], report["stopped"]) == (
        [shops[0]],
        [shops[1]],
        None,
    )
    status = {r.source_sha256: r.status for r in _state_rows(db_session)}
    assert (status[shops[0]], status[shops[1]]) == ("ok", "withdrawn")


def test_a_lasting_database_error_at_the_update_stops_the_run_with_its_counts(
    db_session: Session, store: LocalObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first UPDATE commits, then every one fails: the run stops after
    MAX_CONSECUTIVE_ERRORS in a row, says so under ``stopped``, lists the row
    it wrote and never tries the rest."""
    _settle(db_session, store)
    monkeypatch.setattr(mask_job, "MAX_CONSECUTIVE_ERRORS", 2)
    rows = [r.source_sha256 for r in _masks(db_session)]
    log: list[str] = []
    _failing_updates(monkeypatch, db_session, lambda n: n > 1, log)
    report = reevaluate_masks(db_session, dry_run=False, revoked=EVERY_SOURCE)
    assert log == ["update"] * 3  # the fourth row is never tried
    assert report["withdrawn"] == [rows[0]]
    assert report["errors"] == [rows[1], rows[2]]
    assert report["stopped"] == "2 judgments in a row raised OperationalError: the run stopped"
    status = {r.source_sha256: r.status for r in _state_rows(db_session)}
    assert [status[s] for s in rows] == ["withdrawn", "ok", "ok", "ok"]


def test_failed_updates_that_are_not_in_a_row_do_not_stop_the_run(
    db_session: Session, store: LocalObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write that commits ends a run of failed writes (a good judgment
    between them does not): the 2nd and 4th UPDATE fail, two in a row never."""
    _settle(db_session, store)
    monkeypatch.setattr(mask_job, "MAX_CONSECUTIVE_ERRORS", 2)
    rows = [r.source_sha256 for r in _masks(db_session)]
    log: list[str] = []
    _failing_updates(monkeypatch, db_session, lambda n: n in (2, 4), log)
    report = reevaluate_masks(db_session, dry_run=False, revoked=EVERY_SOURCE)
    assert report["stopped"] is None
    assert (report["withdrawn"], report["errors"]) == ([rows[0], rows[2]], [rows[1], rows[3]])
    status = {r.source_sha256: r.status for r in _state_rows(db_session)}
    assert [status[s] for s in rows] == ["withdrawn", "ok", "withdrawn", "ok"]


def test_each_write_is_reported_when_its_row_commits(
    db_session: Session, store: LocalObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CHAL S1: ``on_write`` hears of each row once its UPDATE has committed
    and before the next UPDATE is tried, so the audit line of a row exists
    even when the run dies after it. A failed UPDATE is not reported."""
    shas = _settle(db_session, store)
    row = next(r for r in _masks(db_session) if r.source_sha256 == shas["item"])
    row.status, row.reason = "withdrawn", "no_origin"  # a restore
    db_session.commit()
    log: list[str] = []
    _failing_updates(monkeypatch, db_session, lambda n: n == 2, log)

    def wrote(name: str, sha: str) -> None:
        assert not db_session.in_transaction()  # committed
        log.append(f"{name} {sha}")

    report = reevaluate_masks(db_session, dry_run=False, store_grants=DROPPED, on_write=wrote)
    name = {shas["shop1"]: "withdrawn", shas["shop2"]: "withdrawn", shas["item"]: "restored"}
    order = [r.source_sha256 for r in _masks(db_session) if r.source_sha256 in name]
    assert log == [
        "update",
        f"{name[order[0]]} {order[0]}",
        "update",  # fails: not reported
        "update",
        f"{name[order[2]]} {order[2]}",
    ]
    assert report["errors"] == [order[1]]
    assert sorted(report["withdrawn"] + report["restored"]) == sorted([order[0], order[2]])


def test_a_dry_run_reports_no_write(db_session: Session, store: LocalObjectStore) -> None:
    _settle(db_session, store)
    heard: list[str] = []
    report = reevaluate_masks(
        db_session, store_grants=DROPPED, on_write=lambda name, sha: heard.append(sha)
    )
    assert (len(report["withdrawn"]), heard) == (2, [])


def test_every_row_of_one_run_shares_one_updated_at(
    db_session: Session, store: LocalObjectStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CHAL S6: APPLY's record and undo find a run's rows by the one instant
    they share. A clock that moves on every call: withdrawals and the
    restore still carry the same instant."""
    shas = _settle(db_session, store)
    row = next(r for r in _masks(db_session) if r.source_sha256 == shas["item"])
    row.status, row.reason = "withdrawn", "no_origin"
    db_session.commit()
    start = dt.datetime(2026, 12, 18, 0, 7, tzinfo=dt.UTC)
    ticks: list[dt.datetime] = []

    class _Ticking(dt.datetime):
        @classmethod
        def now(cls, tz: dt.tzinfo | None = None) -> dt.datetime:  # type: ignore[override]
            ticks.append(start + dt.timedelta(seconds=len(ticks)))
            return ticks[-1]

    monkeypatch.setattr(mask_job, "dt", types.SimpleNamespace(datetime=_Ticking, UTC=dt.UTC))
    report = reevaluate_masks(db_session, dry_run=False, store_grants=DROPPED)
    assert (len(report["withdrawn"]), len(report["restored"])) == (2, 1)
    written = {
        r.updated_at.replace(tzinfo=None)
        for r in _state_rows(db_session)
        if r.source_sha256 != shas["other"]
    }
    assert written == {start.replace(tzinfo=None)}
