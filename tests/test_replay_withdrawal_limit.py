"""SHOW-404 B1 in the spine replay: the withdrawals its own judgment makes
(an ``ok`` row the origin now refuses) are HELD until every batch is judged,
then checked against the run's withdrawal limit, then sent. A store dropped
from MASK_STORE_GRANTS (or emptied, or misspelled) would otherwise withdraw
every mask of that store from the spine while the origin pods, still on the
grants they started with, serve them. ``withdrawn`` rows (reevaluate's
decisions, limited there) are sent in their batch as before."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from typing import Any

import grpc
import pytest
from app.config import get_settings
from app.models import FigureGallery, Image, SpineMaskWithdrawal, SpineReportRun
from app.spine import replay as rp
from app.spine.media_client import RetryPolicy, SpineMediaClient, open_channel
from app.workers.withdrawal_limit import WithdrawalLimit
from sqlalchemy import select
from sqlalchemy.orm import Session

from spine_fakes import FakeSpine, seed_copy, serve

GRANTS = {"gkloot": ["www.gkloot.com"], "amiami": ["img.amiami.com"]}
DROPPED = {"amiami": ["img.amiami.com"]}
START = dt.datetime(2026, 12, 15, 21, 0, tzinfo=dt.UTC)


def _grants(monkeypatch: pytest.MonkeyPatch, grants: dict[str, list[str]]) -> None:
    monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps(grants))
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MASK_STORE_REVOKED", "[]")
    monkeypatch.setenv("MASK_MFC_OFFICIAL_GALLERY", "true")
    _grants(monkeypatch, GRANTS)
    yield
    get_settings.cache_clear()


@pytest.fixture()
def spine() -> Iterator[tuple[FakeSpine, str]]:
    fake = FakeSpine()
    with serve(fake) as url:
        yield fake, url


def _store_copy(db: Session, tag: str) -> dict[str, Any]:
    """A copy whose only origin is a gkloot listing photo (its own mask bytes)."""
    seeded = seed_copy(db, tag, masks=(("mask-v1", "ok", tag),), origins=False)
    image = db.execute(select(Image).where(Image.sha256 == seeded["origin"])).scalar_one()
    db.add(
        FigureGallery(
            figure_id=f"gk-{tag}",
            source_url=f"https://www.gkloot.com/p/{tag}.jpg",
            image_id=image.id,
            source="gkloot",
        )
    )
    db.commit()
    return seeded


def _seeded(db: Session, fake: FakeSpine) -> dict[str, dict[str, Any]]:
    """Three MFC item copies and two gkloot copies, every mask ok, all of
    them published by a first run under the right grants."""
    copies = {t: seed_copy(db, t, masks=(("mask-v1", "ok", t),)) for t in ("a", "b", "c")}
    copies |= {t: _store_copy(db, t) for t in ("g1", "g2")}
    for c in copies.values():
        fake.depict(c["origin"])
    code, _ = _run(db, fake.url)
    assert code == rp.EXIT_DONE
    assert all(fake.published(c["masks"][0]) for c in copies.values())
    return copies


def _run(db: Session, url: str, **config: Any) -> tuple[int, list[dict[str, Any]]]:
    lines: list[dict[str, Any]] = []
    code = rp.run_replay(
        db,
        rp.ReplayConfig(**config),
        connect=lambda: SpineMediaClient(
            open_channel(url),
            policy=RetryPolicy(max_attempts=2, initial_backoff=0.01),
            sleep=lambda s: None,
        ),
        emit=lines.append,
        now=lambda: START,
    )
    return code, lines


def _event(lines: list[dict[str, Any]], name: str) -> dict[str, Any]:
    (line,) = (x for x in lines if x["event"] == name)
    return line


def _gkloot(copies: dict[str, dict[str, Any]]) -> list[str]:
    return [copies[t]["masks"][0] for t in ("g1", "g2")]


@pytest.mark.parametrize("restart", [False, True])
def test_a_dropped_store_over_the_limit_sends_no_withdrawal(
    db_session: Session,
    spine: tuple[FakeSpine, str],
    monkeypatch: pytest.MonkeyPatch,
    restart: bool,
) -> None:
    fake, url = spine
    fake.url = url  # type: ignore[attr-defined]
    copies = _seeded(db_session, fake)
    _grants(monkeypatch, DROPPED)
    fake.calls.clear()
    code, lines = _run(db_session, url, withdrawal_limit=WithdrawalLimit(), restart=restart)
    assert code == rp.EXIT_REFUSED
    assert fake.sent("WithdrawMask") == []
    assert all(fake.published(m) for m in _gkloot(copies))
    assert db_session.execute(select(SpineMaskWithdrawal)).scalars().all() == []
    limit = _event(lines, "withdrawal_limit")
    assert (limit["withdrawals"], limit["judged"], limit["allowed"]) == (2, 5, None)
    assert limit["refused"] == "2 withdrawals is more than 1 % of the 5 rows judged"
    ledger = (
        db_session.execute(select(SpineReportRun).order_by(SpineReportRun.id.desc()))
        .scalars()
        .first()
    )
    assert ledger is not None
    assert (ledger.status, ledger.counts["WithdrawMask.refused.withdrawal_limit"]) == ("done", 2)
    assert _event(lines, "done")["exit"] == rp.EXIT_REFUSED
    # the rest of the run did its work: every other mask reported again
    assert all(fake.published(copies[t]["masks"][0]) for t in ("a", "b", "c"))


def test_an_allowance_sends_them_after_the_last_batch_with_the_runs_instant(
    db_session: Session, spine: tuple[FakeSpine, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, url = spine
    fake.url = url  # type: ignore[attr-defined]
    copies = _seeded(db_session, fake)
    _grants(monkeypatch, DROPPED)
    fake.calls.clear()
    code, lines = _run(db_session, url, withdrawal_limit=WithdrawalLimit(allowed=2))
    assert code == rp.EXIT_DONE
    assert not any(fake.published(m) for m in _gkloot(copies))
    sent = fake.sent("WithdrawMask")
    assert sorted(w.mask_sha256.hex() for w in sent) == sorted(_gkloot(copies))
    # an ok row's withdrawal is as of the run's start, never the row's own instant
    assert {(w.reason, w.withdrawn_at) for w in sent} == {
        ("not_granted", "2026-12-15T21:00:00.000000Z")
    }
    # every WithdrawMask came after the last batch's other calls
    rpcs = [name for name, _ in fake.calls]
    assert rpcs[-2:] == ["WithdrawMask", "WithdrawMask"]
    assert "WithdrawMask" not in rpcs[:-2]
    limit = _event(lines, "withdrawal_limit")
    assert (limit["withdrawals"], limit["allowed"], limit["refused"]) == (2, 2, None)
    (held,) = (x for x in lines if x["event"] == "batch" and x["withdrawals"])
    assert (held["WithdrawMask"]["calls"], held["origins"], held["copies_due"]) == (2, 0, 0)
    recorded = db_session.execute(select(SpineMaskWithdrawal.mask_sha256)).scalars().all()
    assert sorted(recorded) == sorted(_gkloot(copies))


@pytest.mark.parametrize(
    ("limit", "sent"),
    [
        (WithdrawalLimit(max_count=2, max_percent=40), 2),  # at both: 2 of 5 is 40 %
        (WithdrawalLimit(max_count=1, max_percent=100), 0),  # above the count
        (WithdrawalLimit(max_count=2, max_percent=39), 0),  # above the share
        (WithdrawalLimit(allowed=1), 0),  # an allowance left on, one short
    ],
    ids=["at", "count", "share", "allowance-left-on"],
)
def test_the_limit_at_and_above_it(
    db_session: Session,
    spine: tuple[FakeSpine, str],
    monkeypatch: pytest.MonkeyPatch,
    limit: WithdrawalLimit,
    sent: int,
) -> None:
    fake, url = spine
    fake.url = url  # type: ignore[attr-defined]
    _seeded(db_session, fake)
    _grants(monkeypatch, DROPPED)
    fake.calls.clear()
    code, _ = _run(db_session, url, withdrawal_limit=limit)
    assert len(fake.sent("WithdrawMask")) == sent
    assert code == (rp.EXIT_DONE if sent else rp.EXIT_REFUSED)


def test_withdrawn_rows_are_sent_in_their_batch_and_do_not_count(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    """reevaluate's own withdrawals (limited by it) are not the replay's
    judgment: sent as before, whatever the limit."""
    fake, url = spine
    w = seed_copy(db_session, "w", masks=(("mask-v1", "withdrawn", "w"),))
    a = seed_copy(db_session, "a")
    for c in (w, a):
        fake.depict(c["origin"])
    code, lines = _run(db_session, url, withdrawal_limit=WithdrawalLimit(allowed=0))
    assert code == rp.EXIT_DONE
    assert [x.mask_sha256.hex() for x in fake.sent("WithdrawMask")] == w["masks"]
    assert _event(lines, "withdrawal_limit")["withdrawals"] == 0


def test_zero_rows_pass_the_limit(db_session: Session, spine: tuple[FakeSpine, str]) -> None:
    fake, url = spine
    code, lines = _run(db_session, url, withdrawal_limit=WithdrawalLimit())
    assert code == rp.EXIT_DONE
    limit = _event(lines, "withdrawal_limit")
    assert (limit["withdrawals"], limit["judged"], limit["refused"]) == (0, 0, None)


@pytest.mark.parametrize(("allowed", "code"), [(None, rp.EXIT_REFUSED), (2, rp.EXIT_DONE)])
def test_a_dry_run_says_what_the_limit_would_do(
    db_session: Session,
    spine: tuple[FakeSpine, str],
    monkeypatch: pytest.MonkeyPatch,
    allowed: int | None,
    code: int,
) -> None:
    fake, url = spine
    fake.url = url  # type: ignore[attr-defined]
    copies = _seeded(db_session, fake)
    _grants(monkeypatch, DROPPED)
    got, lines = _run(
        db_session, url, dry_run=True, withdrawal_limit=WithdrawalLimit(allowed=allowed)
    )
    assert got == code
    would = [
        x["mask_sha256"]
        for x in lines
        if x["event"] == "would_send" and x["rpc"] == "WithdrawMask" and not x["restore"]
    ]
    assert sorted(would) == (sorted(_gkloot(copies)) if allowed else [])
    assert _event(lines, "withdrawal_limit")["withdrawals"] == 2
    assert _event(lines, "done")["exit"] == code


def test_a_spine_down_while_sending_them_stops_the_run(
    db_session: Session, spine: tuple[FakeSpine, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, url = spine
    fake.url = url  # type: ignore[attr-defined]
    _seeded(db_session, fake)
    _grants(monkeypatch, DROPPED)
    fake.fail("WithdrawMask", *[grpc.StatusCode.UNAVAILABLE] * 4)
    code, lines = _run(db_session, url, withdrawal_limit=WithdrawalLimit(allowed=2))
    assert code == rp.EXIT_STOPPED
    (held,) = (x for x in lines if x["event"] == "batch" and x["withdrawals"])
    assert _event(lines, "stopped")["batch"] == held["batch"]
    ledger = db_session.execute(select(SpineReportRun)).scalars().all()[-1]
    assert ledger.status == "running"  # a rerun resumes it


def test_without_a_limit_the_library_sends_them_in_their_batch(
    db_session: Session, spine: tuple[FakeSpine, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The library's default (no limit) is unchanged; mm-report always
    passes one (app.cli.mask_report)."""
    fake, url = spine
    fake.url = url  # type: ignore[attr-defined]
    copies = _seeded(db_session, fake)
    _grants(monkeypatch, DROPPED)
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE
    assert not any(fake.published(m) for m in _gkloot(copies))
    assert [x for x in lines if x["event"] == "withdrawal_limit"] == []
