"""MMREPORT-DELTA (U2): the replay sends a published mask only when the media
DB holds no record that the spine acked it (``spine_mask_acks``, written only
after an OK ack), when this run reported its copy's derivative, when its copy
falls in the run's rolling 1/14 shard, or on a ``--full`` run. Withdrawals and
restores are sent every run, as before. Driven against the stateful fake
spine over real gRPC (tests/spine_fakes.py)."""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterator
from typing import Any

import grpc
import pytest
from app.models import Image, ImageMask, PublicObject, SpineMaskAck, SpineReportRun
from app.spine import replay as rp
from app.spine.media_client import RetryPolicy, SpineMediaClient, open_channel
from sqlalchemy import event, select
from sqlalchemy.orm import Session

from spine_fakes import AT, GROUND, FakeSpine, seed_copy, serve, sha
from test_spine_replay import Clock, _batches, _run, _total

C = grpc.StatusCode
SHARDS = 14
#: Copies d0..d79: two fall in shard 1 (d0..d39 have none, so 40 proved nothing).
MANY = 80


@pytest.fixture()
def spine() -> Iterator[tuple[FakeSpine, str]]:
    fake = FakeSpine()
    with serve(fake) as url:
        yield fake, url


def shard(copy: str) -> int:
    return int(copy[:2], 16) % SHARDS


def _tag(avoid: set[int], prefix: str = "t") -> str:
    """A seed tag whose clean copy falls in no shard of ``avoid``."""
    return next(
        f"{prefix}{i}" for i in range(1000) if shard(sha(f"clean:{prefix}{i}")) not in avoid
    )


def _acks(db: Session) -> dict[tuple[str, str], SpineMaskAck]:
    db.expire_all()
    rows = db.execute(select(SpineMaskAck)).scalars()
    return {(a.source_sha256, a.pipeline_version): a for a in rows}


def _runs(db: Session) -> list[SpineReportRun]:
    db.expire_all()
    return list(db.execute(select(SpineReportRun).order_by(SpineReportRun.id)).scalars())


def _sent(fake: FakeSpine, start: int = 0) -> list[str]:
    return [m.derivative_sha256.hex() for m in fake.sent("ReportMask")[start:]]


def _seed(db: Session, fake: FakeSpine | None, n: int, prefix: str = "d") -> list[dict[str, Any]]:
    copies = [seed_copy(db, f"{prefix}{i}") for i in range(n)]
    if fake is not None:
        for c in copies:
            fake.depict(c["origin"])
    return copies


def _add_mask(db: Session, clean: str, version: str, mask_tag: str) -> str:
    """An ``ok`` mask row ``version`` of ``clean`` with its public object."""
    mask_sha = sha(f"mask:{mask_tag}")
    db.add(
        PublicObject(
            sha256=mask_sha,
            kind="mask",
            mime="image/png",
            bytes=5,
            width=100,
            height=200,
            storage_key=f"d/{mask_sha}",
            created_at=AT,
        )
    )
    db.add(
        ImageMask(
            source_sha256=clean,
            pipeline_version=version,
            status="ok",
            mask_sha256=mask_sha,
            masked_thumbhash="CQgHBgUEAwIBAA==",
            masked_dominant_color="#445566",
            created_at=AT,
            updated_at=AT,
            **GROUND,
        )
    )
    db.commit()
    return mask_sha


def _plan(lines: list[dict[str, Any]]) -> dict[str, Any]:
    return next(line for line in lines if line["event"] == "plan")


# ---------------------------------------------------------------------------
# A9, A1: the first run seeds the acks; the next sends only its shard
# ---------------------------------------------------------------------------


def test_a_first_run_on_an_empty_ack_table_sends_every_mask_and_seeds_the_acks(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, 6)
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE
    assert sorted(_sent(fake)) == sorted(c["clean"] for c in copies)
    run = _runs(db_session)[0]
    acks = _acks(db_session)
    assert set(acks) == {(c["clean"], "mask-v1") for c in copies}
    for c in copies:
        ack = acks[(c["clean"], "mask-v1")]
        assert ack.mask_sha256 == c["masks"][0] and ack.run_id == run.id
        assert ack.acked_at is not None
    assert run.full_shard == 0
    assert run.counts["ReportMask.acked_now"] == 6 and run.counts["ReportMask.skipped"] == 0
    assert _plan(lines)["acks_known"] == 0


def test_a_second_run_on_unchanged_data_sends_only_its_shards_masks(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, MANY)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    before = len(fake.sent("ReportMask"))
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE
    run = _runs(db_session)[-1]
    assert run.full_shard == 1
    want = sorted(c["clean"] for c in copies if shard(c["clean"]) == 1)
    assert want, "the fixture has a copy in shard 1"
    assert sorted(_sent(fake, before)) == want
    assert _total(lines, "ReportMask", "skipped") == MANY - len(want)
    assert _total(lines, "ReportMask", "stored") == 0
    assert run.counts["ReportMask.skipped"] == MANY - len(want)
    assert run.counts["ReportMask.calls"] == len(want)


# ---------------------------------------------------------------------------
# A2: an ack row only after an OK ack
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "exit_code"),
    [(C.INVALID_ARGUMENT, rp.EXIT_REFUSED), (C.PERMISSION_DENIED, rp.EXIT_STOPPED)],
)
def test_an_ack_row_is_written_only_after_an_ok_ack(
    db_session: Session,
    spine: tuple[FakeSpine, str],
    status: grpc.StatusCode,
    exit_code: int,
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    fake.depict(a["origin"])
    fake.fail("ReportMask", status)
    code, _ = _run(db_session, url)
    assert code == exit_code
    assert len(fake.sent("ReportMask")) == 1  # the spine was asked, and said no
    assert _acks(db_session) == {}


# ---------------------------------------------------------------------------
# A3: orphans and R2
# ---------------------------------------------------------------------------


def test_an_orphan_gets_no_ack_and_is_resent_every_run_until_it_lands(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")  # the spine never captured its original
    for _ in range(2):
        code, lines = _run(db_session, url)
        assert code == rp.EXIT_DONE
        assert _batches(lines)[0]["ReportMask"]["orphan"] == 1
        assert _acks(db_session) == {}
    assert len(fake.sent("ReportMask")) == 2
    fake.depict(a["origin"])  # now it is captured: this run leases and reports it
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE and fake.published(a["masks"][0])
    assert _acks(db_session)[(a["clean"], "mask-v1")].mask_sha256 == a["masks"][0]
    runs = _runs(db_session)
    assert runs[0].counts["ReportMask.orphan"] == 1
    assert runs[0].counts["ReportMask.unregistered"] == 0  # recorded, even at 0
    assert runs[-1].counts["ReportMask.orphan"] == 0


def test_a_copy_whose_derivative_this_run_reported_has_its_acked_masks_sent(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, _tag({1}, "r"))
    b = seed_copy(db_session, _tag({1, shard(a["clean"])}, "s"))
    fake.depict(a["origin"])
    fake.depict(b["origin"])
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    before = len(fake.sent("ReportMask"))
    fake.depict(a["origin"])  # a new capture of a's picture: run 2 reports a's derivative
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE and _runs(db_session)[-1].full_shard == 1
    assert _sent(fake, before) == [a["clean"]]
    assert _total(lines, "ReportMask", "skipped") == 1  # b's
    assert (
        _total(lines, "ReportMask", "stored") == 0 and _total(lines, "ReportMask", "matched") == 1
    )


# ---------------------------------------------------------------------------
# A4: what did not land gets no ack and goes again
# ---------------------------------------------------------------------------


def test_an_unregistered_mask_gets_no_ack_ends_1_and_lands_next_run(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    fake.depict(a["origin"])
    fake.fail("ReportMask", C.FAILED_PRECONDITION, C.FAILED_PRECONDITION)
    code, lines = _run(db_session, url, attempts=2)
    assert code == rp.EXIT_REFUSED
    assert _batches(lines)[0]["ReportMask"]["unregistered"] == 1
    assert _acks(db_session) == {}
    before = len(fake.sent("ReportMask"))
    code, _ = _run(db_session, url)
    assert code == rp.EXIT_DONE
    assert _sent(fake, before) == [a["clean"]]
    assert (a["clean"], "mask-v1") in _acks(db_session)


def test_a_refused_mask_gets_no_ack_ends_1_and_goes_again_next_run(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    fake.depict(a["origin"])
    fake.fail("ReportMask", C.INVALID_ARGUMENT)
    assert _run(db_session, url)[0] == rp.EXIT_REFUSED
    assert _acks(db_session) == {}
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    assert _sent(fake) == [a["clean"], a["clean"]]
    assert (a["clean"], "mask-v1") in _acks(db_session)


def test_a_locally_refused_mask_gets_no_ack_and_is_tried_every_run(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    fake.depict(a["origin"])
    row = db_session.execute(select(ImageMask)).scalar_one()
    row.box_top_frac = None
    db_session.commit()
    for _ in range(2):
        code, lines = _run(db_session, url)
        assert code == rp.EXIT_REFUSED
        assert _batches(lines)[0]["local"]["refused"] == {"box_top_frac": 1}
        assert _acks(db_session) == {}
    row.box_top_frac = GROUND["box_top_frac"]
    db_session.commit()
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    assert _sent(fake) == [a["clean"]]
    assert (a["clean"], "mask-v1") in _acks(db_session)


def test_an_objectless_mask_gets_no_ack_and_ends_1_every_run(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    fake.depict(a["origin"])
    db_session.delete(db_session.get(PublicObject, a["masks"][0]))
    db_session.commit()
    for _ in range(2):
        code, lines = _run(db_session, url)
        assert code == rp.EXIT_REFUSED
        assert _batches(lines)[0]["local"]["refused"] == {"mask_object": 1}
    assert fake.sent("ReportMask") == [] and _acks(db_session) == {}


# ---------------------------------------------------------------------------
# A5: a stop or a killed pod acks only what landed; the shard holds
# ---------------------------------------------------------------------------


def test_a_run_stopped_mid_batch_acks_what_landed_and_its_resume_sends_the_rest(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, 2)
    first, second = sorted(c["clean"] for c in copies)
    fake.fail("ReportMask", None, C.PERMISSION_DENIED)  # the second mask's call is fatal
    clock = Clock()
    code, _ = _run(db_session, url, clock=clock)
    assert code == rp.EXIT_STOPPED
    assert set(_acks(db_session)) == {(first, "mask-v1")}
    stopped = _runs(db_session)[0]
    assert stopped.status == "running" and stopped.full_shard == 0
    fake.held.clear()
    code, _ = _run(db_session, url, clock=clock)
    assert code == rp.EXIT_DONE
    runs = _runs(db_session)
    assert [(r.id, r.status, r.full_shard) for r in runs] == [(stopped.id, "done", 0)]
    resent = [first] if shard(first) == 0 else []
    assert _sent(fake) == [first, second, *sorted([second, *resent])]
    assert set(_acks(db_session)) == {(first, "mask-v1"), (second, "mask-v1")}
    _run(db_session, url, clock=clock)
    assert _runs(db_session)[-1].full_shard == 1  # advanced once, by the done run


class _PodKilled(BaseException):
    """The pod is killed: nothing after it runs, nothing uncommitted survives."""


class _KilledAtMask(SpineMediaClient):
    """The pod dies right after the spine acked the ``kill_at``-th mask."""

    def __init__(self, *args: Any, kill_at: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kill_at = kill_at
        self.masks = 0

    def report_mask(self, *args: Any, **kwargs: Any) -> Any:
        self.masks += 1
        out = super().report_mask(*args, **kwargs)
        if self.masks == self.kill_at:
            raise _PodKilled
        return out


def _run_with(
    db: Session, url: str, client: Callable[[grpc.Channel], SpineMediaClient], clock: Clock
) -> int:
    return rp.run_replay(
        db,
        rp.ReplayConfig(),
        connect=lambda: client(open_channel(url)),
        emit=lambda _line: None,
        now=clock,
        sleep=clock.sleep,
    )


def test_a_pod_killed_after_an_ack_leaves_no_ack_row_and_its_rerun_resends(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, 2)
    clock = Clock()
    policy = RetryPolicy(max_attempts=1)
    with pytest.raises(_PodKilled):
        _run_with(db_session, url, lambda ch: _KilledAtMask(ch, kill_at=2, policy=policy), clock)
    db_session.rollback()  # the pod's uncommitted work is gone
    assert len(fake.sent("ReportMask")) == 2
    assert _acks(db_session) == {}  # the batch never committed: over-send, never skip
    killed = _runs(db_session)[0]
    assert killed.status == "running" and killed.full_shard == 0
    fake.held.clear()
    assert _run_with(db_session, url, lambda ch: SpineMediaClient(ch, policy=policy), clock) == 0
    assert len(fake.sent("ReportMask")) == 4
    assert set(_acks(db_session)) == {(c["clean"], "mask-v1") for c in copies}
    assert [(r.id, r.status, r.full_shard) for r in _runs(db_session)] == [(killed.id, "done", 0)]


# ---------------------------------------------------------------------------
# A6: withdrawals and restores, every run, as upstream
# ---------------------------------------------------------------------------


def test_withdrawals_and_restores_are_sent_every_run_as_before(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    b = seed_copy(db_session, "b", masks=(("mask-v1", "ok", "mb"),))
    fake.depict(a["origin"])
    fake.depict(b["origin"])
    per_run: list[tuple[int, int]] = []

    def run() -> None:
        code, lines = _run(db_session, url)
        assert code == rp.EXIT_DONE
        per_run.append(
            (_total(lines, "WithdrawMask", "calls"), _total(lines, "RestoreMask", "calls"))
        )

    run()  # both published, both acked
    row = db_session.execute(
        select(ImageMask).where(ImageMask.source_sha256 == a["clean"])
    ).scalar_one()
    row.status, row.reason = "withdrawn", "store_revoked"  # masks reevaluate
    img = db_session.execute(select(Image).where(Image.sha256 == b["origin"])).scalar_one()
    img.deleted_at = AT  # the image is deleted: its copy dies
    db_session.commit()
    run()
    assert not fake.published(a["masks"][0]) and not fake.published(b["masks"][0])
    run()
    row.status, row.reason = "ok", None  # republished
    db_session.commit()
    run()
    assert fake.published(a["masks"][0])
    run()
    # (withdraw calls, restore calls) per run; the same scenario at upstream
    # a72acd4 gives the same list (report: A6 diff)
    assert per_run == [(0, 0), (2, 0), (2, 0), (1, 1), (1, 0)]


# ---------------------------------------------------------------------------
# A7: a new version or new bytes go once
# ---------------------------------------------------------------------------


def test_a_new_pipeline_version_or_new_bytes_for_an_acked_mask_are_sent_once(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, _tag({1, 2, 3, 4}))
    fake.depict(a["origin"])
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    v2 = _add_mask(db_session, a["clean"], "mask-v2", "a-v2")
    start = len(fake.sent("ReportMask"))
    assert _run(db_session, url)[0] == rp.EXIT_DONE  # shard 1
    assert [m.pipeline_version for m in fake.sent("ReportMask")[start:]] == ["mask-v2"]
    assert _acks(db_session)[(a["clean"], "mask-v2")].mask_sha256 == v2
    start = len(fake.sent("ReportMask"))
    assert _run(db_session, url)[0] == rp.EXIT_DONE  # shard 2
    assert _sent(fake, start) == []

    new_bytes = sha("mask:a-v1-new")
    db_session.add(
        PublicObject(
            sha256=new_bytes,
            kind="mask",
            mime="image/png",
            bytes=5,
            width=100,
            height=200,
            storage_key=f"d/{new_bytes}",
            created_at=AT,
        )
    )
    row = db_session.execute(
        select(ImageMask).where(ImageMask.pipeline_version == "mask-v1")
    ).scalar_one()
    row.mask_sha256 = new_bytes
    db_session.commit()
    start = len(fake.sent("ReportMask"))
    code, lines = _run(db_session, url)  # shard 3
    assert code == rp.EXIT_DONE
    sent = fake.sent("ReportMask")[start:]
    assert [(m.pipeline_version, m.mask_sha256.hex()) for m in sent] == [("mask-v1", new_bytes)]
    assert _acks(db_session)[(a["clean"], "mask-v1")].mask_sha256 == new_bytes
    start = len(fake.sent("ReportMask"))
    assert _run(db_session, url)[0] == rp.EXIT_DONE  # shard 4
    assert _sent(fake, start) == []


# ---------------------------------------------------------------------------
# A8: the rolling shard
# ---------------------------------------------------------------------------


def test_fourteen_done_runs_resend_every_published_mask_once(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, 30)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    start = len(fake.sent("ReportMask"))
    for _ in range(SHARDS):
        assert _run(db_session, url)[0] == rp.EXIT_DONE
    assert [r.full_shard for r in _runs(db_session)] == [0, *range(1, SHARDS), 0]
    assert sorted(_sent(fake, start)) == sorted(c["clean"] for c in copies)


def test_a_stopped_run_keeps_its_shard_and_a_restart_repeats_it(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    _seed(db_session, fake, 2)
    clock = Clock()
    assert _run(db_session, url, clock=clock)[0] == rp.EXIT_DONE  # shard 0
    fake.fail("LeasePendingImages", C.PERMISSION_DENIED)
    assert _run(db_session, url, clock=clock)[0] == rp.EXIT_STOPPED  # shard 1, running
    assert _run(db_session, url, clock=clock)[0] == rp.EXIT_DONE  # resumed: still 1
    fake.fail("LeasePendingImages", C.PERMISSION_DENIED)
    assert _run(db_session, url, clock=clock)[0] == rp.EXIT_STOPPED  # shard 2, running
    assert _run(db_session, url, clock=clock, restart=True)[0] == rp.EXIT_DONE
    assert _run(db_session, url, clock=clock)[0] == rp.EXIT_DONE
    assert [(r.status, r.full_shard) for r in _runs(db_session)] == [
        ("done", 0),
        ("done", 1),
        ("abandoned", 2),
        ("done", 2),  # the restart repeats the abandoned run's shard
        ("done", 3),
    ]


def test_a_running_row_the_old_image_left_resumes_as_a_full_run(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, 20)
    assert _run(db_session, url)[0] == rp.EXIT_DONE  # shard 0, acks seeded
    legacy = SpineReportRun(status="running", counts={}, batch_size=200, started_at=AT)
    db_session.add(legacy)  # killed before the repin: no full_shard
    db_session.commit()
    start = len(fake.sent("ReportMask"))
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE and _plan(lines)["full"] is True
    assert sorted(_sent(fake, start)) == sorted(c["clean"] for c in copies)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    assert [r.full_shard for r in _runs(db_session)] == [0, None, 1]


# ---------------------------------------------------------------------------
# A9: --full
# ---------------------------------------------------------------------------


def test_a_full_run_sends_everything_and_does_not_advance_the_shard(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, 20)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    start = len(fake.sent("ReportMask"))
    code, lines = _run(db_session, url, full=True)
    assert code == rp.EXIT_DONE
    assert sorted(_sent(fake, start)) == sorted(c["clean"] for c in copies)
    plan = _plan(lines)
    assert plan["full"] is True and plan["full_shard"] is None
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    assert [r.full_shard for r in _runs(db_session)] == [0, None, 1]


# ---------------------------------------------------------------------------
# A10: the dry run
# ---------------------------------------------------------------------------


def test_a_dry_run_applies_the_skips_and_writes_nothing(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, MANY)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    acks = {k: (a.mask_sha256, a.acked_at, a.run_id) for k, a in _acks(db_session).items()}
    runs = [(r.id, r.status, r.full_shard) for r in _runs(db_session)]

    code, lines = _run(db_session, None, dry_run=True)
    assert code == rp.EXIT_DONE
    want = sorted(c["clean"] for c in copies if shard(c["clean"]) == 1)
    assert want, "the fixture has a copy in shard 1"
    would = [w["derivative_sha256"] for w in lines if w.get("rpc") == "ReportMask"]
    assert sorted(would) == want
    assert _plan(lines)["full_shard"] == 1
    assert _total(lines, "ReportMask", "skipped") == MANY - len(want)

    code, lines = _run(db_session, None, dry_run=True, full=True)
    assert code == rp.EXIT_DONE
    assert len([w for w in lines if w.get("rpc") == "ReportMask"]) == MANY
    assert {k: (a.mask_sha256, a.acked_at, a.run_id) for k, a in _acks(db_session).items()} == acks
    assert [(r.id, r.status, r.full_shard) for r in _runs(db_session)] == runs


def test_a_dry_run_beside_an_unfinished_run_uses_that_runs_shard(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    _seed(db_session, fake, 2)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    db_session.add(
        SpineReportRun(status="running", counts={}, batch_size=200, started_at=AT, full_shard=7)
    )
    db_session.commit()
    _, lines = _run(db_session, None, dry_run=True)
    assert _plan(lines)["full_shard"] == 7 and _plan(lines)["full"] is False
    _, lines = _run(db_session, None, dry_run=True, restart=True)
    assert _plan(lines)["full_shard"] == 1  # a restart would recompute from the done runs


# ---------------------------------------------------------------------------
# A11: the lease walk and derivative reports are unchanged
# ---------------------------------------------------------------------------


def test_the_lease_walk_and_derivative_reports_are_unchanged_on_a_delta_run(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, 6)
    assert _run(db_session, url, batch_size=2)[0] == rp.EXIT_DONE
    first = [sorted(r.origin_sha256) for r in fake.sent("LeasePendingImages")]
    assert len(fake.sent("ReportDerivative")) == 6
    for c in copies:
        fake.depict(c["origin"])
    start = len(fake.sent("LeasePendingImages"))
    assert _run(db_session, url, batch_size=2)[0] == rp.EXIT_DONE
    assert [sorted(r.origin_sha256) for r in fake.sent("LeasePendingImages")[start:]] == first
    assert len(fake.sent("ReportDerivative")) == 12


# ---------------------------------------------------------------------------
# A13: one restore read per detail chunk
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("chunk", "reads"), [(500, 1), (2, 3)])
def test_the_restore_check_is_one_query_per_detail_chunk(
    db_session: Session,
    spine: tuple[FakeSpine, str],
    monkeypatch: pytest.MonkeyPatch,
    chunk: int,
    reads: int,
) -> None:
    _, url = spine
    _seed(db_session, None, 6)
    monkeypatch.setattr(rp, "DETAIL_CHUNK", chunk)
    statements: list[str] = []

    def count(_conn: Any, _cursor: Any, statement: str, *_args: Any) -> None:
        if "spine_mask_withdrawals" in statement:
            statements.append(statement)

    engine = db_session.get_bind()
    event.listen(engine, "before_cursor_execute", count)
    try:
        assert _run(db_session, url)[0] == rp.EXIT_DONE
    finally:
        event.remove(engine, "before_cursor_execute", count)
    assert len(statements) == reads  # upstream: one per published mask (6)


# ---------------------------------------------------------------------------
# A16: the log lines
# ---------------------------------------------------------------------------

#: The keys upstream a72acd4's lines carry.
UPSTREAM_PLAN = {
    "event", "run", "dry_run", "originals", "live_copies", "published_masks", "batches", "cursor",
}  # fmt: skip
UPSTREAM_MASK = {
    "calls",
    "ok",
    "stored",
    "matched",
    "warnings",
    "refused",
    "unregistered",
    "orphan",
}


def test_the_log_lines_carry_the_delta_counts_and_no_new_sha(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    copies = _seed(db_session, fake, MANY)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE
    plan = _plan(lines)
    assert set(plan) - UPSTREAM_PLAN == {"full_shard", "full", "acks_known"}
    assert (plan["full_shard"], plan["full"], plan["acks_known"]) == (1, False, MANY)
    in_shard = len([c for c in copies if shard(c["clean"]) == 1])
    assert in_shard
    for batch in _batches(lines):
        assert set(batch["ReportMask"]) - UPSTREAM_MASK == {"skipped", "acked_now"}
        assert all(isinstance(batch["ReportMask"][k], int) for k in ("skipped", "acked_now"))
    assert _total(lines, "ReportMask", "skipped") == MANY - in_shard
    assert _total(lines, "ReportMask", "acked_now") == in_shard
    counts = lines[-1]["counts"]
    assert counts["ReportMask.skipped"] == MANY - in_shard
    assert counts["ReportMask.acked_now"] == in_shard
    assert counts["ReportMask.orphan"] == 0 and counts["ReportMask.unregistered"] == 0


# ---------------------------------------------------------------------------
# A17: the upsert over a row another run wrote
# ---------------------------------------------------------------------------


def test_the_ack_upsert_over_another_runs_row_never_raises(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    fake.depict(a["origin"])
    db_session.add(
        SpineMaskAck(
            source_sha256=a["clean"],
            pipeline_version="mask-v1",
            mask_sha256="0" * 64,  # another run acked other bytes
            acked_at=AT,
            run_id=999,
        )
    )
    db_session.commit()
    assert _run(db_session, url)[0] == rp.EXIT_DONE  # R1: the bytes differ, sent
    run = _runs(db_session)[-1]
    ack = _acks(db_session)[(a["clean"], "mask-v1")]
    assert (ack.mask_sha256, ack.run_id) == (a["masks"][0], run.id)
    assert rp._aware(ack.acked_at) > AT
    fake.depict(a["origin"])  # R2: the same bytes again, over this run's own row
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    ack = _acks(db_session)[(a["clean"], "mask-v1")]
    assert (ack.mask_sha256, ack.run_id) == (a["masks"][0], _runs(db_session)[-1].id)
    assert len(fake.sent("ReportMask")) == 2


def test_acked_at_is_the_runs_clock(db_session: Session, spine: tuple[FakeSpine, str]) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    fake.depict(a["origin"])
    clock = Clock()
    clock.now = dt.datetime(2026, 12, 21, 9, 0, tzinfo=dt.UTC)
    assert _run(db_session, url, clock=clock)[0] == rp.EXIT_DONE
    assert rp._aware(_acks(db_session)[(a["clean"], "mask-v1")].acked_at) == clock.now
