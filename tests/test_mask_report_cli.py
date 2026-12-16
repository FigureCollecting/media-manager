"""MM-REPORT-1: ``python -m app.cli.mask_report``, the replay's command line."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from app.cli import mask_report as cli
from app.config import get_settings
from app.models import Base, FigureGallery, Image, SpineMaskWithdrawal, SpineReportRun
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from spine_fakes import FakeSpine, seed_copy, serve

GRANTS = {"gkloot": ["www.gkloot.com"]}


@pytest.fixture(autouse=True)
def _granted(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The replay judges by MASK_STORE_GRANTS and refuses a run without one."""
    monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps(GRANTS))
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _sandbox(tmp_path: Path, *tags: str) -> tuple[str, dict[str, dict[str, object]]]:
    engine = create_engine(f"sqlite:///{tmp_path / 'masks.db'}")
    Base.metadata.create_all(engine)
    with Session(engine, expire_on_commit=False) as db:
        seeded = {tag: seed_copy(db, tag) for tag in tags}
    engine.dispose()
    return str(tmp_path), seeded


def _lines(out: str) -> list[dict[str, object]]:
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def _event(lines: list[dict[str, object]], event: str) -> dict[str, object]:
    return next(x for x in lines if x["event"] == event)


def test_a_dry_run_needs_no_spine_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox, seeded = _sandbox(tmp_path, "a")
    monkeypatch.delenv("SPINE_MEDIA_URL", raising=False)
    assert cli.main(["--sandbox", sandbox, "--dry-run"]) == 0
    lines = _lines(capsys.readouterr().out)
    assert [lines[0]["event"], lines[1]["event"], lines[-1]["event"]] == [
        "job.start",
        "app.plan",
        "job.end",
    ]
    assert lines[1]["dry_run"] is True and lines[-1]["dry_run"] is True
    lease = next(x for x in lines if x.get("rpc") == "LeasePendingImages")
    assert lease["event"] == "app.would_send"
    assert json.loads(str(lease["origin_sha256"])) == [seeded["a"]["origin"]]
    engine = create_engine(f"sqlite:///{tmp_path / 'masks.db'}")
    with Session(engine) as db:
        assert db.execute(select(SpineReportRun)).first() is None
    engine.dispose()


def test_a_run_reports_to_the_spine_named_by_the_environment(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    sandbox, seeded = _sandbox(tmp_path, "a")
    fake = FakeSpine()
    pid = fake.depict(str(seeded["a"]["origin"]))
    with serve(fake) as url:
        monkeypatch.setenv("SPINE_MEDIA_URL", url)
        code = cli.main(["--sandbox", sandbox, "--batch-size", "10", "--lease-seconds", "30"])
    assert code == 0
    assert fake.depictions[pid]["state"] == "derived"
    lease = fake.sent("LeasePendingImages")[0]
    assert (lease.max_items, lease.lease_seconds) == (200, 30)
    assert lease.lease_owner.startswith("mm-report run 1 on ")
    lines = _lines(capsys.readouterr().out)
    done, end = _event(lines, "app.done"), lines[-1]
    assert done["exit"] == 0
    assert (end["event"], end["code"], end["exit"], end["originals"]) == ("job.end", "ok", 0, 1)
    assert end["report_derivative_stored"] == 1


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        ([], "SPINE_MEDIA_URL"),
        (["--spine-url", "https://ingest-server.fc.svc:50063"], "https"),
        (["--spine-url", "http://h:1", "--batch-size", "201"], "batch_size"),
        (["--spine-url", "http://h:1", "--lease-seconds", "0"], "lease_seconds"),
        (["--spine-url", "http://h:1", "--max-attempts", "0"], "max_attempts"),
        (["--spine-url", "http://h:1", "--deadline-seconds", "0"], "deadline"),
    ],
)
def test_bad_arguments_are_refused_before_anything_runs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    why: str,
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    monkeypatch.delenv("SPINE_MEDIA_URL", raising=False)
    assert cli.main(["--sandbox", sandbox, *argv]) == 2
    out = capsys.readouterr()
    end = _lines(out.out)[-1]
    assert (end["event"], end["code"], out.err) == ("job.end", "error", "")
    assert why in str(end["err"])
    engine = create_engine(f"sqlite:///{tmp_path / 'masks.db'}")
    with Session(engine) as db:
        assert db.execute(select(SpineReportRun)).first() is None
    engine.dispose()


def test_an_unknown_option_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as caught:
        cli.main(["--dry"])  # no abbreviations
    assert caught.value.code == 2


def test_without_a_sandbox_the_configured_database_is_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.db

    sandbox, _ = _sandbox(tmp_path, "a")
    engine = create_engine(f"sqlite:///{Path(sandbox) / 'masks.db'}")
    monkeypatch.setattr(app.db, "SessionLocal", lambda: Session(engine, expire_on_commit=False))
    assert cli.main(["--dry-run"]) == 0
    assert _event(_lines(capsys.readouterr().out), "app.plan")["originals"] == 1
    engine.dispose()


# ---------------------------------------------------------------------------
# SHOW-404 B1: the grants and the withdrawal limit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "{}", "null", '{"gkloot": []}'])
@pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry-run"])
def test_no_granted_domain_is_refused_before_anything_is_read(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    dry_run: bool,
) -> None:
    sandbox, _ = _sandbox(tmp_path, "a")
    if value is None:
        monkeypatch.delenv("MASK_STORE_GRANTS")
    else:
        monkeypatch.setenv("MASK_STORE_GRANTS", value)
    get_settings.cache_clear()
    opened: list[object] = []
    monkeypatch.setattr(cli, "_open_db", lambda *a: opened.append(a))
    argv = ["--sandbox", sandbox, "--spine-url", "http://h:1", *(["--dry-run"] if dry_run else [])]
    assert cli.main(argv) == 2
    out = capsys.readouterr()
    end = _lines(out.out)[-1]
    assert (end["event"], end["code"]) == ("job.end", "error")
    assert "MASK_STORE_GRANTS names no store domain" in str(end["err"])
    assert opened == []


def _two_stores(tmp_path: Path) -> tuple[str, list[str], list[str]]:
    """Two MFC item copies and two gkloot copies (their own mask bytes)."""
    engine = create_engine(f"sqlite:///{tmp_path / 'masks.db'}")
    Base.metadata.create_all(engine)
    origins, store_masks = [], []
    with Session(engine, expire_on_commit=False) as db:
        for tag in ("a", "b", "g1", "g2"):
            store = tag.startswith("g")
            seeded = seed_copy(db, tag, masks=(("mask-v1", "ok", tag),), origins=not store)
            origins.append(seeded["origin"])
            if store:
                image = db.execute(
                    select(Image).where(Image.sha256 == seeded["origin"])
                ).scalar_one()
                db.add(
                    FigureGallery(
                        figure_id=f"gk-{tag}",
                        source_url=f"https://www.gkloot.com/p/{tag}.jpg",
                        image_id=image.id,
                        source="gkloot",
                    )
                )
                db.commit()
                store_masks += seeded["masks"]
    engine.dispose()
    return str(tmp_path), origins, store_masks


def _withdrawals_recorded(sandbox: str) -> list[str]:
    engine = create_engine(f"sqlite:///{Path(sandbox) / 'masks.db'}")
    with Session(engine) as db:
        found = list(db.execute(select(SpineMaskWithdrawal.mask_sha256)).scalars())
    engine.dispose()
    return found


@pytest.mark.parametrize(
    "grants",
    [{"amiami": ["img.amiami.com"]}, {"gkloot": [], "amiami": ["img.amiami.com"]},
     {"gklot": ["www.gkloot.com"]}],
    ids=["dropped", "emptied", "misspelled"],
)  # fmt: skip
def test_a_store_missing_from_the_grants_hits_the_default_limit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    grants: dict[str, list[str]],
) -> None:
    sandbox, origins, store_masks = _two_stores(tmp_path)
    fake = FakeSpine()
    for origin in origins:
        fake.depict(origin)
    with serve(fake) as url:
        assert cli.main(["--sandbox", sandbox, "--spine-url", url]) == 0
        assert all(fake.published(m) for m in store_masks)
        capsys.readouterr()
        monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps(grants))
        get_settings.cache_clear()
        assert cli.main(["--sandbox", sandbox, "--spine-url", url]) == 1
    assert fake.sent("WithdrawMask") == []
    assert all(fake.published(m) for m in store_masks)
    assert _withdrawals_recorded(sandbox) == []
    lines = _lines(capsys.readouterr().out)
    limit = _event(lines, "app.withdrawal_limit")
    assert limit["refused"] == "2 withdrawals is more than 1 % of the 4 rows judged"
    end = lines[-1]
    assert (end["event"], end["code"], end["exit"]) == ("job.end", "error", 1)


@pytest.mark.parametrize(
    ("allowed", "code", "sent"), [("2", 0, 2), ("1", 1, 0)], ids=["at", "left-on"]
)
def test_an_allowance_is_printed_logged_and_allows_that_many_only(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    allowed: str,
    code: int,
    sent: int,
) -> None:
    sandbox, origins, store_masks = _two_stores(tmp_path)
    fake = FakeSpine()
    for origin in origins:
        fake.depict(origin)
    monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps({"amiami": ["img.amiami.com"]}))
    get_settings.cache_clear()
    with serve(fake) as url:
        argv = ["--sandbox", sandbox, "--spine-url", url, "--allow-withdrawals", allowed]
        assert cli.main(argv) == code
    assert len(fake.sent("WithdrawMask")) == sent
    out = capsys.readouterr()
    assert f"--allow-withdrawals {allowed}" in out.err
    lines = _lines(out.out)
    allowance = _event(lines, "app.withdrawal_allowance")
    assert (allowance["level"], allowance["allowed"]) == ("warn", int(allowed))
    assert _event(lines, "app.withdrawal_limit")["allowed"] == int(allowed)


def test_a_negative_allowance_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    sandbox, _ = _sandbox(tmp_path)
    argv = ["--sandbox", sandbox, "--dry-run", "--allow-withdrawals", "-1"]
    assert cli.main(argv) == 2
    assert "--allow-withdrawals must be 0 or more" in str(
        _lines(capsys.readouterr().out)[-1]["err"]
    )
