"""``python -m app.cli.masks``: seed a sample, run the batch (dry run unless
--apply), report a batch. ``--sandbox DIR`` keeps everything in DIR (a SQLite
file and a local object directory), so a sample run needs no services."""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

import pytest
from app.cli import masks as cli
from app.config import get_settings
from app.workers.matting import StubMattingBackend
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

SAMPLE = Path(__file__).resolve().parent / "fixtures" / "mask_sample"


#: What every line carries beside the report (LG-U11: the estate's line).
_LINE_KEYS = {"time", "level", "service", "version", "event", "msg", "code", "duration_ms",
              "trace_id", "span_id", "job", "run_id", "exit", "err"}  # fmt: skip
#: The report's lists of records: one line each, their count on job.end.
_RECORD_LISTS = {"items", "withdrawn", "restored", "requeued", "still_refused", "failed"}


def _decode(value: object) -> object:
    if isinstance(value, str) and value[:1] in ("{", "["):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _nest(report: dict, prefix: str) -> None:  # type: ignore[type-arg]
    keys = [k for k in report if k.startswith(f"{prefix}_")]
    if f"{prefix}_dry_run" in report:  # a nested report (revoke-store, restore-store)
        report[prefix] = {k[len(prefix) + 1 :]: report.pop(k) for k in keys}
        for name in _RECORD_LISTS:
            if isinstance(report[prefix].get(name), int):
                report[prefix][name] = []


def _report(out: str) -> dict:  # type: ignore[type-arg]
    """The masks CLI's report, read back from its lines: job.end carries the
    report's fields, each record list is one app.<name> line per record."""
    lines = [json.loads(line) for line in out.splitlines()]
    assert (lines[0]["event"], lines[-1]["event"]) == ("job.start", "job.end")
    assert len({line["run_id"] for line in lines}) == 1  # one run
    assert lines[0]["trace_id"] == lines[-1]["trace_id"] == lines[0]["run_id"]
    report = {k: _decode(v) for k, v in lines[-1].items() if k not in _LINE_KEYS}
    records: dict[str, list] = {}  # type: ignore[type-arg]
    for line in lines[1:-1]:
        fields = {k: _decode(v) for k, v in line.items() if k not in _LINE_KEYS}
        record = fields["value"] if set(fields) == {"value"} else fields
        records.setdefault(line["event"].removeprefix("app."), []).append(record)
    for name in [k for k in report if any(k == n or k.endswith(f"_{n}") for n in _RECORD_LISTS)]:
        if isinstance(report[name], int):
            report[name] = records.get(name, [])
    _nest(report, "reevaluate")
    _nest(report, "batch")
    return report


def _run(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict]:  # type: ignore[type-arg]
    code = cli.main(list(argv))
    return code, _report(capsys.readouterr().out)


def _refusal(capsys: pytest.CaptureFixture[str]) -> str:
    """Why the CLI refused: the run's job.end err (stderr stays empty)."""
    captured = capsys.readouterr()
    end = json.loads(captured.out.splitlines()[-1])
    assert (end["event"], end["code"], captured.err) == ("job.end", "error", "")
    return str(end["err"]["message"])


@pytest.fixture()
def sandbox(tmp_path: Path) -> str:
    return str(tmp_path / "sandbox")


class _Model(StubMattingBackend):
    """The stub's arithmetic standing in for a mask model, so the sample can be
    APPLIED without a GPU. The real stub is dry run only."""

    name = "stub-model"
    publishes_masks = True


@pytest.fixture()
def model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "make_backend", lambda *a: _Model())


@pytest.fixture(autouse=True)
def _fresh_settings() -> Generator[None, None, None]:
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture()
def store_granted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The sample's one store listing (sample:4) is masked only under a grant."""
    monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps({"example-store": ["example-store.test"]}))
    get_settings.cache_clear()


def _rows(sandbox: str, model: type) -> list:  # type: ignore[type-arg]
    engine = create_engine(f"sqlite:///{sandbox}/masks.db")
    with Session(engine) as db:
        return list(db.execute(select(model)).scalars())


class TestSampleRun:
    def test_seed_then_dry_run_then_apply_then_nothing_left(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], model: None, store_granted: None
    ) -> None:
        from app.models import ImageMask, PublicObject

        code, seeded = _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        assert code == 0
        assert seeded == {"seeded": 9}

        code, dry = _run(capsys, "--sandbox", sandbox, "run")
        assert code == 0
        assert dry["dry_run"] is True
        assert dry["batch_id"] is None
        assert dry["counts"]["ineligible"] == 1
        assert sum(dry["counts"].values()) == 9
        assert _rows(sandbox, ImageMask) == []

        by_figure = {i["figure_ids"][0]: i for i in dry["items"]}
        assert by_figure["sample:8"]["status"] == "ineligible"
        assert by_figure["sample:8"]["reason"] == "user_photo"
        ranges = dry["grounding_ranges"]
        assert set(ranges) >= {"bottom_margin_frac", "top_margin_frac", "contact_band_width_frac"}
        lo, hi = ranges["bottom_margin_frac"]
        assert 0 <= lo <= hi < 1

        code, applied = _run(capsys, "--sandbox", sandbox, "run", "--apply")
        assert code == 0
        assert applied["dry_run"] is False
        assert applied["counts"] == dry["counts"]
        masks = [p for p in _rows(sandbox, PublicObject) if p.kind == "mask"]
        assert len(masks) == applied["counts"]["ok"] > 0

        code, again = _run(capsys, "--sandbox", sandbox, "run", "--apply")
        assert (code, again["items"]) == (0, [])

        code, report = _run(
            capsys, "--sandbox", sandbox, "report", "--batch", str(applied["batch_id"])
        )
        assert code == 0
        assert report["status"] == "done"
        assert report["counts"] == applied["counts"]

    def test_without_a_grant_the_store_listing_gets_no_mask(
        self, sandbox: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        code, dry = _run(capsys, "--sandbox", sandbox, "run")
        assert code == 0
        by_figure = {i["figure_ids"][0]: i for i in dry["items"]}
        assert (by_figure["sample:4"]["status"], by_figure["sample:4"]["reason"]) == (
            "ineligible",
            "not_granted",
        )
        assert dry["counts"]["ineligible"] == 2

    def test_reevaluate_is_a_dry_run_unless_applied(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], model: None, store_granted: None
    ) -> None:
        from app.models import ImageMask

        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        _run(capsys, "--sandbox", sandbox, "run", "--apply")
        code, dry = _run(capsys, "--sandbox", sandbox, "reevaluate")
        assert code == 0
        assert (dry["dry_run"], dry["withdrawn"], dry["restored"]) == (True, [], [])
        ok = [r for r in _rows(sandbox, ImageMask) if r.status == "ok"]
        assert dry["unchanged"] == len(ok) > 0
        code, applied = _run(capsys, "--sandbox", sandbox, "reevaluate", "--apply")
        assert (code, applied["dry_run"]) == (0, False)

    def test_reevaluate_exits_non_zero_when_a_judgment_raises(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        model: None,
        store_granted: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """SHOW-404 B2: an error leaves every row as it is and the run fails;
        a lasting one stops the run after MAX_CONSECUTIVE_ERRORS rows, and
        job.end says error, not ok."""
        from app.models import ImageMask
        from app.workers import mask_job

        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        _run(capsys, "--sandbox", sandbox, "run", "--apply")
        before = sorted((r.id, r.status, r.reason) for r in _rows(sandbox, ImageMask))

        def broken(*_: object, **__: object) -> None:
            raise RuntimeError("column image_versions.kind does not exist")

        monkeypatch.setattr(mask_job, "mask_row_refusal", broken)
        code = cli.main(["--sandbox", sandbox, "reevaluate", "--apply"])
        out = capsys.readouterr().out
        applied = _report(out)
        end = json.loads(out.splitlines()[-1])
        rows = len([s for _, s, _ in before if s in ("ok", "withdrawn")])
        assert code == 1
        assert applied["errors"] == mask_job.MAX_CONSECUTIVE_ERRORS < rows
        assert applied["stopped"] == "5 judgments in a row raised RuntimeError: the run stopped"
        assert (end["code"], end["level"], end["exit"]) == ("error", "warn", 1)
        assert sorted((r.id, r.status, r.reason) for r in _rows(sandbox, ImageMask)) == before

    def test_reevaluate_judges_batch_by_batch_each_batch_its_own_trace(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        model: None,
        store_granted: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """LG-U11, fc-shared's job model: the run is one root trace; each batch
        of rows is an ITEM, a new root trace linked to the run, holding the
        batch's own app.reevaluate_batch line (what it judged); the masks
        written after every row is judged (SHOW-404 B1) are lines of the run
        itself; every line carries run_id, the run's trace id."""
        from app.models import ImageMask
        from app.workers import mask_job

        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        _, applied = _run(capsys, "--sandbox", sandbox, "run", "--apply")
        store_sha = next(
            i["source_sha256"] for i in applied["items"] if i["figure_ids"] == ["sample:4"]
        )
        # the store's name misspelled: its mask is withdrawn, allowed for this one run
        monkeypatch.setenv(
            "MASK_STORE_GRANTS", json.dumps({"example-stor": ["example-store.test"]})
        )
        get_settings.cache_clear()
        monkeypatch.setattr(mask_job, "REEVALUATE_BATCH", 2)
        judged = len([r for r in _rows(sandbox, ImageMask) if r.status in ("ok", "withdrawn")])
        argv = ["--sandbox", sandbox, "reevaluate", "--apply", "--allow-withdrawals", "1"]
        assert cli.main(argv) == 0
        lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
        run_id = lines[0]["trace_id"]
        batches = [x for x in lines if x["event"] == "app.reevaluate_batch"]
        assert [x["batch"] for x in batches] == list(range(1, (judged + 1) // 2 + 1))
        assert sum(x["to_withdraw"] for x in batches) == 1
        assert sum(x["unchanged"] for x in batches) == judged - 1
        traces = [x["trace_id"] for x in batches]
        assert len({run_id, *traces}) == len(batches) + 1  # a new trace per batch
        (withdrawn,) = (x for x in lines if x["event"] == "app.withdrawn")
        assert withdrawn["value"] == store_sha and withdrawn["trace_id"] == run_id
        assert {x["run_id"] for x in lines} == {run_id}
        end = lines[-1]
        assert (end["event"], end["trace_id"], end["withdrawn"], end["restored"]) == (
            "job.end",
            run_id,
            1,
            0,
        )

    def test_recheck_ineligible_reselects_refused_images(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], model: None
    ) -> None:
        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        _run(capsys, "--sandbox", sandbox, "run", "--apply")
        code, again = _run(capsys, "--sandbox", sandbox, "run", "--apply", "--recheck-ineligible")
        assert code == 0
        assert sorted(i["figure_ids"][0] for i in again["items"]) == ["sample:4", "sample:8"]

    def test_the_full_report_can_be_written_to_a_file(
        self, sandbox: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        target = tmp_path / "report.json"
        code, summary = _run(
            capsys, "--sandbox", sandbox, "run", "--limit", "2", "--report", str(target)
        )
        assert code == 0
        assert len(summary["items"]) == 2
        assert json.loads(target.read_text()) == summary


@pytest.fixture()
def settled(
    sandbox: str, capsys: pytest.CaptureFixture[str], model: None, store_granted: None
) -> list[tuple[int, str, str | None]]:
    """The sample seeded and masked under the store's grant; its rows."""
    from app.models import ImageMask

    _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
    _run(capsys, "--sandbox", sandbox, "run", "--apply")
    rows = sorted((r.id, r.status, r.reason) for r in _rows(sandbox, ImageMask))
    assert [s for _, s, _ in rows].count("ok") > 2
    return rows


def _mask_rows(sandbox: str) -> list[tuple[int, str, str | None]]:
    from app.models import ImageMask

    return sorted((r.id, r.status, r.reason) for r in _rows(sandbox, ImageMask))


class TestReevaluateRefusals:
    """SHOW-404 B1: ``masks reevaluate`` judges by MASK_STORE_GRANTS. With no
    granted domain it refuses before it reads anything (exit 2); a store
    dropped, emptied or misspelled is caught by the withdrawal limit after
    the judgment and before the first write (exit 1, nothing written);
    ``--allow-withdrawals N`` lifts the limit for one run, up to N, and says
    so on stderr and in the log."""

    @pytest.mark.parametrize("value", [None, "{}", "null", '{"example-store": []}'])
    @pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
    def test_no_granted_domain_is_refused_before_anything_is_read(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        settled: list[tuple[int, str, str | None]],
        value: str | None,
        apply: bool,
    ) -> None:
        if value is None:
            monkeypatch.delenv("MASK_STORE_GRANTS")
        else:
            monkeypatch.setenv("MASK_STORE_GRANTS", value)
        get_settings.cache_clear()
        opened: list[object] = []
        monkeypatch.setattr(cli, "open_stores", lambda *a: opened.append(a))
        argv = ["--sandbox", sandbox, "reevaluate", *(["--apply"] if apply else [])]
        assert cli.main(argv) == 2
        assert "MASK_STORE_GRANTS names no store domain" in _refusal(capsys)
        assert opened == []
        assert _mask_rows(sandbox) == settled

    @pytest.mark.parametrize(
        "grants",
        [{"other": ["other.test"]}, {"example-store": [], "other": ["other.test"]},
         {"example-stor": ["example-store.test"]}],
        ids=["dropped", "emptied", "misspelled"],
    )  # fmt: skip
    @pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
    def test_a_store_missing_from_the_grants_hits_the_limit(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        settled: list[tuple[int, str, str | None]],
        grants: dict[str, list[str]],
        apply: bool,
    ) -> None:
        monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps(grants))
        get_settings.cache_clear()
        argv = ["--sandbox", sandbox, "reevaluate", *(["--apply"] if apply else [])]
        code = cli.main(argv)
        out = capsys.readouterr()
        lines = [json.loads(x) for x in out.out.splitlines()]
        end = lines[-1]
        judged = len([s for _, s, _ in settled if s in ("ok", "withdrawn")])
        assert code == 1
        assert (end["code"], end["exit"], end["withdrawn"], end["restored"]) == ("error", 1, 0, 0)
        assert end["stopped"] == f"1 withdrawals is more than 1 % of the {judged} rows judged"
        # what the operator reads before allowing a number: the count by reason
        assert _decode(end["withdrawal_reasons"]) == {"not_granted": 1}
        assert [x for x in lines if x["event"] == "app.withdrawn"] == []
        assert out.err == ""
        assert _mask_rows(sandbox) == settled

    @pytest.mark.parametrize(("allowed", "code"), [("1", 0), ("0", 1)], ids=["at", "left-on"])
    def test_an_allowance_is_printed_logged_and_allows_that_many_only(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        settled: list[tuple[int, str, str | None]],
        allowed: str,
        code: int,
    ) -> None:
        monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps({"other": ["other.test"]}))
        get_settings.cache_clear()
        argv = ["--sandbox", sandbox, "reevaluate", "--apply", "--allow-withdrawals", allowed]
        assert cli.main(argv) == code
        out = capsys.readouterr()
        lines = [json.loads(x) for x in out.out.splitlines()]
        assert f"--allow-withdrawals {allowed}" in out.err
        (allowance,) = (x for x in lines if x["event"] == "app.withdrawal_allowance")
        assert (allowance["level"], allowance["allowed"]) == ("warn", int(allowed))
        end = lines[-1]
        assert end["withdrawn"] == (1 if code == 0 else 0)
        assert _decode(end["withdrawal_reasons"]) == {"not_granted": 1}  # judged, written or not
        assert (_mask_rows(sandbox) == settled) == (code == 1)

    def test_a_negative_allowance_is_refused(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], store_granted: None
    ) -> None:
        argv = ["--sandbox", sandbox, "reevaluate", "--allow-withdrawals", "-1"]
        assert cli.main(argv) == 2
        assert "--allow-withdrawals must be 0 or more" in _refusal(capsys)

    def test_the_allowance_belongs_to_reevaluate_only(self) -> None:
        with pytest.raises(SystemExit):
            cli.main(["revoke-store", "shop", "--allow-withdrawals", "1"])


def _update_fails_at(monkeypatch: pytest.MonkeyPatch, nth: int, exc: BaseException) -> None:
    """The CLI's session raises ``exc`` at its ``nth`` UPDATE (1-based)."""
    from sqlalchemy import Update

    real_open = cli.open_stores

    def open_stores(sandbox: str | None) -> tuple[Session, object]:
        db, store = real_open(sandbox)
        real = db.execute
        tried = [0]

        def execute(statement: object, *args: object, **kwargs: object) -> object:
            if isinstance(statement, Update):
                tried[0] += 1
                if tried[0] == nth:
                    raise exc
            return real(statement, *args, **kwargs)  # type: ignore[call-overload]

        db.execute = execute  # type: ignore[method-assign]
        return db, store

    monkeypatch.setattr(cli, "open_stores", open_stores)


def _lost_connection() -> BaseException:
    from sqlalchemy.exc import OperationalError

    return OperationalError(
        "UPDATE image_masks", {}, Exception("server closed the connection"), True
    )


class TestReevaluateExitAndAuditTrail:
    """CHAL S1 and S5: exit 0 done; 1 not all done and NOTHING written; 3 not
    all done and rows WERE written (job.end ``written`` counts them). Each
    ``app.withdrawn`` / ``app.restored`` line is written when its row
    commits, so it is there even when the run dies after it."""

    @pytest.fixture()
    def two_changes(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        settled: list[tuple[int, str, str | None]],
    ) -> list[tuple[int, str, str]]:
        """Two writes, in the order the run makes them: the store's name
        misspelled (its one mask a withdrawal), and an ``ok`` row set to
        ``withdrawn`` that qualifies (a restore). (id, sha, event) each."""
        from app.models import ImageMask
        from sqlalchemy import update

        monkeypatch.setenv(
            "MASK_STORE_GRANTS", json.dumps({"example-stor": ["example-store.test"]})
        )
        get_settings.cache_clear()
        argv = ["--sandbox", sandbox, "reevaluate", "--allow-withdrawals", "1"]
        assert cli.main(argv) == 0
        lines = self._lines(capsys)
        assert (lines[-1]["withdrawn"], lines[-1]["written"]) == (1, 0)  # a dry run writes none
        (store_sha,) = (x["value"] for x in lines if x["event"] == "app.withdrawn")
        engine = create_engine(f"sqlite:///{sandbox}/masks.db")
        with Session(engine) as db:
            rows = [
                (r.id, r.status, r.source_sha256) for r in db.execute(select(ImageMask)).scalars()
            ]
            other = next((i, sha) for i, s, sha in rows if s == "ok" and sha != store_sha)
            db.execute(
                update(ImageMask)
                .where(ImageMask.id == other[0])
                .values(status="withdrawn", reason="no_origin")
            )
            db.commit()
        store = next(i for i, _, sha in rows if sha == store_sha)
        return sorted([(store, store_sha, "app.withdrawn"), (other[0], other[1], "app.restored")])

    def _lines(self, capsys: pytest.CaptureFixture[str]) -> list[dict]:  # type: ignore[type-arg]
        return [json.loads(x) for x in capsys.readouterr().out.splitlines()]

    @pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
    def test_rows_that_could_not_be_judged_exit_1_when_nothing_was_written(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        settled: list[tuple[int, str, str | None]],
        apply: bool,
    ) -> None:
        """S5: ``errors`` alone (``stopped`` null) fails the run."""
        from app.workers import mask_job

        real = mask_job.mask_row_refusal
        calls: list[int] = []

        def first_raises(*args: object, **kwargs: object) -> object:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("server closed the connection unexpectedly")
            return real(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(mask_job, "mask_row_refusal", first_raises)
        argv = ["--sandbox", sandbox, "reevaluate", *(["--apply"] if apply else [])]
        assert cli.main(argv) == 1
        end = self._lines(capsys)[-1]
        assert (end["code"], end["exit"], end["errors"], end["stopped"], end["written"]) == (
            "error",
            1,
            1,
            None,
            0,
        )
        assert _mask_rows(sandbox) == settled

    @pytest.mark.parametrize("fault", ["judgment", "update"])
    def test_a_run_that_wrote_rows_but_not_all_exits_3(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        two_changes: list[tuple[int, str, str]],
        fault: str,
    ) -> None:
        """The first change written, the second not: its write judgment
        raised, or the connection was lost at its UPDATE."""
        from app.workers import mask_job

        (_, first, event), (_, second, _) = two_changes
        if fault == "update":
            _update_fails_at(monkeypatch, 2, _lost_connection())
        else:
            real = mask_job.mask_row_refusal
            seen: list[str] = []

            def write_judgment_raises(db: Session, mask: object, sha: str, *a: object) -> object:
                seen.append(sha)
                if sha == second and seen.count(sha) == 2:
                    raise RuntimeError("server closed the connection unexpectedly")
                return real(db, mask, sha, *a)  # type: ignore[arg-type]

            monkeypatch.setattr(mask_job, "mask_row_refusal", write_judgment_raises)
        argv = ["--sandbox", sandbox, "reevaluate", "--apply", "--allow-withdrawals", "1"]
        assert cli.main(argv) == 3
        lines = self._lines(capsys)
        end = lines[-1]
        assert (end["code"], end["exit"], end["written"], end["errors"], end["stopped"]) == (
            "error",
            3,
            1,
            1,
            None,
        )
        audit = [(x["event"], x["value"]) for x in lines if x["event"] in _WRITE_EVENTS]
        assert audit == [(event, first)]

    def test_all_done_exits_0_and_counts_what_it_wrote(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        two_changes: list[tuple[int, str, str]],
    ) -> None:
        argv = ["--sandbox", sandbox, "reevaluate", "--apply", "--allow-withdrawals", "1"]
        assert cli.main(argv) == 0
        lines = self._lines(capsys)
        assert (lines[-1]["exit"], lines[-1]["written"]) == (0, 2)
        audit = [(x["event"], x["value"]) for x in lines if x["event"] in _WRITE_EVENTS]
        assert audit == [(event, sha) for _, sha, event in two_changes]

    def test_the_audit_line_of_a_written_row_survives_a_run_that_dies(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        monkeypatch: pytest.MonkeyPatch,
        two_changes: list[tuple[int, str, str]],
    ) -> None:
        """S1: the run dies at its second UPDATE (not a database error, so not
        caught). The first row was committed, and its line is already out."""
        (first_id, first, event), (second_id, _, _) = two_changes
        before = {i: s for i, s, _ in _mask_rows(sandbox)}
        _update_fails_at(monkeypatch, 2, RuntimeError("the pod was evicted"))
        argv = ["--sandbox", sandbox, "reevaluate", "--apply", "--allow-withdrawals", "1"]
        with pytest.raises(RuntimeError):
            cli.main(argv)
        lines = self._lines(capsys)
        audit = [(x["event"], x["value"]) for x in lines if x["event"] in _WRITE_EVENTS]
        assert audit == [(event, first)]
        assert (lines[-1]["event"], lines[-1]["code"]) == ("job.end", "error")
        after = {i: s for i, s, _ in _mask_rows(sandbox)}
        assert after[first_id] != before[first_id]
        assert after[second_id] == before[second_id]


_WRITE_EVENTS = ("app.withdrawn", "app.restored")


class TestStoreRevocation:
    """``revoke-store`` / ``restore-store``: the single commands for a store
    that asks for its cut-outs to be removed (README runbook)."""

    def test_revoke_then_restore_a_store(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], model: None, store_granted: None
    ) -> None:
        from app.models import ImageMask

        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        _, applied = _run(capsys, "--sandbox", sandbox, "run", "--apply")
        store_sha = next(
            i["source_sha256"] for i in applied["items"] if i["figure_ids"] == ["sample:4"]
        )
        ok_before = sorted(r.source_sha256 for r in _rows(sandbox, ImageMask) if r.status == "ok")
        assert store_sha in ok_before

        code, dry = _run(capsys, "--sandbox", sandbox, "revoke-store", "example-store")
        assert (code, dry["dry_run"], dry["reevaluate"]["withdrawn"]) == (0, True, [store_sha])
        code, revoked = _run(
            capsys, "--sandbox", sandbox, "revoke-store", "example-store", "--apply"
        )
        assert (code, revoked["reevaluate"]["withdrawn"]) == (0, [store_sha])
        rows = {r.source_sha256: (r.status, r.reason) for r in _rows(sandbox, ImageMask)}
        assert rows[store_sha] == ("withdrawn", "store_revoked")
        assert sorted(s for s, (st, _) in rows.items() if st == "ok") == sorted(
            s for s in ok_before if s != store_sha
        )

        code, restored = _run(
            capsys, "--sandbox", sandbox, "restore-store", "example-store", "--apply"
        )
        assert (code, restored["reevaluate"]["restored"]) == (0, [store_sha])
        rows = {r.source_sha256: (r.status, r.reason) for r in _rows(sandbox, ImageMask)}
        assert rows[store_sha] == ("ok", None)

    def test_restore_is_a_dry_run_unless_applied(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], model: None, store_granted: None
    ) -> None:
        from app.models import ImageMask, MaskStoreRevocation

        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        _run(capsys, "--sandbox", sandbox, "run", "--apply")
        _run(capsys, "--sandbox", sandbox, "revoke-store", "example-store", "--apply")
        withdrawn = [r.source_sha256 for r in _rows(sandbox, ImageMask) if r.status == "withdrawn"]
        assert len(withdrawn) == 1
        code, dry = _run(capsys, "--sandbox", sandbox, "restore-store", "example-store")
        assert (code, dry["dry_run"], dry["reevaluate"]["restored"]) == (0, True, withdrawn)
        assert [r.source for r in _rows(sandbox, MaskStoreRevocation)] == ["example-store"]
        assert [
            r.source_sha256 for r in _rows(sandbox, ImageMask) if r.status == "withdrawn"
        ] == withdrawn

    def test_a_batchs_report_names_its_source(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], model: None, store_granted: None
    ) -> None:
        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        _, applied = _run(
            capsys, "--sandbox", sandbox, "run", "--apply", "--source", "Example-Store"
        )
        code, report = _run(
            capsys, "--sandbox", sandbox, "report", "--batch", str(applied["batch_id"])
        )
        assert (code, report["source"]) == (0, "example-store")

    def test_a_batch_run_can_target_one_source(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], store_granted: None
    ) -> None:
        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        code, dry = _run(capsys, "--sandbox", sandbox, "run", "--source", "example-store")
        assert code == 0
        assert [i["figure_ids"] for i in dry["items"]] == [["sample:4"]]

    @pytest.mark.parametrize("backend", [[], ["--backend", "stub"]])
    def test_restoring_with_the_stub_is_refused_before_any_work(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], backend: list[str]
    ) -> None:
        code = cli.main(
            ["--sandbox", sandbox, "restore-store", "example-store", "--apply", *backend]
        )
        assert code == 2
        assert "dry run only" in _refusal(capsys)
        assert not Path(sandbox).exists()

    def test_a_configured_revocation_is_refused_with_its_reason(
        self,
        sandbox: str,
        capsys: pytest.CaptureFixture[str],
        model: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("MASK_STORE_REVOKED", '["example-store"]')
        get_settings.cache_clear()
        code = cli.main(["--sandbox", sandbox, "restore-store", "example-store", "--apply"])
        assert code == 2
        assert "MASK_STORE_REVOKED" in _refusal(capsys)

    def test_a_blank_source_is_refused(
        self, sandbox: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli.main(["--sandbox", sandbox, "revoke-store", " ", "--apply"]) == 2
        assert "source" in _refusal(capsys)


class TestOfficialGallery:
    """GAL3 ``official-gallery``: the sample's collector photo (sample:8) as
    if the gallery-capture lane had taken it from MFC's official list."""

    @staticmethod
    def _worklist(tmp_path: Path, **row: object) -> Path:
        import hashlib

        entry = next(
            e for e in json.loads((SAMPLE / "manifest.json").read_text())["entries"]
            if e["figure_id"] == "sample:8"
        )  # fmt: skip
        original = (SAMPLE / "originals" / f"{entry['name']}.png").read_bytes()
        sha = hashlib.sha256(original).hexdigest()
        line = {
            "blob_sha256": sha,
            "storage_key": f"raw-img/sha256/{sha[:2]}/{sha}.png",
            "url": entry["origins"][0]["url"],
            "source": "mfc",
            "product_id": "sample:8",
            "rank": 9,
            "source_class": "manufacturer_press",
            **row,
        }
        path = tmp_path / "gallery.jsonl"
        path.write_text("BEGIN\n" + json.dumps(line) + "\nROLLBACK\n")
        return path

    def test_a_dry_run_unless_applied_then_the_next_run_masks_it(
        self, sandbox: str, tmp_path: Path, capsys: pytest.CaptureFixture[str], model: None
    ) -> None:
        from app.models import FigureGallery, ImageMask

        _run(capsys, "--sandbox", sandbox, "seed", "--sample", str(SAMPLE))
        _run(capsys, "--sandbox", sandbox, "run", "--apply")
        worklist = str(self._worklist(tmp_path))

        code, dry = _run(capsys, "--sandbox", sandbox, "official-gallery", "--worklist", worklist)
        assert code == 0
        assert (dry["dry_run"], dry["official_gallery"], dry["skipped_lines"]) == (True, True, 2)
        assert dry["counts"]["provenance_recorded"] == 1 and len(dry["requeued"]) == 1
        assert {g.source_class for g in _rows(sandbox, FigureGallery)} == {None}
        refused = [m.status for m in _rows(sandbox, ImageMask)].count("ineligible")
        assert refused == 2  # sample:8, and sample:4 (a store listing, never granted)

        code, applied = _run(
            capsys, "--sandbox", sandbox, "official-gallery", "--worklist", worklist, "--apply"
        )
        assert (code, applied["dry_run"], applied["requeued"]) == (0, False, dry["requeued"])
        assert [m.status for m in _rows(sandbox, ImageMask)].count("ineligible") == 1

        code, run = _run(capsys, "--sandbox", sandbox, "run", "--apply")
        assert code == 0
        assert [(i["figure_ids"], i["status"], i["origin_class"]) for i in run["items"]] == [
            (["sample:8"], "ok", "official_gallery")
        ]

    def test_a_malformed_work_list_is_refused_before_any_change(
        self, sandbox: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        bad = str(self._worklist(tmp_path, source_class="press"))
        assert cli.main(["--sandbox", sandbox, "official-gallery", "--worklist", bad]) == 2
        assert "source_class" in _refusal(capsys)
        missing = str(tmp_path / "missing.jsonl")
        assert cli.main(["--sandbox", sandbox, "official-gallery", "--worklist", missing]) == 2
        assert "missing.jsonl" in _refusal(capsys)


class TestRefusals:
    def test_resuming_an_unknown_batch_is_an_error(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], model: None
    ) -> None:
        code = cli.main(["--sandbox", sandbox, "run", "--apply", "--resume", "999"])
        assert code == 2
        assert "not resumable" in _refusal(capsys)

    def test_birefnet_without_weights_is_refused_before_any_work(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("MATTING_MODEL_PATH", raising=False)
        code = cli.main(["--sandbox", sandbox, "run", "--backend", "birefnet"])
        assert code == 2
        assert "--model" in _refusal(capsys)
        assert not Path(sandbox).exists()

    @pytest.mark.parametrize("backend", [[], ["--backend", "stub"]])
    def test_applying_with_the_stub_is_refused_before_any_work(
        self, sandbox: str, capsys: pytest.CaptureFixture[str], backend: list[str]
    ) -> None:
        code = cli.main(["--sandbox", sandbox, "run", "--apply", *backend])
        assert code == 2
        assert "dry run only" in _refusal(capsys)
        assert not Path(sandbox).exists()

    def test_report_of_an_unknown_batch(
        self, sandbox: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        assert cli.main(["--sandbox", sandbox, "report", "--batch", "7"]) == 2
        assert "no mask batch 7" in _refusal(capsys)

    def test_a_subcommand_is_required(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            cli.main([])


class TestBackends:
    def test_birefnet_with_weights_is_built_lazily(self, tmp_path: Path) -> None:
        from app.workers.matting import BiRefNetMattingBackend

        backend = cli.make_backend("birefnet", str(tmp_path / "w.onnx"), None, None)
        assert isinstance(backend, BiRefNetMattingBackend)

    def test_base_keep_needs_all_three_weights(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from app.workers.basekept import BaseKeptMattingBackend

        for var in ("MATTING_MODEL_PATH", "MATTING_ISNET_GENERAL_PATH", "MATTING_ISNET_ANIME_PATH"):
            monkeypatch.delenv(var, raising=False)
        backend = cli.make_backend("birefnet-basekept", "b.onnx", "g.onnx", "a.onnx")
        assert isinstance(backend, BaseKeptMattingBackend)
        assert [d._model_path for d in backend.donors] == ["g.onnx", "a.onnx"]  # type: ignore[attr-defined]
        with pytest.raises(cli.Refused, match="--isnet-anime"):
            cli.make_backend("birefnet-basekept", "b.onnx", "g.onnx", None)
        with pytest.raises(cli.Refused, match="--isnet-general"):
            cli.make_backend("birefnet-basekept", "b.onnx", None, "a.onnx")
        with pytest.raises(cli.Refused, match="--model"):
            cli.make_backend("birefnet-basekept", None, "g.onnx", "a.onnx")

    def test_base_keep_weights_can_come_from_the_environment(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MATTING_MODEL_PATH", "b.onnx")
        monkeypatch.setenv("MATTING_ISNET_GENERAL_PATH", "g.onnx")
        monkeypatch.setenv("MATTING_ISNET_ANIME_PATH", "a.onnx")
        assert cli.make_backend("birefnet-basekept", None, None, None) is not None

    def test_stub_and_default(self) -> None:
        assert isinstance(cli.make_backend("stub", None, None, None), StubMattingBackend)
        assert cli.make_backend(None, None, None, None) is None


class TestConfiguredStores:
    def test_without_a_sandbox_it_uses_the_configured_database_and_bucket(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import app.db
        import app.object_store

        sentinel_db = object()
        monkeypatch.setattr(app.db, "SessionLocal", lambda: sentinel_db)
        monkeypatch.setattr(app.object_store, "S3ObjectStore", lambda: "s3")
        db, store = cli.open_stores(None)
        assert (db, store) == (sentinel_db, "s3")
