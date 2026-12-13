"""MEDIADB (U12a): the plan guard's REGISTRY, checked on every host (no
docker): each allowed whole read says why and names only media tables."""

from __future__ import annotations

import dataclasses
import datetime as dt
import warnings
from types import SimpleNamespace

import pytest

import plan_guard
from plan_guard import (
    COSTS,
    LOOK_AGAIN,
    REGISTRY,
    Allowed,
    RegistryOverdue,
    allowed,
    check_registry,
    guarded,
)

pytestmark = pytest.mark.plan_guard

#: the replay's index read of every original, a REGISTRY entry
INDEX_READ = "SELECT images.id, images.sha256 FROM images"


@pytest.mark.parametrize(
    ("read", "ok"),
    [
        (("Seq Scan on images", "images", INDEX_READ), True),
        (("Seq Scan on images", "images", INDEX_READ + " WHERE images.id > 1"), False),
        (("Seq Scan on image_masks", "image_masks", INDEX_READ), False),
        (("Seq Scan on images", "images", "SELECT images.id FROM images"), False),
    ],
    ids=["registered", "another statement", "a table the entry does not name", "unregistered"],
)
def test_only_a_registered_statement_may_read_its_tables_whole(
    read: tuple[str, str, str], ok: bool
) -> None:
    assert allowed(read) is ok


def test_an_unregistered_whole_read_fails_the_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    """The guard names every whole read no entry allows, at each planner
    cost, and lets the registered one through."""
    whole = [
        ("Seq Scan on images", "images", INDEX_READ),
        ("Seq Scan on images", "images", "SELECT images.id FROM images WHERE images.bytes > 1"),
    ]
    monkeypatch.setattr(plan_guard, "reads", lambda *_args: whole)
    assert guarded(None, [], set()) == [  # type: ignore[arg-type]
        f"rpc {cost}: Seq Scan on images: {whole[1][2]}" for cost in sorted(COSTS)
    ]


def _on(monkeypatch: pytest.MonkeyPatch, day: dt.date) -> None:
    """The guard's today is ``day``."""

    class _Day(dt.date):
        @classmethod
        def today(cls) -> dt.date:
            return day

    monkeypatch.setattr(plan_guard, "dt", SimpleNamespace(date=_Day))


def test_the_registry_is_current() -> None:
    check_registry()


def test_an_overdue_registry_entry_warns_and_fails_no_build(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The day after an entry's date: every PR's CI runs this module, so an
    entry past its date asks for a look by a warning in the run's summary,
    never by failing a build whatever the build changes (an unregistered
    whole read still fails the guard)."""
    later = LOOK_AGAIN + dt.timedelta(days=1)

    class _Later(dt.date):
        @classmethod
        def today(cls) -> dt.date:
            return later

    monkeypatch.setattr(plan_guard, "dt", SimpleNamespace(date=_Later))
    with pytest.warns(UserWarning, match="look again") as warned:
        check_registry()
    assert len(warned) == len(REGISTRY)


def test_an_entry_is_current_through_its_own_date(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, LOOK_AGAIN)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RegistryOverdue)
        check_registry()


def test_only_the_overdue_entry_warns(monkeypatch: pytest.MonkeyPatch) -> None:
    _on(monkeypatch, LOOK_AGAIN)
    late = dataclasses.replace(
        REGISTRY[0], statement="^SELECT late", until=LOOK_AGAIN - dt.timedelta(days=1)
    )
    with pytest.warns(RegistryOverdue) as warned:
        check_registry((late, *REGISTRY[1:]))
    assert [str(w.message) for w in warned] == [f"look again (due {late.until}): ^SELECT late"]


@pytest.mark.parametrize(
    "entry",
    [
        Allowed("^SELECT", frozenset({"images"}), "  ", LOOK_AGAIN),
        Allowed("^SELECT", frozenset({"not_a_media_table"}), "why", LOOK_AGAIN),
    ],
    ids=["no why", "not a media table"],
)
def test_an_entry_without_a_why_or_off_the_media_tables_fails(entry: Allowed) -> None:
    with pytest.raises(AssertionError):
        check_registry((entry,))
