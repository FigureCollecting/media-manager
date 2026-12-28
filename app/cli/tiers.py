"""IMGREND: make the display sizes of a list of photos, and count what is there.

    python -m app.cli.tiers run --parents-file F [--with-masks] [--max-edge 512|2048]
        [--limit N] [--threads N] [--budget-seconds S] [--apply]
        [--sandbox DIR] [--media-dir DIR]
    python -m app.cli.tiers status [--sandbox DIR]

``run`` makes the sizes (app.workers.tiers.mint_parent) of every photo in F:
one photo's sha-256 a line, in the order they are to be made. A line that is
anything else is exit 2 with nothing done. ``--with-masks`` adds each photo's
published masks (image_masks status ok), each right after its photo.
``--max-edge 512`` makes the sizes up to 512 px only; a later run without it
makes the rest.

WITHOUT --apply IT ONLY COUNTS: what is to make, what is done, what is
unknown. It writes nothing and never opens the store.

ONE SESSION AND ONE WRITING COMMIT PER PARENT (a photo or a mask), so a run stopped at
any point, killed included, goes on from the ledger (tier_parents) with the
same command and makes nothing twice. ``--limit`` and ``--budget-seconds``
stop it before the next parent; both are an ordinary end.

Memory: all threads share one DecodedBytes gate, and the process keeps to two
malloc arenas (_bound_arenas): 6 threads stay under 2 GB, giant parents included.

Output: the estate's log lines (app.telemetry). One app.item line for each
parent that is unknown, refused, failed or met an error, with its address and
the reason. The end line (app.end, repeated on job.end) covers the WHOLE list,
what earlier runs made included: photos_done and masks_done (``_made``: by this
run; ``_to_make``: still open), refused by reason, failed, errors, and
photo_sizes and mask_sizes: for each size name its count, average_bytes and
largest_bytes. ``status`` gives the same numbers for the whole ledger.
photos_looked_at is below photos_listed only after a stop on errors.

A photo that was taken down (app.publication.images_behind) is counted as
withheld and gets no sizes; sizes it has already stay counted, they are stored.

A store or database error leaves its parent open for the next run;
ERRORS_IN_A_ROW of them stop this one. An object that is not there or holds
other bytes is an error, but adds nothing to that row. Parents whose last try
failed come after all others, so that they cannot keep those from being made.

``--sandbox DIR`` uses ``DIR/masks.db`` (SQLite) and ``DIR/objects`` instead of
the configured database and bucket (the layout of ``app.cli.masks --sandbox``);
``--media-dir`` keeps the objects in another directory.

Exit status:
  0  the whole list is settled, or --limit or --budget-seconds ended the run
     (``why`` says which; read errors and failed there);
  1  parents failed: at the list's end, or stopped past MAX_FAILED;
  2  bad arguments (nothing ran), or a credential, right or table is missing;
  3  store or database errors: at the list's end, or stopped after
     ERRORS_IN_A_ROW. Run it again; what stays is in the app.item lines.
Failed outranks errors at the list's end. ``status``: 0, 2, or 3 when the
database does not answer.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
import re
import threading
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy import case, create_engine, func, select
from sqlalchemy.exc import DBAPIError, ProgrammingError
from sqlalchemy.orm import Session

from .. import telemetry
from ..models import ImageMask, PublicObject, PublicTier, TierParent
from ..object_store import LocalObjectStore, ObjectStore, S3ObjectStore
from ..publication import images_behind
from ..telemetry.db import name_connections
from ..telemetry.events import EventLines
from ..workers.raw_source import bucket_error_code, is_configuration_error
from ..workers.tiers import (
    LADDER,
    TIER_PIPELINE_VERSION,
    DecodedBytes,
    TierStoreError,
    mint_parent,
)
from .display_copy import BUCKET_CONFIG

EXIT_DONE = 0
EXIT_BREAKER = 1
EXIT_USAGE = EXIT_CONFIG = 2
EXIT_STOPPED = 3

END_OF_LIST = "end of list"

#: Store or database errors in a row that stop a run.
ERRORS_IN_A_ROW = 5
#: Failed parents (the making itself raised) past which a run stops.
MAX_FAILED = 25
#: Photos of the list looked up at once.
PAGE = 500
#: More would outgrow the database pool.
MAX_THREADS = 16

#: glibc's name for it (malloc.h).
_M_ARENA_MAX = -8

SERVICE = "mm-tiers"
_SHA256 = re.compile(r"[0-9a-f]{64}")
#: A parent's kind as the lines name it.
_KINDS = {"sanitized": "photo", "mask": "mask"}

Emit = Callable[[dict[str, Any]], None]
Sessions = Callable[[], Session]


class Refused(ValueError):
    """Bad arguments: nothing ran (exit 2)."""


# --------------------------------------------------------------------------
# the numbers
# --------------------------------------------------------------------------


class Sizes:
    """Count, average and largest bytes of the stored sizes, per kind and
    size name (a size at a parent's own edge under the name it is served at)."""

    def __init__(self) -> None:
        self._of: dict[tuple[str, int], tuple[int, int, int]] = {}

    def add(self, kind: str, edge: int, count: int, total: int, largest: int) -> None:
        name = next(n for n in LADDER if n >= edge)
        c, t, most = self._of.get((kind, name), (0, 0, 0))
        self._of[kind, name] = (c + count, t + total, max(most, largest))

    def of(self, kind: str) -> str:
        return json.dumps(
            {
                str(name): {
                    "count": count,
                    "average_bytes": round(total / count),
                    "largest_bytes": largest,
                }
                for (k, name), (count, total, largest) in sorted(self._of.items())
                if k == kind
            }
        )


@dataclass
class Numbers:
    """What the end line and ``status`` both say."""

    done: Counter[str] = field(default_factory=Counter)
    refused: Counter[str] = field(default_factory=Counter)
    failed: int = 0
    sizes: Sizes = field(default_factory=Sizes)

    def fields(self) -> dict[str, Any]:
        return {
            "photos_done": self.done["photo"],
            "masks_done": self.done["mask"],
            "refused": self.refused.total(),
            "refused_reasons": json.dumps(self.refused, sort_keys=True),
            "failed": self.failed,
            "photo_sizes": self.sizes.of("photo"),
            "mask_sizes": self.sizes.of("mask"),
        }


def ledger_numbers(db: Session) -> Numbers:
    """The whole ledger's numbers at the current pipeline version. Reads both
    tables whole: an operator's question, never a request's."""
    numbers = Numbers()
    for kind, state, reason, count in db.execute(
        select(PublicObject.kind, TierParent.state, TierParent.reason, func.count())
        .join(PublicObject, PublicObject.sha256 == TierParent.parent_sha256)
        .where(TierParent.pipeline_version == TIER_PIPELINE_VERSION)
        .group_by(PublicObject.kind, TierParent.state, TierParent.reason)
    ):
        if state == "done":
            numbers.done[_KINDS[kind]] += count
        elif state == "refused":
            numbers.refused[reason or ""] += count
        else:
            numbers.failed += count
    name = case(*((PublicTier.long_edge_px <= n, n) for n in LADDER)).label("name")
    for size in db.execute(
        select(
            PublicTier.parent_kind,
            name,
            func.count().label("stored"),
            func.sum(PublicTier.bytes).label("total"),
            func.max(PublicTier.bytes).label("largest"),
        )
        .where(PublicTier.pipeline_version == TIER_PIPELINE_VERSION)
        .group_by(PublicTier.parent_kind, name)
    ):
        numbers.sizes.add(
            _KINDS[size.parent_kind], size.name, size.stored, int(size.total), size.largest
        )
    return numbers


# --------------------------------------------------------------------------
# the list
# --------------------------------------------------------------------------


def read_list(path: str) -> list[str]:
    """The photos of the file, each once, in its order; ``Refused`` for a file
    that cannot be read, holds none, or has a line that is no sha-256."""
    try:
        lines = Path(path).read_text(encoding="utf-8").split("\n")
    except (OSError, ValueError) as exc:
        raise Refused(f"tiers run: cannot read --parents-file: {type(exc).__name__}") from exc
    if lines[-1] == "":
        lines.pop()
    for number, line in enumerate(lines, 1):
        if not _SHA256.fullmatch(line):
            raise Refused(f"tiers run: line {number} of --parents-file is not a sha-256")
    if not lines:
        raise Refused("tiers run: --parents-file names no photo")
    return list(dict.fromkeys(lines))


@dataclass(frozen=True)
class Parent:
    sha256: str
    kind: str


@dataclass(frozen=True)
class Page:
    """What the database knows of some photos of the list (and their masks)."""

    to_make: list[Parent] = field(default_factory=list)
    #: To make too; the last try failed.
    failed_before: list[Parent] = field(default_factory=list)
    done: list[Parent] = field(default_factory=list)
    refused: list[tuple[Parent, str]] = field(default_factory=list)
    unknown: list[tuple[Parent, str]] = field(default_factory=list)
    #: Photos taken down (or behind a deleted capture): no sizes are made of
    #: them, nor of masks no other photo here has.
    withheld: list[Parent] = field(default_factory=list)
    #: The done ones' sizes: kind, edge, bytes.
    sizes: list[tuple[str, int, int]] = field(default_factory=list)


def _page(db: Session, photos: Sequence[str], seen: set[str], config: Config) -> Page:
    """Sort ``photos``, and their published masks when asked for, by the
    ledger; a mask in ``seen`` (shared with an earlier photo) is left out."""
    kinds: dict[str, str] = {}
    for sha, kind in db.execute(
        select(PublicObject.sha256, PublicObject.kind).where(PublicObject.sha256.in_(photos))
    ):
        kinds[sha] = kind
    masks: dict[str, list[tuple[str, str | None]]] = {}
    if config.with_masks:
        for source, mask, mask_kind in db.execute(
            select(ImageMask.source_sha256, ImageMask.mask_sha256, PublicObject.kind)
            .outerjoin(PublicObject, PublicObject.sha256 == ImageMask.mask_sha256)
            .where(ImageMask.source_sha256.in_(photos), ImageMask.status == "ok")
            .order_by(ImageMask.id)
        ):
            masks.setdefault(source, []).append((mask or "", mask_kind))
    page = Page()
    parents: dict[str, Parent] = {}
    #: The photos each parent is made for: itself, or those a mask belongs to.
    photos_of: dict[str, list[str]] = {}
    for sha in photos:
        photo = Parent(sha, "photo")
        if kinds.get(sha) != "sanitized":
            page.unknown.append((photo, "not_a_registered_photo"))
            continue
        parents[sha] = photo
        photos_of[sha] = [sha]
        for mask, registered_as in masks.get(sha, []):
            if registered_as != "mask":
                page.unknown.append((Parent(mask, "mask"), "not_a_registered_mask"))
            elif mask not in seen:
                parents.setdefault(mask, Parent(mask, "mask"))
                photos_of.setdefault(mask, []).append(sha)
    ledger = {
        row.parent_sha256: row
        for row in db.execute(
            select(TierParent).where(
                TierParent.parent_sha256.in_(list(parents)),
                TierParent.pipeline_version == TIER_PIPELINE_VERSION,
            )
        ).scalars()
    }
    for sha, parent in parents.items():
        row = ledger.get(sha)
        if row is not None and row.state == "refused":
            page.refused.append((parent, row.reason or ""))
        elif row is not None and row.state == "done" and row.max_edge_px >= config.max_edge:
            page.done.append(parent)
        elif all(images_behind(db, photo) is None for photo in photos_of[sha]):
            if parent.kind == "photo":
                page.withheld.append(parent)
        elif row is not None and row.state == "failed":
            page.failed_before.append(parent)
        else:
            page.to_make.append(parent)
    for sha, edge, size in db.execute(
        select(PublicTier.parent_sha256, PublicTier.long_edge_px, PublicTier.bytes).where(
            PublicTier.parent_sha256.in_([p.sha256 for p in page.done]),
            PublicTier.pipeline_version == TIER_PIPELINE_VERSION,
            PublicTier.long_edge_px <= config.max_edge,
        )
    ):
        page.sizes.append((parents[sha].kind, edge, size))
    return page


# --------------------------------------------------------------------------
# the run
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Config:
    with_masks: bool = False
    max_edge: int = LADDER[-1]
    #: Parents made (or tried) at most.
    limit: int | None = None
    threads: int = 6
    budget_seconds: float | None = None

    def __post_init__(self) -> None:
        if not 1 <= self.threads <= MAX_THREADS:
            raise ValueError(f"--threads is 1 to {MAX_THREADS}")
        if self.limit is not None and self.limit < 1:
            raise ValueError("--limit is at least 1")
        if self.budget_seconds is not None and not self.budget_seconds > 0:
            raise ValueError("--budget-seconds must be above 0")


class _BetweenTransactions:
    """The store as ``mint_parent`` gets it here: each call first ends the
    session's transaction, so none is open while bytes travel. mint_parent has
    written nothing by then: its rows all come after its last put."""

    def __init__(self, store: ObjectStore, db: Session) -> None:
        self._store = store
        self._db = db

    def get(self, key: str) -> bytes:
        self._db.commit()
        return self._store.get(key)

    def put(self, key: str, data: bytes, content_type: str) -> None:
        self._db.commit()
        self._store.put(key, data, content_type)


class _GateBetweenTransactions(DecodedBytes):
    """The gate all threads share, as ``mint_parent`` gets it here: the session's
    transaction ends before the wait for room, so none is open while a picture
    is decoded and scaled (nothing is written by then, as above)."""

    def __init__(self, shared: DecodedBytes, db: Session) -> None:
        self.shared = shared
        self._db = db

    @contextlib.contextmanager
    def hold(self, size: int) -> Iterator[None]:
        self._db.commit()
        with self.shared.hold(size):
            yield


def _broken_object(exc: Exception) -> bool:
    """The store answered, and this one parent's object is not there or holds
    other bytes: says nothing about the next one."""
    return (
        isinstance(exc, FileNotFoundError | TierStoreError) or bucket_error_code(exc) == "NoSuchKey"
    )


class _Run:
    """One run over the list. Every field is read and written under ``lock``."""

    def __init__(
        self, sessions: Sessions, store: ObjectStore | None, photos: list[str], config: Config,
        emit: Emit,
    ) -> None:  # fmt: skip
        self.sessions = sessions
        self.store = store
        self.photos = photos
        self.config = config
        self.emit = emit
        self.started_at = time.monotonic()
        self.gate = DecodedBytes()
        self.lock = threading.RLock()
        self.position = 0
        self.seen: set[str] = set()
        self.waiting: deque[Parent] = deque()
        #: Made after everything else, so that they cannot keep it from being made.
        self.failed_before: deque[Parent] = deque()
        self.numbers = Numbers()
        self.open: Counter[str] = Counter()
        self.made: Counter[str] = Counter()
        self.sizes_made = 0
        self.unknown = 0
        self.withheld = 0
        self.tried = 0
        self.errors = 0
        self.errors_in_a_row = 0
        self.stop: tuple[int, str] | None = None

    # -- the list, a page at a time ------------------------------------------

    def read_page(self) -> None:
        """Look the next photos up. An error leaves them for the next call."""
        photos = self.photos[self.position : self.position + PAGE]
        db = self.sessions()
        try:
            page = _page(db, photos, self.seen, self.config)
        except Exception as exc:  # noqa: BLE001 -- counted: several in a row stop the run
            self.fault(Parent("", "list"), exc)
            return
        finally:
            with contextlib.suppress(Exception):
                db.close()
        self.position += len(photos)
        self.seen.update(p.sha256 for p in (*page.to_make, *page.failed_before, *page.done))
        self.seen.update(p.sha256 for p, _reason in page.refused)
        self.waiting.extend(page.to_make)
        self.failed_before.extend(page.failed_before)
        self.open.update(p.kind for p in (*page.to_make, *page.failed_before))
        self.numbers.done.update(p.kind for p in page.done)
        for kind, edge, size in page.sizes:
            self.numbers.sizes.add(kind, edge, 1, size, size)
        for parent, reason in page.refused:
            self.numbers.refused[reason] += 1
            self.item("refused", parent, reason)
        for parent, reason in page.unknown:
            self.unknown += 1
            self.item("unknown", parent, reason)
        for parent in page.withheld:
            self.withheld += 1
            self.item("withheld", parent, "not_live")

    def read_all(self) -> None:
        """Look up what is left of the list, to count it."""
        while self.position < len(self.photos) and self.stop is None:
            self.read_page()

    def next(self) -> Parent | None:
        """The next parent to make; None once the run is over."""
        with self.lock:
            budget, limit = self.config.budget_seconds, self.config.limit
            while self.stop is None:
                looked_at_all = self.position >= len(self.photos)
                if looked_at_all and not self.waiting and not self.failed_before:
                    self.stop = (EXIT_DONE, END_OF_LIST)
                elif budget is not None and time.monotonic() - self.started_at >= budget:
                    self.stop = (EXIT_DONE, "budget")
                elif limit is not None and self.tried >= limit:
                    self.stop = (EXIT_DONE, "limit")
                elif self.waiting or looked_at_all:
                    self.tried += 1
                    return (self.waiting or self.failed_before).popleft()
                else:
                    self.read_page()
            return None

    # -- one parent ----------------------------------------------------------

    def make(self, store: ObjectStore, parent: Parent) -> None:
        db = self.sessions()
        try:
            outcome = mint_parent(
                db,
                _BetweenTransactions(store, db),
                parent.sha256,
                max_edge=self.config.max_edge,
                gate=_GateBetweenTransactions(self.gate, db),
            )
            sizes = [(tier.long_edge_px, tier.bytes) for tier in outcome.tiers]
            db.commit()
        except Exception as exc:  # noqa: BLE001 -- counted; the parent stays open
            self.fault(parent, exc)
            return
        finally:
            with contextlib.suppress(Exception):
                db.close()  # rolls back what was not committed
        with self.lock:
            self.errors_in_a_row = 0
            if outcome.state == "failed":
                self.numbers.failed += 1
                self.item("failed", parent, outcome.reason or "")
                if self.numbers.failed > MAX_FAILED:
                    self.end(EXIT_BREAKER, "failures")
                return
            self.open[parent.kind] -= 1
            if outcome.state == "refused":
                self.numbers.refused[outcome.reason or ""] += 1
                self.item("refused", parent, outcome.reason or "")
                return
            self.made[parent.kind] += 1
            self.numbers.done[parent.kind] += 1
            self.sizes_made += outcome.minted
            for edge, size in sizes:
                self.numbers.sizes.add(parent.kind, edge, 1, size, size)

    def work(self, store: ObjectStore) -> None:
        try:
            while (parent := self.next()) is not None:
                self.make(store, parent)
        except BaseException as exc:
            with self.lock:  # a thread that dies must not look like a list that ended
                self.end(EXIT_BREAKER, f"program:{type(exc).__name__}")
            raise

    # -- what happened -------------------------------------------------------

    def end(self, code: int, why: str) -> None:
        """Stop on a fault; it outranks an ordinary end, the first one stays."""
        if self.stop is None or self.stop[0] == EXIT_DONE:
            self.stop = (code, why)

    def fault(self, parent: Parent, exc: Exception) -> None:
        with self.lock:
            self.errors += 1
            self.errors_in_a_row += not _broken_object(exc)
            self.item("error", parent, bucket_error_code(exc) or type(exc).__name__)
            if isinstance(exc, ProgrammingError) or is_configuration_error(exc):
                self.end(EXIT_CONFIG, "configuration")
            elif self.errors_in_a_row >= ERRORS_IN_A_ROW:
                self.end(EXIT_STOPPED, "errors in a row")

    def item(self, outcome: str, parent: Parent, reason: str) -> None:
        self.emit(
            {"event": "item", "outcome": outcome, "kind": parent.kind, "sha256": parent.sha256,
             "reason": reason}
        )  # fmt: skip


def _bound_arenas() -> None:
    """At most two malloc arenas from here on, as MALLOC_ARENA_MAX=2 sets at a
    start (glibc; elsewhere nothing happens): an arena per thread keeps freed
    pictures, and six threads with giant parents then pass 2 GB."""
    with contextlib.suppress(AttributeError):
        ctypes.CDLL(None).mallopt(_M_ARENA_MAX, 2)


def run_list(
    sessions: Sessions, store: ObjectStore | None, photos: list[str], config: Config, *, emit: Emit
) -> int:
    """Make the sizes of ``photos`` into ``store`` (None: only count); the
    exit status."""
    run = _Run(sessions, store, photos, config, emit)
    if store is not None:
        _bound_arenas()
        threads = [
            threading.Thread(target=run.work, args=(store,), daemon=True)
            for _ in range(config.threads)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    code, why = run.stop or (EXIT_DONE, END_OF_LIST)
    if code == EXIT_DONE:  # what a limit or a budget left is counted too
        run.stop = None
        run.read_all()
        code, why = run.stop or (code, why)
    if why == END_OF_LIST:  # nothing left to try, but not everything may be made
        code = EXIT_BREAKER if run.numbers.failed else EXIT_STOPPED if run.errors else code
    emit(
        {
            "event": "end",
            "why": why,
            "applied": store is not None,
            "photos_listed": len(photos),
            "photos_looked_at": run.position,
            "photos_to_make": run.open["photo"],
            "masks_to_make": run.open["mask"],
            "photos_made": run.made["photo"],
            "masks_made": run.made["mask"],
            "sizes_made": run.sizes_made,
            "unknown": run.unknown,
            "withheld": run.withheld,
            "errors": run.errors,
            **run.numbers.fields(),
        }
    )
    return code


# --------------------------------------------------------------------------
# the command line
# --------------------------------------------------------------------------


def _sessions(args: argparse.Namespace) -> Sessions:
    if args.sandbox is None:
        from .. import db as configured_db

        return configured_db.SessionLocal
    path = Path(args.sandbox) / "masks.db"
    if not path.is_file():
        raise Refused("tiers: --sandbox has no masks.db")
    engine = create_engine(
        f"sqlite:///{path}", connect_args={"check_same_thread": False, "timeout": 30}
    )
    return lambda: Session(engine, expire_on_commit=False)


def _media_store(args: argparse.Namespace, connections: int) -> ObjectStore:
    if args.media_dir or args.sandbox:
        return LocalObjectStore(args.media_dir or Path(args.sandbox) / "objects")
    from ..config import get_settings
    from ..s3 import s3_client

    client = s3_client(max_pool_connections=connections, **BUCKET_CONFIG)
    return S3ObjectStore(client=client, bucket=get_settings().s3_bucket)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app.cli.tiers",
        description="Make the display sizes of a list of photos (IMGREND).",
        allow_abbrev=False,
    )
    sub = p.add_subparsers(dest="command", required=True)
    c = Config()
    r = sub.add_parser("run", help="make the listed photos' sizes", allow_abbrev=False)
    r.add_argument("--parents-file", required=True, help="one photo's sha-256 a line")
    r.add_argument("--with-masks", action="store_true", help="and each photo's published masks")
    r.add_argument("--max-edge", type=int, choices=(512, LADDER[-1]), default=c.max_edge)
    r.add_argument("--limit", type=int, help="make at most N photos and masks")
    r.add_argument("--threads", type=int, default=c.threads)
    r.add_argument("--budget-seconds", type=float, help="start no photo or mask after S seconds")
    r.add_argument("--apply", action="store_true", help="write (default: count only)")
    r.add_argument("--media-dir", help="a local store instead of the bucket")
    s = sub.add_parser("status", help="count what the ledger holds", allow_abbrev=False)
    for command in (r, s):
        command.add_argument("--sandbox", help="use DIR/masks.db and DIR/objects")
    return p


def _run(args: argparse.Namespace, emit: Emit) -> int:
    try:
        config = Config(
            with_masks=args.with_masks,
            max_edge=args.max_edge,
            limit=args.limit,
            threads=args.threads,
            budget_seconds=args.budget_seconds,
        )
    except ValueError as exc:
        raise Refused(f"tiers run: {exc}") from exc
    sessions = _sessions(args)
    photos = read_list(args.parents_file)
    store = _media_store(args, max(10, 2 * config.threads)) if args.apply else None
    return run_list(sessions, store, photos, config, emit=emit)


def _status(args: argparse.Namespace, emit: Emit) -> int:
    db = _sessions(args)()
    try:
        numbers = ledger_numbers(db)
    except DBAPIError as exc:
        denied = isinstance(exc, ProgrammingError)
        why = "a right or a table is missing" if denied else "the database does not answer"
        emit({"event": "status", "why": why, "reason": type(exc.orig).__name__})
        return EXIT_CONFIG if denied else EXIT_STOPPED
    finally:
        db.close()
    emit({"event": "status", **numbers.fields()})
    return EXIT_DONE


_COMMANDS: dict[str, Callable[[argparse.Namespace, Emit], int]] = {"run": _run, "status": _status}
_SUMMARIZED: Iterable[str] = ("end", "status")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    log = telemetry.configure(SERVICE)
    telemetry.start_tracing(SERVICE)
    lines = EventLines(log, summarize=_SUMMARIZED)

    def body(run: telemetry.JobRun) -> int:
        # MEDIADB (U8): pg_stat_activity names this command and run
        name_connections(SERVICE, f"tiers-{args.command}", run.run_id)
        return _COMMANDS[args.command](args, lines)

    try:
        return telemetry.run_job(
            f"tiers-{args.command}",
            body,
            logger=log,
            counts=lambda code: {**lines.summary, "exit": code},
            ok=lambda code: code == EXIT_DONE,
        )
    except Refused:
        return EXIT_USAGE  # job.end says why (err)


if __name__ == "__main__":  # pragma: no cover - the module's entry point
    raise SystemExit(main())
