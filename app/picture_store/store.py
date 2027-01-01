"""One tenant's pictures in its bucket: ``<tenant>/<picture id>/<rendition>``, and ``manifest`` as commit mark.

A picture is there when its manifest AND at least one of its files are. The manifest is written last and erased
first. So a kill at any step leaves either a whole picture or leftovers that nobody sees, and a manifest that lands
late, after an erase, shows nothing. The sweep removes leftovers after an hour.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import uuid
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import groupby

from ..pictures import Cancelled, Code, Limits, Pictures, PictureStepFault, Refused
from ..pictures.client import GRACE_SECONDS
from ..telemetry import process_logger
from .bucket import MAX_OBJECT, Bucket, Entry, Missing, StorageError
from .desk import Budget, Desk, Key, Stopped, Ticket

MANIFEST = "manifest"
#: The picture step's names for its five files, which are also their names in the bucket.
FILES = frozenset({"webp-512", "webp-1024", "webp-1600", "jpeg-1024", "master-2048"})
#: Leftovers younger than this may belong to a put that still runs.
LEFTOVER_AGE = dt.timedelta(hours=1)
#: The longest one tenant's sweep may read its listing, in seconds: the next tenant's comes after it.
LONGEST_SWEEP = 600
_SHA256 = re.compile(r"[0-9a-f]{64}")

#: ``make_renditions`` of this tenant's own decoder: (data, limits=..., cancel=...)
Make = Callable[..., Pictures]


class NotFound(Exception):
    """No such picture for this tenant."""


class AlreadyExists(Exception):
    """This id holds a picture made from other bytes."""


@dataclass(frozen=True)
class FileInfo:
    name: str
    mime_type: str
    width: int
    height: int
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        _check(self.sha256, (self.mime_type,), (self.width, self.height, self.size_bytes))


@dataclass(frozen=True)
class Manifest:
    #: Of the bytes that were sent. They themselves are never stored.
    sha256: str
    size_bytes: int
    pipeline_version: str
    files: tuple[FileInfo, ...]

    def __post_init__(self) -> None:
        _check(self.sha256, (self.pipeline_version,), (self.size_bytes,))

    def to_json(self) -> bytes:
        files = [vars(info) for info in self.files]
        return json.dumps({"v": 1, **vars(self), "files": files}).encode()

    @classmethod
    def from_json(cls, data: bytes) -> Manifest:
        given = json.loads(data)
        if given.pop("v") != 1:
            raise ValueError
        files = tuple(FileInfo(**info) for info in given.pop("files"))
        if {info.name for info in files} != FILES:
            raise ValueError
        return cls(files=files, **given)

    def file(self, name: str) -> FileInfo:
        return next(info for info in self.files if info.name == name)


def _check(sha256: str, texts: tuple[str, ...], numbers: tuple[int, ...]) -> None:
    """A manifest is read back from the bucket, and its JSON may hold any type. A bool is no number here."""
    if not (
        _SHA256.fullmatch(sha256)
        and all(type(text) is str for text in texts)
        and all(type(number) is int and 0 <= number < 2**31 for number in numbers)
    ):
        raise ValueError


def is_picture_id(text: str) -> bool:
    """A UUID as it is written: lower case, with dashes. Anything else could name another object key."""
    try:
        return str(uuid.UUID(text)) == text
    except ValueError:
        return False


class PictureStore:
    def __init__(self, tenant: str, bucket: Bucket, desk: Desk, make: Make) -> None:
        self.tenant = tenant
        self._bucket = bucket
        self._desk = desk
        self._make = make

    def put(self, picture_id: str, data: bytes, ticket: Ticket, budget: Budget) -> Manifest:
        """Make and store the five files. One put at a time: this tenant's decoder takes one picture."""
        digest = hashlib.sha256(data).hexdigest()
        with self._desk.holding(self._key(picture_id), budget.left(), ticket):
            there = _names(self._bucket.list(f"{picture_id}/"))
            if _is_picture(there):
                manifest = self._manifest(picture_id)
                if manifest.sha256 != digest:
                    raise AlreadyExists
                if there >= FILES:
                    return manifest
            if there:
                self._erase(picture_id)
            try:
                made = self._make(data, limits=_limits(budget), cancel=ticket.stop)
            except Cancelled:
                raise Stopped(ticket.by_delete) from None
            if {file.name for file in made.renditions} != FILES:
                raise PictureStepFault("the step did not give the five files")
            try:
                return self._write(picture_id, len(data), digest, made, ticket, budget)
            except Exception:
                self._clean_up(picture_id)
                raise

    def _write(
        self,
        picture_id: str,
        size: int,
        digest: str,
        made: Pictures,
        ticket: Ticket,
        budget: Budget,
    ) -> Manifest:
        files = []
        for file in made.renditions:
            _go_on(ticket, budget)
            self._bucket.put(f"{picture_id}/{file.name}", file.data, file.mime)
            sha256 = hashlib.sha256(file.data).hexdigest()
            files.append(
                FileInfo(file.name, file.mime, file.width, file.height, len(file.data), sha256)
            )
        manifest = Manifest(digest, size, made.pipeline_version, tuple(files))
        _go_on(ticket, budget)
        self._bucket.put(f"{picture_id}/{MANIFEST}", manifest.to_json(), "application/json")
        # Stopped or too late during that last write: the caller is told so, and then nothing may be left.
        _go_on(ticket, budget)
        return manifest

    def get(self, picture_id: str, name: str) -> tuple[FileInfo, bytes]:
        """The whole file, checked before the first byte of it is passed on."""
        try:
            manifest = self._manifest(picture_id)
            data = self._bucket.get(f"{picture_id}/{name}")
        except Missing:
            raise NotFound from None
        info = manifest.file(name)
        if hashlib.sha256(data).hexdigest() != info.sha256:
            raise StorageError("file_differs_from_manifest")
        return info, data

    def delete(self, picture_id: str, seconds: float) -> int:
        """Stop a put of this id, then erase. The number of objects removed, once none is left."""
        with self._desk.deleting(self._key(picture_id), seconds):
            return self._erase(picture_id)

    def page(self, size: int, after: str | None, budget: Budget) -> tuple[list[str], bool]:
        """Up to ``size`` ids above ``after``, and whether there are more."""
        ids: list[str] = []
        # "0" is the character after "/": past every object of that picture, before any of the next.
        for picture_id, entries in self._prefixes(budget, f"{after}0" if after else ""):
            if _is_picture(_names(entries)):
                if len(ids) == size:
                    return ids, True
                ids.append(picture_id)
        return ids, False

    def sweep(self, now: dt.datetime) -> int:
        """Remove what has no manifest after an hour. Never touches an id that is being worked on."""
        removed = 0
        for picture_id, entries in self._prefixes(Budget(LONGEST_SWEEP)):
            if not _is_leftover(entries, now):
                if _is_picture(_names(entries)) and not _names(entries) >= FILES:
                    self._warn("app.picture_damaged", picture_id, "file_missing")
                continue
            with self._desk.if_unused(self._key(picture_id)) as free:
                # Look again: a put may have ended since the listing.
                if free and _is_leftover(list(self._bucket.list(f"{picture_id}/")), now):
                    try:
                        self._erase(picture_id)
                        removed += 1
                    except StorageError as error:
                        self._warn("app.picture_left_behind", picture_id, error.reason)
        return removed

    def _key(self, picture_id: str) -> Key:
        return self.tenant, picture_id

    def _manifest(self, picture_id: str) -> Manifest:
        data = self._bucket.get(f"{picture_id}/{MANIFEST}")
        try:
            return Manifest.from_json(data)
        except (ValueError, TypeError, KeyError, AttributeError):
            raise StorageError("unreadable_manifest") from None

    def _erase(self, picture_id: str) -> int:
        removed: set[str] = set()
        for _ in range(3):
            there = [entry.name for entry in self._bucket.list(f"{picture_id}/")]
            if not there:
                return len(removed)
            for name in sorted(there, key=lambda name: name != f"{picture_id}/{MANIFEST}"):
                self._bucket.delete(name)
            removed.update(there)
        raise StorageError("not_empty_after_erase")

    def _clean_up(self, picture_id: str) -> None:
        try:
            self._erase(picture_id)
        except StorageError as error:
            self._warn("app.picture_left_behind", picture_id, error.reason)

    def _prefixes(self, budget: Budget, after: str = "") -> Iterator[tuple[str, list[Entry]]]:
        listing = _in_time(self._bucket.list(after=after), budget)
        for picture_id, entries in groupby(listing, lambda entry: entry.name.partition("/")[0]):
            if is_picture_id(picture_id):
                yield picture_id, list(entries)

    def _warn(self, event: str, picture_id: str, reason: str) -> None:
        process_logger().warn(
            "", event=event, tenant=self.tenant, picture_id=picture_id, reason=reason
        )


def _in_time(entries: Iterable[Entry], budget: Budget) -> Iterator[Entry]:
    for entry in entries:
        if not budget.left():
            raise Refused(Code.TIMED_OUT)
        yield entry


def _names(entries: Iterable[Entry]) -> set[str]:
    return {entry.name.partition("/")[2] for entry in entries}


def _is_picture(names: set[str]) -> bool:
    return MANIFEST in names and bool(names & FILES)


def _is_leftover(entries: list[Entry], now: dt.datetime) -> bool:
    return (
        bool(entries)
        and not _is_picture(_names(entries))
        and max(entry.modified for entry in entries) < now - LEFTOVER_AGE
    )


def _limits(budget: Budget) -> Limits:
    """The step's usual limits within the time left, and no more files than a get reads back. A decoder that hangs is
    given up only ``GRACE_SECONDS`` after its time, and the caller must still be there to hear it."""
    limits, left = Limits(), budget.left()
    return replace(
        limits,
        max_output=MAX_OBJECT,
        wall_seconds=min(limits.wall_seconds, max(left - GRACE_SECONDS, left / 2)),
    )


def _go_on(ticket: Ticket, budget: Budget) -> None:
    ticket.check()
    if not budget.left():
        raise Refused(Code.TIMED_OUT)
