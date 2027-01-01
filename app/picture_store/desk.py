"""Who may work on what, now: a few places, one worker per id, and a delete that beats every put.

All of it lives in this process's memory. That is right with ONE replica only; app.picture_store.config refuses to
start with any other number.
"""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

#: (tenant, picture id)
Key = tuple[str, str]

#: Erased ids remembered, oldest forgotten first. A caller never uses an id again, so this only catches late puts.
MOST_ERASED = 100_000


class Busy(Exception):
    """A place, or the id, did not become free in time. ``reason`` is one word for the log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class Stopped(Exception):
    """This put must not go on. ``by_delete``: its picture is being erased, or was; else its caller has gone."""

    def __init__(self, by_delete: bool) -> None:
        super().__init__(by_delete)
        self.by_delete = by_delete


class Budget:
    """The time one call has left."""

    def __init__(self, seconds: float) -> None:
        self._end = time.monotonic() + seconds

    def left(self) -> float:
        return max(0.0, self._end - time.monotonic())


@dataclass(frozen=True)
class Room:
    """A kind of place: how many work in it at once, and how many more may wait. The rest is sent away at once."""

    name: str
    places: int
    waiting: int
    #: Whose room it is. Each tenant has its own.
    tenant: str = ""

    def full(self) -> str:
        return f"full_{self.name}"


class Ticket:
    """One running put. ``stop`` is set from other threads; the put looks at it between its steps."""

    def __init__(self) -> None:
        self.stop = threading.Event()
        self.by_delete = False

    def check(self) -> None:
        if self.stop.is_set():
            raise Stopped(self.by_delete)


@dataclass
class _Id:
    held: bool = False
    deletes: int = 0
    puts: set[Ticket] = field(default_factory=set)

    def unused(self) -> bool:
        return not (self.held or self.deletes or self.puts)


class Desk:
    def __init__(self) -> None:
        self._changed = threading.Condition()
        self._ids: dict[Key, _Id] = {}
        self._erased: dict[Key, None] = {}
        self._working: Counter[Room] = Counter()
        self._waiting: Counter[Room] = Counter()

    @contextmanager
    def put(self, key: Key) -> Iterator[Ticket]:
        """Announce a put, so that a delete can stop it wherever it is. Refused for an id this process has erased."""
        ticket = Ticket()
        with self._changed:
            if key in self._erased:
                raise Stopped(by_delete=True)
            entry = self._ids.setdefault(key, _Id())
            entry.puts.add(ticket)
        try:
            yield ticket
        finally:
            with self._changed:
                entry.puts.discard(ticket)
                self._tidy(key)

    def caller_gone(self, ticket: Ticket) -> None:
        with self._changed:
            ticket.stop.set()
            self._changed.notify_all()

    @contextmanager
    def place(self, room: Room, seconds: float, ticket: Ticket | None = None) -> Iterator[None]:
        def free() -> bool:
            return self._working[room] < room.places

        with self._changed:
            if not free() and self._waiting[room] >= room.waiting:
                raise Busy(room.full())
            self._waiting[room] += 1
            try:
                self._wait(free, seconds, ticket, room.full())
            finally:
                self._waiting[room] -= 1
            self._working[room] += 1
        try:
            yield
        finally:
            with self._changed:
                self._working[room] -= 1
                self._changed.notify_all()

    @contextmanager
    def holding(self, key: Key, seconds: float, ticket: Ticket | None = None) -> Iterator[None]:
        """Alone on this id. A put passes its ticket, so that it stops waiting when it is stopped."""
        with self._changed:
            entry = self._ids.setdefault(key, _Id())
            self._wait(lambda: not entry.held, seconds, ticket, "id_in_use")
            entry.held = True
        try:
            yield
        finally:
            self._release(key)

    @contextmanager
    def deleting(self, key: Key, seconds: float) -> Iterator[None]:
        """Alone on this id, with every put of it stopped and no later one let in."""
        with self._changed:
            self._erased[key] = None
            if len(self._erased) > MOST_ERASED:
                del self._erased[next(iter(self._erased))]
            entry = self._ids.setdefault(key, _Id())
            entry.deletes += 1
            for ticket in entry.puts:
                ticket.by_delete = True
                ticket.stop.set()
            self._changed.notify_all()
        try:
            with self.holding(key, seconds):
                yield
        finally:
            with self._changed:
                entry.deletes -= 1
                self._tidy(key)

    @contextmanager
    def if_unused(self, key: Key) -> Iterator[bool]:
        """For the sweep: alone on this id, or False at once if anything at all is going on with it."""
        with self._changed:
            free = key not in self._ids
            if free:
                self._ids[key] = _Id(held=True)
        try:
            yield free
        finally:
            if free:
                self._release(key)

    def putting(self, key: Key) -> bool:
        with self._changed:
            return key in self._ids and bool(self._ids[key].puts)

    def waiting(self) -> int:
        with self._changed:
            return self._waiting.total()

    def idle(self) -> bool:
        with self._changed:
            return not self._ids and not self._working.total()

    def _wait(
        self, free: Callable[[], bool], seconds: float, ticket: Ticket | None, reason: str
    ) -> None:
        def stopped() -> bool:
            return ticket is not None and ticket.stop.is_set()

        came_free = self._changed.wait_for(lambda: stopped() or free(), seconds)
        if ticket is not None:
            ticket.check()
        if not came_free:
            # Made here, never kept in a variable: its traceback would then hold itself, and with it the caller's
            # picture, until Python's garbage collector comes by.
            raise Busy(reason)

    def _release(self, key: Key) -> None:
        with self._changed:
            self._ids[key].held = False
            self._tidy(key)

    def _tidy(self, key: Key) -> None:
        if self._ids[key].unused():
            del self._ids[key]
        self._changed.notify_all()
