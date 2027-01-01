"""Who is calling: the mesh identity of the caller, through one small exact map to that tenant's own store.

The mesh proxy in front of this port writes ``l5d-client-id`` from the caller's certificate. It replaces every value
a client sent and removes the header when there is no certificate, so exactly one value is the only honest case.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from .store import PictureStore

HEADER = "l5d-client-id"


class NoIdentity(Exception):
    """Not one identity: none, an empty one, or several (then the mesh did not write them)."""


class UnknownIdentity(Exception):
    """Nobody's identity here."""


class Tenants:
    def __init__(self, stores: Mapping[str, PictureStore]) -> None:
        self._stores = dict(stores)

    def names(self) -> set[str]:
        return {store.tenant for store in self._stores.values()}

    def of(self, identity: str) -> PictureStore:
        """The store of exactly this identity. There is no default."""
        store = self._stores.get(identity)
        if store is None:
            raise UnknownIdentity
        return store


def caller(metadata: Iterable[tuple[str, str | bytes]]) -> str:
    values = [value for key, value in metadata if key == HEADER]
    if len(values) != 1 or not values[0] or isinstance(values[0], bytes):
        raise NoIdentity
    return values[0]
