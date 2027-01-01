"""The picture store's settings. Anything missing or doubtful refuses the start.

Environment: ``PICTURES_REPLICAS`` (exactly 1), ``PICTURES_TENANTS_DIR``, and the ports ``PICTURES_PORT`` (50051) and
``PICTURES_HEALTH_PORT`` (8081).

One file per tenant in that folder, named ``<tenant>.json``::

    {
        "identities": ["<whole mesh identity>"],
        "endpoint_url": "https://...",
        "region": "...",
        "bucket": "...",
        "key_file": "/path/of/its/own/key.json",
        "decoder_socket": "/path/of/its/own/decoder.sock",
    }

and the key file, which nobody outside its owner and group may read::

    {"access_key": "...", "secret_key": "..."}

A second tenant needs two more files, a decoder of its own (app.pictures.server) and no change here. No two tenants may
share an identity, a bucket, a key or a decoder.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: As the mesh writes it: a lower-case DNS name.
IDENTITY = re.compile(r"(?=.{1,253}\Z)[a-z0-9-]+(\.[a-z0-9-]+)+")
#: One path segment of an object key.
_TENANT = re.compile(r"[a-z0-9][a-z0-9-]{0,62}")
_BUCKET = re.compile(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]")
#: A host and nothing else: no login, no path, no bucket (see _own_endpoints).
_ENDPOINT = re.compile(r"https://([a-z0-9-]+(?:\.[a-z0-9-]+)*)(?::[0-9]{1,5})?")
#: Without blanks, so that one key in two spellings cannot pass for two.
_KEY = re.compile(r"[!-~]+")
#: A whole path in its one plain spelling, so that two spellings of one socket cannot pass for two.
_SOCKET = re.compile(r"(/[A-Za-z0-9_-][A-Za-z0-9._-]*)+")
_NAMES = {"identities", "endpoint_url", "region", "bucket", "key_file", "decoder_socket"}
#: Written by the group, or anything at all by others. A mounted secret is root's and the pod group's: 0440.
_TOO_OPEN = 0o027


class ConfigError(Exception):
    """Names the variable or the file, never a value."""


@dataclass(frozen=True)
class TenantSettings:
    name: str
    identities: tuple[str, ...]
    endpoint_url: str
    region: str
    bucket: str
    decoder_socket: str
    access_key: str = field(repr=False)
    secret_key: str = field(repr=False)


@dataclass(frozen=True)
class Settings:
    tenants: tuple[TenantSettings, ...]
    port: int = 50051
    health_port: int = 8081

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Settings:
        if env.get("PICTURES_REPLICAS") != "1":
            raise ConfigError(
                "PICTURES_REPLICAS must be exactly 1: a delete stops a running put through this process's memory"
            )
        port = _port(env, "PICTURES_PORT", cls.port)
        health_port = _port(env, "PICTURES_HEALTH_PORT", cls.health_port)
        if port == health_port:
            raise ConfigError("PICTURES_HEALTH_PORT must differ from PICTURES_PORT")
        return cls(
            tenants=_tenants(Path(_text(env, "PICTURES_TENANTS_DIR"))),
            port=port,
            health_port=health_port,
        )


def _text(env: Mapping[str, str], name: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"{name} is not set")
    return value


def _port(env: Mapping[str, str], name: str, default: int) -> int:
    text = env.get(name, str(default))
    if not re.fullmatch(r"[1-9][0-9]{0,4}", text) or int(text) > 65535:
        raise ConfigError(f"{name} is not a port")
    return int(text)


def _tenants(folder: Path) -> tuple[TenantSettings, ...]:
    try:
        # A mounted folder also holds its own links, whose names start with a dot.
        files = [path for path in folder.iterdir() if not path.name.startswith(".")]
    except OSError:
        raise ConfigError("PICTURES_TENANTS_DIR cannot be read") from None
    if not files:
        raise ConfigError("PICTURES_TENANTS_DIR holds no tenant")
    tenants = tuple(sorted((_tenant(path) for path in files), key=lambda tenant: tenant.name))
    _unshared(tenants, "an identity", lambda t: t.identities)
    _unshared(tenants, "a bucket", lambda t: (t.bucket,))
    # Also catches one key copied into two files, which a look at the paths would miss.
    _unshared(tenants, "a key", lambda t: (t.access_key,))
    _unshared(tenants, "a key", lambda t: (t.secret_key,))
    _unshared(tenants, "a decoder", lambda t: (t.decoder_socket,))
    _own_endpoints(tenants)
    return tenants


def _own_endpoints(tenants: tuple[TenantSettings, ...]) -> None:
    """The client puts the bucket before the endpoint's host. An endpoint that has one already would lead elsewhere."""
    for tenant in tenants:
        for other in tenants:
            if tenant.endpoint_url.startswith(f"https://{other.bucket}."):
                raise ConfigError(f"{tenant.name}: endpoint_url names the bucket of {other.name}")


def _unshared(
    tenants: tuple[TenantSettings, ...],
    what: str,
    values: Callable[[TenantSettings], tuple[str, ...]],
) -> None:
    owner: dict[str, str] = {}
    for tenant in tenants:
        for value in values(tenant):
            if value in owner:
                raise ConfigError(f"{owner[value]} and {tenant.name} share {what}")
            owner[value] = tenant.name


def _tenant(path: Path) -> TenantSettings:
    name = path.name.removesuffix(".json")
    if name == path.name or not _TENANT.fullmatch(name):
        raise ConfigError(f"PICTURES_TENANTS_DIR: {path.name} is not <tenant>.json")
    given = _object(path, path.name, _NAMES)
    identities = given.pop("identities")
    if not (
        isinstance(identities, list)
        and identities
        and all(isinstance(i, str) and IDENTITY.fullmatch(i) for i in identities)
        and len(set(identities)) == len(identities)
    ):
        raise ConfigError(f"{path.name}: identities must be a list of whole mesh identities")
    texts = _texts(given, path.name)
    if not _ENDPOINT.fullmatch(texts["endpoint_url"]):
        raise ConfigError(f"{path.name}: endpoint_url must be https:// and a host, nothing more")
    if not _BUCKET.fullmatch(texts["bucket"]):
        raise ConfigError(f"{path.name}: bucket is not a bucket's name")
    if not _SOCKET.fullmatch(texts["decoder_socket"]):
        raise ConfigError(f"{path.name}: decoder_socket is not a whole path")
    key_file = Path(texts.pop("key_file"))
    label = f"{path.name}: key_file"
    key = _texts(_object(key_file, label, {"access_key", "secret_key"}, private=True), label)
    for half, value in key.items():
        if not _KEY.fullmatch(value):
            raise ConfigError(f"{label}: {half} holds a blank or a character no key has")
    return TenantSettings(name=name, identities=tuple(identities), **texts, **key)


def _texts(given: Mapping[str, Any], label: str) -> dict[str, str]:
    for name, value in given.items():
        if not isinstance(value, str) or not value.strip():
            raise ConfigError(f"{label}: {name} is empty or not text")
    return dict(given)


def _object(path: Path, label: str, names: set[str], *, private: bool = False) -> dict[str, Any]:
    """The JSON object in a file, with exactly these names, each once."""

    def once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        if len({name for name, _ in pairs}) != len(pairs):
            raise ValueError
        return dict(pairs)

    try:
        with path.open("rb") as file:
            # Asked of the open file, so it cannot be another one than the one that is read.
            if private and os.fstat(file.fileno()).st_mode & _TOO_OPEN:
                raise ConfigError(f"{label} can be read or changed by others")
            given = json.loads(file.read(), object_pairs_hook=once)
    except OSError:
        raise ConfigError(f"{label} cannot be read") from None
    except ValueError:
        raise ConfigError(f"{label} is not one JSON object") from None
    if not isinstance(given, dict) or set(given) != names:
        raise ConfigError(f"{label} must hold exactly: {', '.join(sorted(names))}")
    return given
