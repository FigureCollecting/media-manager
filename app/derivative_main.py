"""The public derivative origin: ``GET``/``HEAD /d/<64 lowercase hex>`` and
``/d/<64 lowercase hex>/<128, 256, 512, 1024 or 2048>``.

Its contract is fc-infra ``nodes/fc-app-01/edge/README.md``, "The public image
address (ADDR-1)": ``MEDIA_PUBLIC_BASE_URL = https://images.figurecollecting.com/d``
names every derivative and every mask a client is sent, and this app is what
answers it.

A SEPARATE ASGI APP, NEVER ``app.main`` (image track I11): ``app.main`` mounts
every router -- auth, images, the integer-id serve routes, external refs,
albums -- and none of them may be reachable through the public address.
This app mounts exactly ``/healthz``, ``/d/{sha256}`` and
``/d/{sha256}/{size}``; anything else, including any other method on
``/d/``, is a bodiless 404.

A SIZE UNDER ITS PARENT'S ADDRESS. ``/d/<sha of a photo or mask>/<size>``
answers one of its stored sizes, once MEDIA_TIERS_SERVED is set (a 404 until
then, read from nothing). ``size`` is a name, one for each stored file
(app.workers.tiers.edge_named). The PARENT is judged, on every request, as at
its own address (app.publication.size_servable); the ETag and the check of
the bytes are the size's own sha-256, and the parent's bytes are never read.

THE ADDRESS IS THE CAPABILITY. Only rows of ``public_objects`` are served --
our clean derivatives and our masks -- and, once MEDIA_TIERS_SERVED is set,
rows of ``public_tiers`` (IMGREND: their display-sized renditions, each at
its own sha, looked up only after a miss in ``public_objects`` and served
exactly while its parent is: app.publication.tier_servable). An original's
bytes are never registered, so an original, a held mask or any other stored
object has no address here. The one overlap is an original whose bytes ARE one of our
objects -- a clean copy captured again, before or after it was minted, or
a mask or cut-out captured after it was registered (before, the
registration refuses those bytes): it is linked behind the object by those
bytes, so a clean copy is judged with it and a mask or cut-out is served
only while it is live. A registered
object is served only while app.publication.servable says so: a
soft-deleted image or version, a withdrawn mask, a mask whose image is no
longer mask-eligible, or a mask of a revoked store (MASK-G, from the moment
the revocation is committed) is a 404. The bytes are re-hashed before they
are sent: content cached forever on phones must be exactly what its address
names, and a store that returns anything else is a 500 that is never cached.

CACHING. ``public, max-age=31536000, immutable``: the address can never name
other bytes (a size's never does within one TIER_PIPELINE_VERSION: the first
one registered is kept; after a new version a cached copy stays the old
encoding of the same picture). The request's ``Cache-Control``/``Pragma``/``If-None-Match`` are
not read -- the app's service worker sends ``no-cache`` on every fetch, and
the answer is the same bytes whatever it asks. 404s and 500s are
``no-store`` -- a judgment that raises included: a mask registered tomorrow
must not be shadowed by a cached miss today.

CORS. Every answer carries the constant ``Access-Control-Allow-Origin: *``,
never credentials and never a ``Vary``: the service worker must read the
bytes to cache them and the case view composites the mask over its
derivative, neither of which an opaque response allows. The bytes are public
and immutable, and the edge in front of this app (Cloudflare, by default)
keys its cache on the URL alone and replays the stored headers to every
later request, so an answer that varied with the request's ``Origin`` would
hand the first requester's CORS headers to everyone for a year. A bodiless
404 or 500 carries it too, so a cross-origin reader sees the real status
rather than a CORS failure.
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request, Response
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.orm import Session

from . import telemetry
from .config import Settings, get_settings
from .db import get_db
from .models import PublicObject, PublicTier
from .object_store import ObjectStore, S3ObjectStore
from .publication import servable, size_servable, store_revocations, tier_servable
from .telemetry.db import name_connections
from .telemetry.http import AccessLogMiddleware

logger = logging.getLogger(__name__)

#: The whole grammar, matched on the path as the server presents it (ASGI
#: ``raw_path``, not the decoded path), so a percent-encoded alias
#: (``/d%2F<sha>``, ``/d/%62...``) is not the address.
_DERIVATIVE_PATH = re.compile(rb"/d/[0-9a-f]{64}(/(128|256|512|1024|2048))?")

IMMUTABLE = "public, max-age=31536000, immutable"

_HARDENING = {
    "Access-Control-Allow-Origin": "*",
    "X-Content-Type-Options": "nosniff",
    "Cross-Origin-Resource-Policy": "cross-origin",
    "Content-Security-Policy": "default-src 'none'; sandbox",
}


def get_object_store() -> ObjectStore:
    return S3ObjectStore()


def _bare(status: int) -> Response:
    """A bodiless, never-cached answer for anything that is not a hit."""
    return Response(status_code=status, headers={"Cache-Control": "no-store", **_HARDENING})


SERVICE = "media-origin"
telemetry.start_tracing(SERVICE)
name_connections(SERVICE, "http")  # MEDIADB (U8): pg_stat_activity names the pod
#: The http.in lines' logger: one line per request, the template as call (never the sha a client sent).
LOG = telemetry.Logger(service=telemetry.service_name(SERVICE))


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    log = telemetry.configure(SERVICE, level=get_settings().log_level)
    log.info("media-origin started", event="app.start")
    yield
    log.info("media-origin stopping", event="app.stop")


app = FastAPI(
    title="media-manager derivative origin",
    openapi_url=None,
    docs_url=None,
    redoc_url=None,
    lifespan=lifespan,
)


@app.middleware("http")
async def only_the_grammar(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Everything that is not GET/HEAD /d/<64 lowercase hex>, alone or with
    one of the five size names (no query), or GET /healthz, as the server presents it, is a 404 -- decided before any
    route, database or store. The app cannot see what the server drops
    before it: uvicorn strips an empty ``?`` and a ``#fragment``, so
    ``/d/<sha>?`` reaches it as ``/d/<sha>`` (the same bytes, harmless)."""
    raw = request.scope.get("raw_path") or request.url.path.encode()
    method = request.method
    if method == "GET" and raw == b"/healthz":
        return await call_next(request)
    if method in ("GET", "HEAD") and _DERIVATIVE_PATH.fullmatch(raw) and not request.url.query:
        return await call_next(request)
    return _bare(404)


# Outermost: the grammar's own 404s get their line too (call 'GET <unmatched>').
app.add_middleware(AccessLogMiddleware, logger=LOG)


@app.get("/healthz")
def healthz(db: Session = Depends(get_db)) -> Response:  # noqa: B008
    try:
        db.execute(text("SELECT 1"))
    except Exception:
        return JSONResponse(status_code=503, content={"status": "degraded"})
    return JSONResponse(content={"status": "ok"})


@app.api_route("/d/{sha256}", methods=["GET", "HEAD"])
def derivative(
    sha256: str,
    db: Session = Depends(get_db),  # noqa: B008
    store: ObjectStore = Depends(get_object_store),  # noqa: B008
    settings: Settings = Depends(get_settings),  # noqa: B008
) -> Response:
    found: PublicObject | PublicTier | None
    try:
        found = db.get(PublicObject, sha256)
        if found is not None:
            live = servable(
                db,
                found,
                settings.mask_store_grants,
                store_revocations(db, settings.mask_store_revoked),
            )
            found = found if live else None
        elif settings.media_tiers_served:
            found = tier_servable(
                db, sha256, settings.mask_store_grants, configured=settings.mask_store_revoked
            )
    except Exception as exc:
        logger.error("derivative_unjudged", extra={"sha256": sha256, "error": type(exc).__name__})
        return _bare(500)
    return _bare(404) if found is None else _send(found, store)


@app.api_route("/d/{sha256}/{size}", methods=["GET", "HEAD"])
def derivative_size(
    sha256: str,
    size: int,
    db: Session = Depends(get_db),  # noqa: B008
    store: ObjectStore = Depends(get_object_store),  # noqa: B008
    settings: Settings = Depends(get_settings),  # noqa: B008
) -> Response:
    if not settings.media_tiers_served:
        return _bare(404)
    try:
        found = size_servable(
            db, sha256, size, settings.mask_store_grants, configured=settings.mask_store_revoked
        )
    except Exception as exc:
        logger.error(
            "derivative_unjudged",
            extra={"sha256": sha256, "size": size, "error": type(exc).__name__},
        )
        return _bare(500)
    return _bare(404) if found is None else _send(found, store)


def _send(obj: PublicObject | PublicTier, store: ObjectStore) -> Response:
    """``obj``'s bytes, checked against its own sha-256; a 500 when the store
    does not hold exactly them."""
    sha256 = obj.sha256
    try:
        data = store.get(obj.storage_key)
    except Exception as exc:
        logger.error("derivative_unreadable", extra={"sha256": sha256, "error": type(exc).__name__})
        return _bare(500)
    if hashlib.sha256(data).hexdigest() != sha256:
        logger.error("derivative_integrity_mismatch", extra={"sha256": sha256})
        return _bare(500)

    headers = {"Cache-Control": IMMUTABLE, "ETag": f'"{sha256}"', **_HARDENING}
    return Response(content=data, media_type=obj.mime, headers=headers)
