"""The picture store as a process: ``python -m app.picture_store.server``.

It listens for gRPC on one port (plain HTTP/2, the mesh in front of it does the TLS and names the caller) and for
the kubelet's ``GET /healthz`` on another. Every hour it sweeps each tenant's leftovers and writes the counters.
"""

from __future__ import annotations

import ctypes
import datetime as dt
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import grpc

from ..pictures import PictureDecoder
from ..telemetry import Logger, configure, process_logger, start_tracing
from .bucket import Bucket, s3_client
from .config import ConfigError, Settings, TenantSettings
from .desk import Desk
from .identity import Tenants
from .service import PictureService, add_to_server
from .store import Make, PictureStore

NAME = "picture-store"
#: Seconds.
SWEEP_EVERY = 3600
GRACE = 20


class Running:
    def __init__(
        self,
        server: grpc.Server,
        health: ThreadingHTTPServer,
        service: PictureService,
        stores: list[PictureStore],
        sweep_every: float,
    ) -> None:
        self._server = server
        self._health = health
        self._service = service
        self._stores = stores
        self._sweep_every = sweep_every
        self._stopping = threading.Event()
        self.sweeper = threading.Thread(target=self._sweep, name="sweep", daemon=True)
        self._healthy = threading.Thread(target=health.serve_forever, name="health", daemon=True)

    def start(self) -> None:
        self._server.start()
        self._healthy.start()
        self.sweeper.start()

    def stop(self, grace: float) -> None:
        """No new calls; the running ones get ``grace`` seconds. Health says 503 until the last one has ended."""
        self._stopping.set()
        self._health.RequestHandlerClass.healthy = False  # type: ignore[attr-defined]
        self._server.stop(grace).wait()
        self._health.shutdown()
        self._health.server_close()
        self.sweeper.join(grace)
        self._service.write_counters()

    def _sweep(self) -> None:
        while True:
            for store in self._stores:
                try:
                    removed = store.sweep(dt.datetime.now(dt.UTC))
                except Exception as error:  # one tenant's trouble is not the others'
                    process_logger().error(
                        "",
                        event="app.sweep_failed",
                        tenant=store.tenant,
                        reason=type(error).__name__,
                    )
                else:
                    process_logger().info(
                        "", event="app.sweep", tenant=store.tenant, removed=removed
                    )
            self._service.write_counters()
            if self._stopping.wait(self._sweep_every):
                return


def decoder_at(socket: str) -> Make:
    return PictureDecoder(socket).make_renditions


def start(
    settings: Settings,
    *,
    connect: Callable[[TenantSettings], Any],
    decoder: Callable[[str], Make] = decoder_at,
    sweep_every: float = SWEEP_EVERY,
) -> Running:
    """``connect`` makes one tenant's own S3 client. OSError or RuntimeError if a port is taken."""
    desk = Desk()
    stores, by_identity = [], {}
    for tenant in settings.tenants:
        bucket = Bucket(connect(tenant), tenant.bucket, tenant.name)
        store = PictureStore(tenant.name, bucket, desk, decoder(tenant.decoder_socket))
        stores.append(store)
        by_identity.update(dict.fromkeys(tenant.identities, store))
    service = PictureService(Tenants(by_identity), desk)
    server, _ = add_to_server(service, f"0.0.0.0:{settings.port}")
    health = ThreadingHTTPServer(("0.0.0.0", settings.health_port), _health_handler())
    running = Running(server, health, service, stores, sweep_every)
    names = ",".join(tenant.name for tenant in settings.tenants)
    process_logger().info("", event="app.started", tenants=names, port=settings.port)
    running.start()
    return running


def _health_handler() -> type[BaseHTTPRequestHandler]:
    class Health(BaseHTTPRequestHandler):
        healthy = True
        timeout = 5

        def do_GET(self) -> None:  # noqa: N802
            status = 404 if self.path != "/healthz" else 200 if self.healthy else 503
            self.send_response(status)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, *_: Any) -> None:
            """No line for every probe."""

    return Health


def _give_back_large_blocks() -> None:
    """Freed pictures go back to the system at once. By itself glibc raises its threshold for that to the largest
    block it has seen freed, and then keeps them in the heap of each thread, up to several times what is in use."""
    mmap_threshold = -3  # M_MMAP_THRESHOLD in <malloc.h>; once set, it stays
    ctypes.CDLL(None).mallopt(mmap_threshold, 256 * 1024)


def main(env: Mapping[str, str], wait: Callable[[], None]) -> int:
    _give_back_large_blocks()
    log = configure(NAME, env=env)
    # At LOG_LEVEL=debug the storage client writes headers and bodies.
    for name in ("boto3", "botocore", "s3transfer", "urllib3"):
        logging.getLogger(name).setLevel(logging.WARNING)
    start_tracing(NAME)
    try:
        running = start(Settings.from_env(env), connect=s3_client)
    except ConfigError as error:
        return _refuse(log, str(error))
    except (OSError, RuntimeError) as error:
        return _refuse(log, f"a port could not be opened ({type(error).__name__})")
    wait()
    running.stop(GRACE)
    log.info("", event="app.stopped")
    return 0


def _refuse(log: Logger, why: str) -> int:
    log.error(why, event="app.refused_to_start")
    return 2


def wait_for_signal() -> None:
    told = threading.Event()
    for number in (signal.SIGTERM, signal.SIGINT):
        signal.signal(number, lambda *_: told.set())
    told.wait()


if __name__ == "__main__":  # pragma: no cover -- the image's smoke test starts it
    sys.exit(main(os.environ, wait_for_signal))
