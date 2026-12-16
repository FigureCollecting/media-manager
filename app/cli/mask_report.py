"""MM-REPORT-1: replay the media DB's clean copies and masks into the spine.

    python -m app.cli.mask_report [--dry-run] [--spine-url URL] [--batch-size N]
        [--lease-seconds S] [--deadline-seconds S] [--max-attempts N] [--restart]
        [--sandbox DIR] [--allow-withdrawals N]

Runs in the cluster as the ``mm-report`` Job (namespace ``media``, service
account ``media-report``): it reads the media DB (``DATABASE_URL``) and calls
media.v1 SpineMedia at ``SPINE_MEDIA_URL``
(``http://ingest-server.fc.svc.cluster.local:50063``) in plaintext through its
Linkerd proxy, which carries the call over mTLS under that identity. What it
sends, in what order, and how it resumes: app.spine.replay.

``--dry-run`` reads the media DB and prints every call it would make; it
opens no gRPC channel and writes nothing. ``--restart`` abandons an
unfinished run and starts over (by default an unfinished run is resumed
after its cursor). ``--sandbox DIR`` reads ``DIR/masks.db`` (SQLite) instead
of DATABASE_URL.

SHOW-404 B1: the replay judges every mask by MASK_STORE_GRANTS, as the
origin does, so it refuses to run (exit 2, nothing read or sent) when the
grants name no store domain (missing, empty, ``{}`` or ``null``). The
withdrawals of its own judgment are held to the end of the run and sent
only under the withdrawal limit (app.workers.withdrawal_limit: 500, or 1 %
of the masks judged); over it, none is sent (``app.withdrawal_limit`` says
why, exit 1). ``--allow-withdrawals N`` allows up to N for this one run,
printed on stderr and logged (``app.withdrawal_allowance``, warn).

Output (LG-U11): the estate's log line on stdout (app.telemetry), one run =
one root span. ``job.start``; one line per replay event, ``event`` being
``app.plan``, ``app.resume``, ``app.would_send`` (dry run), ``app.batch``
(counts per RPC, stored/matched, warnings, refusals by status),
``app.stopped``, ``app.done``, the event's fields snake_case and a nested
one as one-line JSON; then ``job.end`` with the plan's sizes, the ledger's
counts and ``exit``. Each batch is an ITEM (fc-shared's job model): a new
root trace linked to the run, holding its app.batch line and an rpc.out line
per call; every SpineMedia call carries its batch's traceparent, so the
spine's rpc.in lines are in that batch's trace. Every line carries run_id.

Exit status: 0 done; 1 done, but something did not land in this run or an
earlier attempt of it (a refusal, a value not sent, a mask with no public
object, a mask whose derivative this run reported and the spine still
does not have, or withdrawals held back by the withdrawal limit; a dry run
over the limit too); 2 bad arguments or no granted store domain (nothing ran); 3 stopped, resumable: run it
again (a spine that ignores the origin filter stops it too). A mask whose
copy's originals the spine has no depiction for is an ``orphan`` (named in
the batch line), not a failure.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import grpc
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from .. import telemetry
from ..spine.media_client import (
    DEFAULT_DEADLINE_SECONDS,
    DEFAULT_LEASE_SECONDS,
    RetryPolicy,
    SpineMediaClient,
    open_channel,
    target_from_url,
)
from ..spine.replay import ReplayConfig, run_replay
from ..telemetry.db import name_connections
from ..telemetry.events import EventLines
from ..workers.mask_policy import require_store_grants
from ..workers.withdrawal_limit import MAX_WITHDRAWAL_PERCENT, MAX_WITHDRAWALS, WithdrawalLimit

EXIT_USAGE = 2
SERVICE = "mm-report"


class Refused(ValueError):
    """Bad arguments: nothing ran (exit 2)."""


def _open_db(sandbox: str | None) -> Session:
    if sandbox is None:
        from .. import db as configured_db

        return configured_db.SessionLocal()
    engine = create_engine(f"sqlite:///{Path(sandbox) / 'masks.db'}")
    return Session(engine, expire_on_commit=False)


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m app.cli.mask_report",
        description="Replay the media DB's clean copies and masks into the spine (media.v1).",
        allow_abbrev=False,
    )
    p.add_argument("--dry-run", action="store_true", help="print the calls; send nothing")
    p.add_argument("--spine-url", help="SpineMedia, http://host:port (default SPINE_MEDIA_URL)")
    p.add_argument("--batch-size", type=int, default=200, help="originals per lease (1-200)")
    p.add_argument("--lease-seconds", type=int, default=DEFAULT_LEASE_SECONDS)
    p.add_argument("--deadline-seconds", type=float, default=DEFAULT_DEADLINE_SECONDS)
    p.add_argument("--max-attempts", type=int, default=5, help="per call, retries included")
    p.add_argument("--restart", action="store_true", help="abandon an unfinished run")
    p.add_argument("--sandbox", help="read DIR/masks.db (SQLite) instead of DATABASE_URL")
    p.add_argument(
        "--allow-withdrawals",
        type=int,
        metavar="N",
        help=(
            "this run only: allow up to N withdrawals of the run's own judgment, instead of "
            f"the limit of {MAX_WITHDRAWALS} or {MAX_WITHDRAWAL_PERCENT} %% of the masks judged "
            "(read N from a dry run first)"
        ),
    )
    return p


def _run(args: argparse.Namespace, emit: EventLines, run: telemetry.JobRun) -> int:
    name_connections(SERVICE, "replay", run.run_id)  # MEDIADB (U8): pg_stat_activity's name
    url = args.spine_url or os.environ.get("SPINE_MEDIA_URL", "")
    try:
        # SHOW-404 B1: judge by no grants at all and every store mask is
        # withdrawn while the origin pods may still serve it
        require_store_grants()
        limit = WithdrawalLimit(allowed=args.allow_withdrawals)
        config = ReplayConfig(
            batch_size=args.batch_size,
            lease_seconds=args.lease_seconds,
            dry_run=args.dry_run,
            restart=args.restart,
            withdrawal_limit=limit,
        )
        policy = RetryPolicy(max_attempts=args.max_attempts)
        if not args.deadline_seconds > 0:
            raise ValueError("--deadline-seconds must be above 0")
        if not args.dry_run:
            target_from_url(url)
    except ValueError as exc:  # GrantsMissing included
        raise Refused(f"mask_report: {exc}") from exc
    if limit.allowed is not None:
        text = (
            f"mask_report: --allow-withdrawals {limit.allowed}: the withdrawal limit is lifted "
            f"for this run, up to {limit.allowed} withdrawals"
        )
        print(text, file=sys.stderr)
        emit.log.warn(text, event="app.withdrawal_allowance", allowed=limit.allowed)

    channels: list[grpc.Channel] = []

    def connect() -> SpineMediaClient:
        channels.append(open_channel(url))
        return SpineMediaClient(channels[-1], deadline_seconds=args.deadline_seconds, policy=policy)

    db = _open_db(args.sandbox)
    try:
        return run_replay(
            db,
            config,
            connect=connect,
            emit=emit,
            # each leased batch is an item: its own trace, linked to the run (fc-shared's job model)
            item=lambda index, fn: run.item(fn, name="item.batch", attributes={"fc.batch": index}),
        )
    finally:
        db.close()
        for channel in channels:
            channel.close()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    log = telemetry.configure(SERVICE)
    telemetry.start_tracing(SERVICE)
    lines = EventLines(log, summarize=("plan", "stopped", "done"))
    try:
        return telemetry.run_job(
            SERVICE,
            lambda run: _run(args, lines, run),
            logger=log,
            counts=lambda code: {**lines.summary, "exit": code},
            ok=lambda code: code == 0,
        )
    except Refused:
        return EXIT_USAGE  # job.end says why (err)


if __name__ == "__main__":  # pragma: no cover - the module's entry point
    raise SystemExit(main())
