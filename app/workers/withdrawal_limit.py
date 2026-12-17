"""SHOW-404 B1: how many masks one unattended run may withdraw.

One run withdraws masks by the origin's judgment without anyone reading
them first: ``masks reevaluate --apply`` (the media-masks-reevaluate
CronJob; the Celery task ``reevaluate_masks`` is the same run). It judges
with the configured MASK_STORE_GRANTS. A store dropped from it, its list
emptied or its name misspelled makes every mask of that store
``not_granted`` in one run, so the run JUDGES EVERY ROW FIRST, checks this
limit once for the whole run, and writes only when it is under it. Over
it, nothing is written and the run fails, naming the count and, by reason,
what it judged (``withdrawal_reasons``). The spine replay (mm-report) never
reads the grants: it sends what image_masks.status says. ``revoke-store``
and ``restore-store`` have no limit: each is an explicit command for one
store.

THE DEFAULTS (~/tmp/show404/PLAN.md): about 1.16 M ``ok`` mask rows; two
reevaluate runs are 12 hours apart, and what moves a mask between them is
the drift of D1 (a capture linked behind a picture, a gallery link
soft-deleted, a second image at a URL), expected in the tens to low
hundreds. The first run after the fix takes D1's backlog at once (tens of
thousands): that run, and any other the operator has read in a dry run,
uses ``--allow-withdrawals N``.

- ``MAX_WITHDRAWALS`` = 500 a run: above a normal 12 hours of drift. A
  dropped store with more than 500 published masks is stopped by it; a
  smaller one loses at most its own masks, and the next run restores them
  once the grants are fixed. It binds on any run judging more than 50,000
  rows (every prod run).
- ``MAX_WITHDRAWAL_PERCENT`` = 1 % of the rows judged: binds on a small
  run (a scoped or a young database), where 500 would be most of it.

A run is refused when it would withdraw MORE than either. Restorations are
never limited: a restore publishes what the origin already serves."""

from __future__ import annotations

from dataclasses import dataclass

MAX_WITHDRAWALS = 500
MAX_WITHDRAWAL_PERCENT = 1


@dataclass(frozen=True)
class WithdrawalLimit:
    """``allowed``: the operator's one-run allowance (``--allow-withdrawals
    N``): up to N withdrawals, whatever their share. Left on, it allows no
    more than N."""

    max_count: int = MAX_WITHDRAWALS
    max_percent: int = MAX_WITHDRAWAL_PERCENT
    allowed: int | None = None

    def __post_init__(self) -> None:
        if self.allowed is not None and self.allowed < 0:
            raise ValueError("--allow-withdrawals must be 0 or more")

    def refusal(self, withdrawals: int, judged: int) -> str | None:
        """Why a run that would withdraw ``withdrawals`` masks of the
        ``judged`` rows it judged may not (None: it may)."""
        if self.allowed is not None:
            if withdrawals <= self.allowed:
                return None
            return f"{withdrawals} withdrawals is more than --allow-withdrawals {self.allowed}"
        if withdrawals > self.max_count:
            return f"{withdrawals} withdrawals is more than the limit of {self.max_count} a run"
        if withdrawals * 100 > self.max_percent * judged:
            return (
                f"{withdrawals} withdrawals is more than {self.max_percent} % of the "
                f"{judged} rows judged"
            )
        return None
