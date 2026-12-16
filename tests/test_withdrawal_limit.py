"""SHOW-404 B1: the withdrawal limit and the grants every judging run needs.

A run that judges masks with the wrong MASK_STORE_GRANTS (missing, ``{}``,
``null``, a store dropped, emptied or misspelled) refuses every mask of the
stores it no longer knows. ``require_store_grants`` refuses a run with no
granted domain at all; ``WithdrawalLimit`` refuses a run that would withdraw
more than a count, or a share of the rows it judged, unless the operator
allows that many for this one run."""

from __future__ import annotations

import pytest
from app.workers.mask_policy import GrantsMissing, require_store_grants
from app.workers.withdrawal_limit import (
    MAX_WITHDRAWAL_PERCENT,
    MAX_WITHDRAWALS,
    WithdrawalLimit,
)


def test_the_defaults_are_the_reasoned_ones() -> None:
    assert (MAX_WITHDRAWALS, MAX_WITHDRAWAL_PERCENT) == (500, 1)
    limit = WithdrawalLimit()
    assert (limit.max_count, limit.max_percent, limit.allowed) == (500, 1, None)


@pytest.mark.parametrize(
    ("withdrawals", "judged", "refused"),
    [
        (0, 0, False),  # zero rows
        (499, 1_000_000, False),  # below the count
        (500, 1_000_000, False),  # at the count
        (501, 1_000_000, True),  # above the count
        (99, 10_000, False),  # below the share (1 % of 10,000 = 100)
        (100, 10_000, False),  # at the share
        (101, 10_000, True),  # above the share
        (1, 99, True),  # one of fewer than 100 rows is over 1 %
        (1, 100, False),
        (1, 0, True),  # a withdrawal with nothing judged
    ],
)
def test_the_limit_at_below_and_above_its_count_and_its_share(
    withdrawals: int, judged: int, refused: bool
) -> None:
    why = WithdrawalLimit().refusal(withdrawals, judged)
    assert (why is not None) == refused
    if why is not None:
        assert str(withdrawals) in why


def test_the_count_and_the_share_name_themselves() -> None:
    limit = WithdrawalLimit()
    assert "limit of 500" in str(limit.refusal(501, 1_000_000))
    assert "1 % of the 10000 rows judged" in str(limit.refusal(101, 10_000))


@pytest.mark.parametrize(
    ("withdrawals", "judged", "refused"),
    [
        (0, 0, False),
        (20_000, 25_000, False),  # the share does not apply: the operator counted them
        (25_000, 25_000, False),  # at the allowance
        (25_001, 1_000_000, True),  # above it: the flag left on allows no more
    ],
)
def test_an_allowance_replaces_both_limits_for_that_many_only(
    withdrawals: int, judged: int, refused: bool
) -> None:
    why = WithdrawalLimit(allowed=25_000).refusal(withdrawals, judged)
    assert (why is not None) == refused
    if why is not None:
        assert "--allow-withdrawals 25000" in why


def test_an_allowance_below_zero_is_refused() -> None:
    with pytest.raises(ValueError, match="--allow-withdrawals"):
        WithdrawalLimit(allowed=-1)


@pytest.mark.parametrize(
    "grants",
    [{}, {"gkloot": []}, {"gkloot": [], "amiami": []}],
    ids=["none", "one-empty", "all-empty"],
)
def test_grants_with_no_domain_are_refused(grants: dict[str, list[str]]) -> None:
    with pytest.raises(GrantsMissing, match="MASK_STORE_GRANTS"):
        require_store_grants(grants)


def test_grants_with_a_domain_pass_unchanged() -> None:
    grants = {"gkloot": ["www.gkloot.com"], "amiami": []}
    assert require_store_grants(grants) is grants


@pytest.mark.parametrize("value", [None, "{}", "null"], ids=["missing", "{}", "null"])
def test_the_configured_grants_are_read_when_none_are_given(
    monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    from app.config import get_settings

    if value is None:
        monkeypatch.delenv("MASK_STORE_GRANTS", raising=False)
    else:
        monkeypatch.setenv("MASK_STORE_GRANTS", value)
    get_settings.cache_clear()
    try:
        with pytest.raises(GrantsMissing):
            require_store_grants()
        monkeypatch.setenv("MASK_STORE_GRANTS", '{"gkloot": ["www.gkloot.com"]}')
        get_settings.cache_clear()
        assert require_store_grants() == {"gkloot": ["www.gkloot.com"]}
    finally:
        get_settings.cache_clear()
