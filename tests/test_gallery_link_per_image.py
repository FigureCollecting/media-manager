# ruff: noqa: F811  (the lane fixture is imported from test_display_copy)
"""One gallery link per product, URL and IMAGE (migration 0013).

A URL served again with new bytes is a new image. Each image has its own
origin, whatever it is, and its picture is judged by it."""

from __future__ import annotations

import datetime as dt
import hashlib
from typing import Any

import pytest
from app.models import DisplayOriginal, FigureGallery, ImageMask, PublicObject
from app.models import Image as ImageModel
from app.publication import mask_refusal, servable
from app.workers import display_copy as dc
from app.workers.mask_policy import ImageOrigin
from app.workers.mask_seed import seed_clean_image
from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.orm import Session

from test_display_copy import (
    GRANTS,
    MFC_ITEM,
    STORE,
    _mask,
    _photo,
    _pid,
    _queue,
    _seed_all,
    lane,  # noqa: F401 -- fixture
)
from test_display_copy_held_guard import MFC_USER, _resaved
from test_mask_ingest_capture import _ingest

NOBODY: frozenset[str] = frozenset()


@pytest.fixture(autouse=True)
def _grants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.workers.mask_policy.configured_store_grants", lambda: GRANTS)


def _seed(
    lane: dict[str, Any],
    data: bytes,
    url: str,
    source: str,
    product: int,
    source_class: str | None = None,
) -> str:
    """The batch's seed; the clean copy's sha."""
    origin = ImageOrigin(url=url, source=source, source_class=source_class)
    return seed_clean_image(
        lane["db"], lane["media"], data, origins=[origin], figure_id=_pid(product)
    ).sha256


def _links(db: Session, data: bytes) -> list[tuple[str, str, str, str | None]]:
    sha = hashlib.sha256(data).hexdigest()
    rows = db.execute(
        select(FigureGallery)
        .join(ImageModel, ImageModel.id == FigureGallery.image_id)
        .where(ImageModel.sha256 == sha)
        .order_by(FigureGallery.id)
    ).scalars()
    return [(r.figure_id, r.source_url, r.source, r.source_class) for r in rows]


def test_the_same_picture_served_again_keeps_the_mask_and_has_its_own_link(
    lane: dict[str, Any],
) -> None:
    db, url = lane["db"], STORE.format(n=1)
    copy = _seed(lane, _photo(1), url, "amiami", 1)
    _mask(db, lane["media"], copy)
    again = _resaved(_photo(1))
    assert _seed(lane, again, url, "amiami", 1) == copy
    assert _links(db, again) == [(_pid(1), url, "amiami", None)]
    assert mask_refusal(db, copy, GRANTS, NOBODY) is None
    mask = db.execute(select(ImageMask)).scalar_one()
    assert servable(db, db.get(PublicObject, mask.mask_sha256), GRANTS, NOBODY)


def test_a_url_that_now_shows_another_picture_refuses_it_by_its_real_origin(
    lane: dict[str, Any],
) -> None:
    """The product's URL showed picture 20 and now shows picture 21, which
    has a good origin elsewhere: it is judged by both."""
    db, url = lane["db"], MFC_USER.format(n=20)
    good = _seed(lane, _photo(21), MFC_ITEM.format(n=21), "mfc", 51)
    _seed(lane, _photo(20), url, "mfc", 50)
    _seed(lane, _resaved(_photo(21)), url, "mfc", 50)
    assert mask_refusal(db, good, GRANTS, NOBODY) == "user_photo"


def test_a_revoked_stores_url_that_now_shows_another_picture_is_revoked(
    lane: dict[str, Any],
) -> None:
    db, url = lane["db"], STORE.format(n=22)
    good = _seed(lane, _photo(23), MFC_ITEM.format(n=23), "mfc", 53)
    _seed(lane, _photo(22), url, "amiami", 52)
    _seed(lane, _resaved(_photo(23)), url, "amiami", 52)
    assert mask_refusal(db, good, GRANTS, NOBODY) is None
    assert mask_refusal(db, good, GRANTS, frozenset({"amiami"})) == "store_revoked"


def test_seeding_twice_writes_one_link_and_a_class_beats_none(lane: dict[str, Any]) -> None:
    db, url = lane["db"], MFC_USER.format(n=2)
    for source_class in (None, "manufacturer_press", None):
        _seed(lane, _photo(2), url, "mfc", 2, source_class)
    assert _links(db, _photo(2)) == [(_pid(2), url, "mfc", "manufacturer_press")]


def test_one_seed_given_an_origin_twice_writes_one_link(lane: dict[str, Any]) -> None:
    """The second look finds the link the first one wrote in this session."""
    db, origin = lane["db"], ImageOrigin(url=STORE.format(n=29), source="amiami")
    seed_clean_image(db, lane["media"], _photo(29), origins=[origin, origin], figure_id=_pid(29))
    assert _links(db, _photo(29)) == [(_pid(29), STORE.format(n=29), "amiami", None)]


@pytest.mark.parametrize("known", [True, False], ids=["link known", "link new"])
def test_a_class_outlives_the_next_origin_of_the_same_seed(
    lane: dict[str, Any], known: bool
) -> None:
    """The next origin reads the image's links again, as the database has
    them: a class set and not yet flushed would be read over. The session
    does not autoflush, as the live ones do not."""
    db, url = lane["db"], MFC_USER.format(n=24)
    assert db.autoflush is False
    if known:
        _seed(lane, _photo(24), url, "mfc", 24)
    official = ImageOrigin(url=url, source="mfc", source_class="manufacturer_press")
    store = ImageOrigin(url=STORE.format(n=24), source="amiami")
    copy = seed_clean_image(
        db, lane["media"], _photo(24), origins=[official, store], figure_id=_pid(24)
    ).sha256
    db.expire_all()
    assert _links(db, _photo(24)) == [
        (_pid(24), url, "mfc", "manufacturer_press"),
        (_pid(24), STORE.format(n=24), "amiami", None),
    ]
    assert mask_refusal(db, copy, GRANTS, NOBODY) is None


def test_a_class_goes_to_the_link_of_its_own_image_only(lane: dict[str, Any]) -> None:
    db, url = lane["db"], MFC_USER.format(n=3)
    _seed(lane, _photo(3), url, "mfc", 3)
    _seed(lane, _photo(4), url, "mfc", 3, "manufacturer_press")
    assert _links(db, _photo(3)) == [(_pid(3), url, "mfc", None)]
    assert _links(db, _photo(4)) == [(_pid(3), url, "mfc", "manufacturer_press")]


@pytest.mark.parametrize("same_bytes", [True, False])
def test_a_removed_link_is_not_brought_back_by_new_bytes(
    lane: dict[str, Any], same_bytes: bool
) -> None:
    """Someone took the URL off the product: a later capture of that URL gets
    no link, so its picture stays refused."""
    db, url = lane["db"], STORE.format(n=5)
    copy = _seed(lane, _photo(5), url, "amiami", 5)
    link = db.execute(select(FigureGallery)).scalar_one()
    link.deleted_at = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
    db.commit()
    _seed(lane, _photo(5) if same_bytes else _resaved(_photo(5)), url, "amiami", 5)
    assert len(db.execute(select(FigureGallery)).scalars().all()) == 1
    assert mask_refusal(db, copy, GRANTS, NOBODY) == "no_origin"


def _remove(db: Session, product: int) -> None:
    """Take every link off the product, as the gallery's delete does."""
    for link in db.execute(
        select(FigureGallery).where(FigureGallery.figure_id == _pid(product))
    ).scalars():
        link.deleted_at = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
    db.commit()


@pytest.mark.parametrize("address", ["free", "held by another image"])
def test_an_image_whose_every_link_was_removed_gets_no_other(
    lane: dict[str, Any], address: str
) -> None:
    """Its origin was taken away; the same bytes captured at another address
    would lift the refusal."""
    db, url = lane["db"], MFC_ITEM.format(n=13)
    copy = _seed(lane, _photo(13), STORE.format(n=13), "amiami", 13)
    _remove(db, 13)
    if address == "held by another image":
        _seed(lane, _photo(14), url, "mfc", 14)
    _seed(lane, _photo(13), url, "mfc", 14)
    assert _links(db, _photo(13)) == [(_pid(13), STORE.format(n=13), "amiami", None)]
    assert mask_refusal(db, copy, GRANTS, NOBODY) == "no_origin"


def test_an_image_that_keeps_a_live_link_gets_another(lane: dict[str, Any]) -> None:
    """One origin taken away, one left: it is served by the one left, and a
    new one is recorded, whatever it is."""
    db = lane["db"]
    copy = _seed(lane, _photo(15), STORE.format(n=15), "amiami", 15)
    _seed(lane, _photo(15), MFC_ITEM.format(n=15), "mfc", 16)
    _remove(db, 15)
    assert mask_refusal(db, copy, GRANTS, NOBODY) is None
    _seed(lane, _photo(15), MFC_USER.format(n=15), "mfc", 17)
    assert len(_links(db, _photo(15))) == 3
    assert mask_refusal(db, copy, GRANTS, NOBODY) == "user_photo"


def test_the_ingest_gives_no_link_to_an_image_whose_every_link_was_removed(
    lane: dict[str, Any],
) -> None:
    db = lane["db"]
    copy = _seed(lane, _photo(18), STORE.format(n=18), "amiami", 18)
    _remove(db, 18)
    _ingest(db, _photo(18), MFC_ITEM.format(n=18), figure_id=_pid(19))
    assert len(_links(db, _photo(18))) == 1
    assert mask_refusal(db, copy, GRANTS, NOBODY) == "no_origin"


@pytest.mark.parametrize("removed", [False, True])
def test_the_ingest_keeps_one_link_per_url(lane: dict[str, Any], removed: bool) -> None:
    """The gallery ingest fetches nothing for a URL the figure links already,
    a removed one included: the table would take a second link."""
    db, url = lane["db"], MFC_USER.format(n=11)
    data = _photo(11)
    _ingest(db, data, url)
    link = db.execute(select(FigureGallery)).scalar_one()
    if removed:
        link.deleted_at = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
        db.commit()
    with pytest.raises(NoResultFound):  # the new bytes were never recorded
        _ingest(db, _photo(12), url)
    assert db.execute(select(FigureGallery)).scalar_one() is link


# --------------------------------------------------------------------------
# the display lane's guard judges the origin the seed will write
# --------------------------------------------------------------------------


def _requeue_at(
    lane: dict[str, Any], data: bytes, n: int, product: int, url: str, site: str
) -> Any:
    sha, key = lane["raw"].put(data)
    _queue(lane["db"], sha, key, depictions=[(_pid(n), _pid(product), url, site)])
    assert _seed_all(lane)[0] == dc.EXIT_DONE
    return lane["db"].get(DisplayOriginal, sha)


def test_the_guard_lets_a_granted_recapture_through(lane: dict[str, Any]) -> None:
    db, url = lane["db"], STORE.format(n=6)
    copy = _seed(lane, _photo(6), url, "amiami", 6)
    _mask(db, lane["media"], copy)
    original = _requeue_at(lane, _resaved(_photo(6)), 6, 6, url, "amiami")
    assert original.state == "seeded"
    assert mask_refusal(db, copy, GRANTS, NOBODY) is None


def test_the_guard_holds_a_collectors_photo_at_a_url_another_picture_holds(
    lane: dict[str, Any],
) -> None:
    db, url = lane["db"], MFC_USER.format(n=8)
    copy = _seed(lane, _photo(7), MFC_ITEM.format(n=7), "mfc", 7)
    _mask(db, lane["media"], copy)
    _seed(lane, _photo(8), url, "mfc", 8)
    original = _requeue_at(lane, _resaved(_photo(7)), 7, 8, url, "mfc")
    assert (original.state, original.reason) == ("held", "would_withdraw_mask:user_photo")
    assert mask_refusal(db, copy, GRANTS, NOBODY) is None


def test_the_guard_holds_a_recapture_of_a_removed_link(lane: dict[str, Any]) -> None:
    """No link would be written, so the image would have no origin."""
    db, url = lane["db"], STORE.format(n=9)
    copy = _seed(lane, _photo(10), MFC_ITEM.format(n=10), "mfc", 10)
    _mask(db, lane["media"], copy)
    _seed(lane, _photo(9), url, "amiami", 9)
    link = db.execute(select(FigureGallery).where(FigureGallery.source_url == url)).scalar_one()
    link.deleted_at = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
    db.commit()
    original = _requeue_at(lane, _resaved(_photo(10)), 9, 9, url, "amiami")
    assert (original.state, original.reason) == ("held", "would_withdraw_mask:no_origin")
