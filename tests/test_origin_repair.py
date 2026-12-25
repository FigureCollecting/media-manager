"""Every image gets the origins the spine knows for its bytes
(app.workers.origin_repair), and copies refused for want of one are judged
again. The images are made by the seed; these tests delete the links."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pytest
from app.cli import mask_batch as mb
from app.cli import masks as cli
from app.cli.origin_export import ALL_PREFIXES, OriginExport, origins_worklist_sql
from app.models import (
    FigureGallery,
    ImageMask,
    MaskStoreRevocation,
    PublicObject,
    UserImageLink,
)
from app.models import Image as ImageModel
from app.object_store import LocalObjectStore
from app.publication import mask_refusal, servable
from app.workers import origin_repair as rep
from app.workers.mask import MASK_PIPELINE_VERSION
from app.workers.mask_policy import ImageOrigin
from app.workers.mask_seed import seed_clean_image
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from test_display_copy import GRANTS, MFC_ITEM, STORE, _mask, _photo, _pid
from test_display_copy_held_guard import MFC_USER, _resaved

UNGRANTED = "https://cdn.unlisted.example/{n}.jpg"
AT = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
OFFICIAL = "manufacturer_press"


@pytest.fixture(autouse=True)
def _grants(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.workers.mask_policy.configured_store_grants", lambda: GRANTS)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _World:
    def __init__(self, db: Session, media: LocalObjectStore) -> None:
        self.db, self.media = db, media
        self.rows: list[rep.OriginRow] = []

    def seed(
        self, data: bytes, product: int, url: str, source: str, source_class: str | None = None
    ) -> str:
        origin = ImageOrigin(url=url, source=source, source_class=source_class)
        return seed_clean_image(
            self.db, self.media, data, origins=[origin], figure_id=_pid(product)
        ).sha256

    def export(
        self,
        data: bytes,
        product: int,
        url: str | None,
        source: str,
        source_class: str | None = None,
        *,
        suppressed: bool = False,
        inactive: int = 0,
        merged_into: int | None = None,
        family: tuple[int, ...] = (),
    ) -> None:
        """``merged_into``: the entry ``product`` was merged into; ``family``:
        the other figures merged into that entry, or into ``product``."""
        if merged_into is not None:
            family = (merged_into, *family)
        self.rows.append(
            rep.OriginRow(
                _sha(data), _pid(product), url, source, source_class, suppressed, inactive, 0,
                merged_into is not None,
                tuple(_pid(p) for p in sorted({product, *family})) if family else (),
            )
        )  # fmt: skip

    def exported(self) -> list[rep.OriginRow]:
        """The rows as a whole export holds them: one original's together,
        each with how many there are."""
        many = Counter(row.blob_sha256 for row in self.rows)
        rows = [row._replace(captures=many[row.blob_sha256]) for row in self.rows]
        return sorted(rows, key=lambda row: row.blob_sha256)

    def empty(self, data: bytes, product: int, url: str, source: str, **export: Any) -> str:
        """An image seeded, its link never written; the spine knows its origin."""
        copy = self.seed(data, product, url, source)
        image = self.db.execute(
            select(ImageModel.id).where(ImageModel.sha256 == _sha(data))
        ).scalar_one()
        self.db.execute(delete(FigureGallery).where(FigureGallery.image_id == image))
        self.db.commit()
        self.export(data, product, url, source, **export)
        return copy

    def published(self, n: int, *, url: str = MFC_ITEM, source: str = "mfc", **seed: Any) -> str:
        """Picture ``n`` with a good origin the spine knows and a published mask."""
        copy = self.seed(_photo(n), n, url.format(n=n), source, **seed)
        self.export(_photo(n), n, url.format(n=n), source, **seed)
        _mask(self.db, self.media, copy)
        return copy

    def why(self, copy: str) -> str | None:
        return mask_refusal(self.db, copy, GRANTS)

    def links(self) -> int:
        return int(self.db.scalar(select(func.count()).select_from(FigureGallery)) or 0)

    def classes(self) -> list[str | None]:
        self.db.expire_all()
        query = select(FigureGallery.source_class).order_by(FigureGallery.id)
        return list(self.db.execute(query).scalars())

    def repair(self, *, apply: bool = True, **kwargs: Any) -> dict[str, Any]:
        return rep.record_missing_origins(self.db, self.exported(), dry_run=not apply, **kwargs)

    def remove(self, *where: Any) -> None:
        """Soft-delete those gallery links, as the gallery's delete does."""
        for link in self.db.execute(select(FigureGallery).where(*where)).scalars():
            link.deleted_at = AT
        self.db.commit()


@pytest.fixture()
def world(db_session: Session, tmp_path: Path) -> _World:
    return _World(db_session, LocalObjectStore(tmp_path / "media"))


def _mixed(world: _World) -> dict[str, str]:
    """One picture of each kind; its clean copy by name."""
    names = ("same", "photo", "ungranted", "unknown", "fine")
    copies = {name: world.published(n) for n, name in enumerate(names, 1)}
    world.empty(_resaved(_photo(1)), 1, MFC_ITEM.format(n=1), "mfc")
    world.empty(_resaved(_photo(2)), 90, MFC_USER.format(n=2), "mfc")
    world.empty(_resaved(_photo(3)), 91, UNGRANTED.format(n=3), "unlisted")
    world.empty(_resaved(_photo(4)), 92, STORE.format(n=4), "amiami")
    world.rows.pop()  # the spine exports nothing for it
    copies["alone"] = world.empty(_photo(6), 93, STORE.format(n=6), "amiami")
    return copies


AFTER = {
    "same": None,  # the good cut-out is served again
    "photo": "user_photo",  # its origin refuses it
    "ungranted": "not_granted",
    "unknown": "no_origin",  # the spine exports no origin: still refused
    "fine": None,
    "alone": None,  # its only image: may carry a mask now
}


def test_each_empty_image_gets_its_true_origin_and_is_judged_by_it(world: _World) -> None:
    copies = _mixed(world)
    before = {name: world.why(copy) for name, copy in copies.items()}
    assert before == {**dict.fromkeys(AFTER, "no_origin"), "fine": None}
    links = world.links()
    report = world.repair()
    assert {name: world.why(copy) for name, copy in copies.items()} == AFTER
    assert world.links() == links + 4
    assert report["counts"] == {
        "empty_images": 5,
        "empty_images_with_an_origin": 4,
        "empty_images_left": 1,
        "empty_images_left_beside_a_good_one": 1,
        "links": 4,
        "links_that_refuse": 2,
        "links_on_images_that_have_one": 0,
        "links_for_merged_figures": 0,
        "class_differences": 0,
        "classes_corrected": 0,
        "captures": 9,
        "originals_not_seeded": 0,
        "images_deleted": 0,
        "empty_images_not_all_known": 0,
        "empty_images_no_address_beside_a_live_capture": 0,
        "empty_images_no_address_at_all": 0,
        "images_with_every_link_removed": 0,
        "empty_images_with_an_inactive_figure": 0,
        "images_only_uploaded": 0,
        "images_a_member_uploaded_too": 0,
        "images_skipped_removed_meanwhile": 0,
        "links_not_written_removed": 0,
        "links_not_written_url_too_long": 0,
        "links_the_spine_is_torn_about": 0,
        "class_corrections_withheld": 0,
    }
    assert report["links_by_origin"] == {
        "item_main": 1, "not_granted": 1, "store_listing": 1, "user_photo": 1,
    }  # fmt: skip
    assert report["published_with_links"] == {
        "still_served": 0,  # "fine" is behind no image this run changes
        "refused_to_served": {"no_origin": 1},
        "served_to_refused": {},
        "still_refused": {"no_origin": 1, "not_granted unlisted": 1, "user_photo mfc": 1},
    }
    assert report["other_copies"] == {"eligible": 1}
    assert report["without_origin"] == [_sha(_resaved(_photo(4)))]
    assert (report["written"], report["stopped"], report["turned_refused"]) == (4, None, [])


def test_a_dry_run_writes_nothing_and_reports_what_the_run_then_does(world: _World) -> None:
    _mixed(world)
    links = world.links()
    dry = world.repair(apply=False)
    assert world.links() == links
    assert dry == {**world.repair(), "dry_run": True, "written": 0}


def test_a_second_run_finds_only_what_has_no_origin(world: _World) -> None:
    _mixed(world)
    world.repair()
    links = world.links()
    again = world.repair()
    assert world.links() == links
    assert (again["counts"]["empty_images"], again["counts"]["links"]) == (1, 0)


def test_every_capture_of_an_empty_image_is_recorded(world: _World) -> None:
    """One good origin does not hide a bad one the same image also has."""
    copy = world.published(1)
    again = _resaved(_photo(1))
    world.empty(again, 1, MFC_ITEM.format(n=1), "mfc")
    world.export(again, 90, MFC_USER.format(n=1), "mfc")
    world.export(again, 90, MFC_USER.format(n=1), "mfc")  # exported twice: one link
    assert world.repair()["counts"]["links"] == 2
    assert world.why(copy) == "user_photo"


def test_the_class_is_kept(world: _World) -> None:
    copy = world.published(1)
    world.empty(_resaved(_photo(1)), 90, MFC_USER.format(n=1), "mfc", source_class=OFFICIAL)
    world.repair()
    assert world.why(copy) is None


def test_a_revoked_store_stays_revoked(world: _World) -> None:
    copy = world.published(1)
    world.empty(_resaved(_photo(1)), 90, STORE.format(n=1), "amiami")
    world.db.add(MaskStoreRevocation(source="amiami"))
    world.db.commit()
    report = world.repair()
    assert report["published_with_links"]["still_refused"] == {"store_revoked amiami": 1}
    assert world.why(copy) == "store_revoked"


@pytest.mark.parametrize("known", ["one capture suppressed", "url removed", "url too long"])
def test_an_empty_image_not_all_known_stays_refused(world: _World, known: str) -> None:
    """ALL, NOT ANY: its good origin would hide the one not recorded."""
    copy = world.published(1)
    again = _resaved(_photo(1))
    suppressed = known == "one capture suppressed"
    world.empty(again, 1, MFC_ITEM.format(n=1), "mfc", suppressed=suppressed)
    if known == "url removed":
        world.seed(_photo(9), 90, STORE.format(n=9), "amiami")
        link = world.db.execute(
            select(FigureGallery).where(FigureGallery.figure_id == _pid(90))
        ).scalar_one()
        link.deleted_at = AT
        world.db.commit()
        world.export(again, 90, STORE.format(n=9), "amiami")
    if known == "url too long":
        world.export(again, 90, "https://a.example/" + "x" * 2048, "unlisted")
    counts = world.repair()["counts"]
    assert (counts["empty_images_not_all_known"], counts["links"]) == (1, 0)
    assert counts["links_not_written_removed"] == (known == "url removed")
    assert counts["links_not_written_url_too_long"] == (known == "url too long")
    assert world.why(copy) == "no_origin"


def test_what_a_missing_address_keeps_refused_is_counted_apart(world: _World) -> None:
    """Each picture has a good image and an empty one: a capture without an
    address beside a granted one, beside a refusing one, beside a suppressed
    one, and alone; and one unpublished picture. All stay refused."""
    copies = {name: world.published(n) for n, name in enumerate("abcd", 1)}
    copies["unpublished"] = world.seed(_photo(5), 5, MFC_ITEM.format(n=5), "mfc")
    for n, url, source, suppressed in (
        (1, STORE.format(n=1), "amiami", False),
        (2, MFC_USER.format(n=2), "mfc", False),
        (3, STORE.format(n=3), "amiami", True),
        (5, STORE.format(n=5), "amiami", False),
    ):
        data = _resaved(_photo(n))
        world.empty(data, 90 + n, url, source, suppressed=suppressed)
        world.export(data, 80 + n, None, source, suppressed=suppressed)
    alone = _resaved(_photo(4))
    world.empty(alone, 94, STORE.format(n=4), "amiami")
    world.rows.pop()
    world.export(alone, 94, None, "amiami")

    report = world.repair()

    assert report["counts"]["links"] == 0
    assert {world.why(copy) for copy in copies.values()} == {"no_origin"}
    assert report["counts"]["empty_images_no_address_beside_a_live_capture"] == 3
    assert report["counts"]["empty_images_no_address_at_all"] == 1
    assert report["counts"]["empty_images_not_all_known"] == 1
    assert report["kept_refused_by"] == {
        "published_no_address_beside_a_live_capture": 1,  # a; b's live capture refuses it anyway
        "published_no_address_at_all": 1,  # d
        "published_inactive_figure": 0,
        "other_no_address_beside_a_live_capture": 1,
        "other_no_address_at_all": 0,
        "other_inactive_figure": 0,
    }


def test_a_picture_that_only_has_images_without_an_address_is_no_loss(world: _World) -> None:
    """No origin anywhere: nothing says it might be served."""
    world.empty(_photo(1), 1, STORE.format(n=1), "amiami")
    world.rows.pop()
    world.export(_photo(1), 1, None, "amiami")
    assert set(world.repair()["kept_refused_by"].values()) == {0}


def test_an_empty_image_also_captured_for_an_inactive_figure_stays_refused(
    world: _World,
) -> None:
    """That capture is left out of the export: its origin, which could refuse
    the picture, must not be lost with it. Counted apart."""
    copy = world.published(1)
    world.empty(_resaved(_photo(1)), 90, STORE.format(n=1), "amiami", inactive=1)
    refusing = world.published(2)
    world.empty(_resaved(_photo(2)), 91, MFC_USER.format(n=2), "mfc", inactive=2)
    report = world.repair()
    assert report["counts"]["links"] == 0
    assert report["counts"]["empty_images_with_an_inactive_figure"] == 2
    assert report["kept_refused_by"]["published_inactive_figure"] == 1  # not the refusing one
    assert world.why(copy) == world.why(refusing) == "no_origin"


def test_a_merged_figures_capture_is_recorded_for_the_figure_it_was_captured_for(
    world: _World,
) -> None:
    """As the seeders do: two figures merged into 70 keep a link each, and
    70, which captured nothing, gets none."""
    copy = world.published(1)
    again = _resaved(_photo(1))
    world.empty(again, 71, MFC_ITEM.format(n=1), "mfc", merged_into=70, family=(72,))
    world.export(again, 72, MFC_ITEM.format(n=1), "mfc", merged_into=70, family=(71,))
    counts = world.repair()["counts"]
    assert (counts["links"], counts["links_for_merged_figures"]) == (2, 2)
    query = select(FigureGallery.figure_id).order_by(FigureGallery.id)
    assert list(world.db.execute(query).scalars()) == [_pid(1), _pid(71), _pid(72)]
    assert world.why(copy) is None


def test_the_links_of_a_merged_figure_are_complete_as_they_are(world: _World) -> None:
    """Seeded before the merge: nothing is written, the class is compared."""
    world.published(1, url=MFC_USER, source_class=OFFICIAL)
    world.rows.pop()
    world.export(_photo(1), 1, MFC_USER.format(n=1), "mfc", merged_into=70)
    counts = world.repair()["counts"]
    assert (counts["links"], counts["class_differences"]) == (0, 1)


def test_links_are_counted_by_whether_they_refuse(world: _World) -> None:
    """Beside a live link every missing one is written, for a merged figure too."""
    copy = world.published(1)
    world.export(_photo(1), 71, STORE.format(n=1), "amiami", merged_into=70)
    world.export(_photo(1), 72, MFC_USER.format(n=1), "mfc", merged_into=70)
    world.export(_photo(1), 73, MFC_USER.format(n=1), "mfc")
    counts = world.repair(allow_refused=1)["counts"]
    assert (counts["links"], counts["links_on_images_that_have_one"]) == (3, 3)
    assert (counts["links_that_refuse"], counts["links_for_merged_figures"]) == (2, 2)
    assert world.why(copy) == "user_photo"


def test_a_soft_deleted_picture_is_deleted_still(world: _World) -> None:
    copy = world.published(1)
    world.empty(_resaved(_photo(1)), 1, MFC_ITEM.format(n=1), "mfc")
    image = world.db.execute(
        select(ImageModel).where(ImageModel.sha256 == _sha(_photo(1)))
    ).scalar_one()
    image.deleted_at = AT
    world.db.commit()
    assert world.repair()["published_with_links"]["still_refused"] == {"deleted": 1}
    assert world.why(copy) == "deleted"


@pytest.mark.parametrize("linked", [False, True])
def test_a_soft_deleted_image_gets_no_link(world: _World, linked: bool) -> None:
    """It is refused as deleted whatever its origins are."""
    data = _photo(1)
    if linked:
        world.published(1)
        world.export(data, 90, STORE.format(n=9), "amiami")
    else:
        world.empty(data, 1, MFC_ITEM.format(n=1), "mfc")
    image = world.db.execute(select(ImageModel)).scalar_one()
    image.deleted_at = AT
    world.db.commit()
    links = world.links()
    report = world.repair()
    counts = report["counts"]
    assert (counts["images_deleted"], counts["links"], counts["empty_images"]) == (1, 0, 0)
    assert world.links() == links and report["without_origin"] == []


def test_what_the_media_db_never_seeded_is_only_counted(world: _World) -> None:
    """Bytes with no image, and an upload: no capture route recorded it."""
    world.export(_photo(1), 1, MFC_ITEM.format(n=1), "mfc")
    world.db.add(ImageModel(sha256=_sha(_photo(2))))
    world.db.commit()
    world.export(_photo(2), 2, MFC_ITEM.format(n=2), "mfc")
    counts = world.repair()["counts"]
    assert (counts["originals_not_seeded"], counts["images_only_uploaded"]) == (1, 1)
    assert (counts["links"], world.links()) == (0, 0)


def test_a_captured_image_a_member_uploaded_too_gets_its_links(world: _World) -> None:
    """The same bytes: the store published them. Counted; the member's own
    link stays as it is."""
    copy = world.published(1)
    again = _resaved(_photo(1))
    world.empty(again, 1, MFC_ITEM.format(n=1), "mfc")
    image = world.db.execute(select(ImageModel.id).where(ImageModel.sha256 == _sha(again)))
    member = UserImageLink(user_id=_pid(500), image_id=image.scalar_one(), role="owner")
    world.db.add(member)
    world.db.commit()
    world.db.refresh(member)
    before = (member.user_id, member.image_id, member.role, member.created_at)
    counts = world.repair()["counts"]
    assert (counts["links"], counts["images_a_member_uploaded_too"]) == (1, 1)
    assert world.why(copy) is None
    world.db.refresh(member)
    assert (member.user_id, member.image_id, member.role, member.created_at) == before


@pytest.mark.parametrize("lost", ["the refusing row", "the good row"])
def test_an_original_whose_rows_do_not_add_up_ends_the_run(world: _World, lost: str) -> None:
    """A part cut at a line end: the row that says no may be the lost one."""
    copy = world.published(1)
    again = _resaved(_photo(1))
    world.empty(again, 1, MFC_ITEM.format(n=1), "mfc")
    world.export(again, 90, MFC_USER.format(n=1), "mfc")
    bad = MFC_USER if lost == "the refusing row" else MFC_ITEM
    rows = [
        row
        for row in world.exported()
        if row.blob_sha256 != _sha(again) or row.url != bad.format(n=1)
    ]
    with pytest.raises(ValueError, match="1 captures read, 2 exported"):
        rep.record_missing_origins(world.db, rows, dry_run=False)
    assert world.links() == 1 and world.why(copy) == "no_origin"


# --------------------------------------------------------------------------
# an image that has a link and lacks another
# --------------------------------------------------------------------------


@pytest.mark.parametrize("beside", ["nothing", "suppressed", "no address"])
def test_a_second_origin_is_recorded_too(world: _World, beside: str) -> None:
    """It can only make the judgment stricter: written whatever else is known."""
    copy = world.published(1)
    world.export(_photo(1), 90, STORE.format(n=1), "amiami", suppressed=beside == "suppressed")
    if beside == "no address":
        world.export(_photo(1), 91, None, "amiami")
    report = world.repair()
    assert report["counts"]["links_on_images_that_have_one"] == 1
    assert report["published_with_links"]["still_served"] == 1
    assert world.why(copy) is None
    world.db.add(MaskStoreRevocation(source="amiami"))
    world.db.commit()
    assert world.why(copy) == "store_revoked"  # and a revocation now reaches it


def test_a_mask_that_would_turn_refused_stops_the_run_until_it_is_allowed(world: _World) -> None:
    photo, store, fine = (world.published(n) for n in (1, 2, 3))
    world.export(_photo(1), 90, MFC_USER.format(n=1), "mfc")
    world.export(_photo(2), 91, UNGRANTED.format(n=2), "unlisted")
    world.export(_photo(3), 92, STORE.format(n=3), "amiami")
    links = world.links()
    dry = world.repair(apply=False)
    assert dry["stopped"] is None
    assert dry["published_with_links"] == {
        "still_served": 1,
        "refused_to_served": {},
        "served_to_refused": {"not_granted unlisted": 1, "user_photo mfc": 1},
        "still_refused": {},
    }
    assert sorted(dry["turned_refused"], key=lambda t: t["reason"]) == [
        {"clean_sha256": store, "reason": "not_granted", "source": "unlisted"},
        {"clean_sha256": photo, "reason": "user_photo", "source": "mfc"},
    ]
    stopped = world.repair(allow_refused=1)
    assert "2 published masks would turn" in stopped["stopped"] and stopped["written"] == 0
    assert world.links() == links and world.why(photo) is None
    assert world.repair(allow_refused=2)["written"] == 3
    assert [world.why(copy) for copy in (photo, store, fine)] == ["user_photo", "not_granted", None]


def test_a_removed_link_is_never_written_again(world: _World) -> None:
    copy = world.published(1, url=STORE, source="amiami")
    world.db.execute(select(FigureGallery)).scalar_one().deleted_at = AT
    world.db.commit()
    assert world.repair()["counts"]["links"] == 0
    assert world.links() == 1 and world.why(copy) == "no_origin"


def test_an_image_whose_every_link_was_removed_gets_no_other(world: _World) -> None:
    """Someone took its origin away; another capture of the same bytes would
    lift the refusal."""
    copy = world.published(1, url=STORE, source="amiami")
    world.db.execute(select(FigureGallery)).scalar_one().deleted_at = AT
    world.db.commit()
    world.export(_photo(1), 90, MFC_ITEM.format(n=1), "mfc")
    counts = world.repair()["counts"]
    assert (counts["links"], counts["images_with_every_link_removed"]) == (0, 1)
    assert world.links() == 1 and world.why(copy) == "no_origin"


# --------------------------------------------------------------------------
# the class
# --------------------------------------------------------------------------


def test_a_collectors_photo_standing_as_official_is_counted_and_corrected_on_demand(
    world: _World,
) -> None:
    copy = world.published(1, url=MFC_USER, source_class=OFFICIAL)
    world.rows[-1] = world.rows[-1]._replace(source_class=None)  # the spine never said so
    assert world.why(copy) is None
    report = world.repair()
    assert report["class_differences_by_change"] == {f"{OFFICIAL} -> none": 1}
    assert report["published_with_links"]["served_to_refused"] == {}
    corrected = report["published_with_links_and_classes"]
    assert corrected["served_to_refused"] == {"user_photo mfc": 1}
    assert world.classes() == [OFFICIAL] and report["written"] == 0  # its own switch, off

    stopped = world.repair(correct_classes=True)
    assert stopped["stopped"] and world.classes() == [OFFICIAL]
    report = world.repair(correct_classes=True, allow_refused=1)
    assert (report["counts"]["classes_corrected"], report["written"]) == (1, 1)
    assert world.classes() == [None] and world.why(copy) == "user_photo"
    assert world.repair()["counts"]["class_differences"] == 0


def test_an_official_photo_without_its_class_is_corrected_too(world: _World) -> None:
    copy = world.published(1, url=MFC_USER)
    world.rows[-1] = world.rows[-1]._replace(source_class=OFFICIAL)
    report = world.repair(correct_classes=True)
    assert report["class_differences_by_change"] == {f"none -> {OFFICIAL}": 1}
    assert world.classes() == [OFFICIAL] and world.why(copy) is None


def test_a_class_the_spine_is_torn_about_is_left(world: _World) -> None:
    """Two rows of ONE figure, which the spine's unique index rules out today:
    the reader does not rely on it. Two classes are torn, and a difference
    since one of them refuses; a class beside none wins, as in the seed."""
    world.published(1, url=MFC_USER, source_class=OFFICIAL)
    world.export(_photo(1), 1, MFC_USER.format(n=1), "mfc", "user_photo")
    world.published(2, url=MFC_USER, source_class=OFFICIAL)
    world.export(_photo(2), 2, MFC_USER.format(n=2), "mfc")
    report = world.repair()
    assert report["counts"]["links_the_spine_is_torn_about"] == 1
    assert report["class_differences_by_change"] == {f"{OFFICIAL} -> user_photo": 1}
    assert world.classes() == [OFFICIAL, OFFICIAL]


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("image", ["empty", "linked elsewhere", "linked as official"])
def test_a_merge_does_not_let_a_class_beat_none(world: _World, image: str, order: int) -> None:
    """Two figures hold the picture at one address, one as official, one
    without a class: a collector's photo, so apart they refuse it. Merged
    into 90 they still do: each keeps its own link."""
    url = MFC_USER.format(n=1)
    copy, data = world.published(1), _photo(1)
    if image == "empty":
        data = _resaved(_photo(1))
        world.empty(data, 91, url, "mfc")
        world.rows.pop()
    if image == "linked as official":
        world.seed(data, 91, url, "mfc", OFFICIAL)
    for old, source_class in [(91, OFFICIAL), (92, None)][::order]:
        world.export(data, old, url, "mfc", source_class, merged_into=90, family=(91, 92))
    report = world.repair(allow_refused=1)
    assert report["written"] == (1 if image == "linked as official" else 2)
    assert world.why(copy) == "user_photo"
    refused = {} if image == "empty" else {"user_photo mfc": 1}
    assert report["published_with_links"]["served_to_refused"] == refused


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("two", ["classes", "sources"])
def test_a_missing_link_the_spine_is_torn_about(world: _World, two: str, order: int) -> None:
    """The spine gives one figure's address two classes, or two sources (none
    today). An empty image stays refused whichever row comes first; an image
    that has a live link gets the origin that refuses, never the other one."""
    url = MFC_USER.format(n=1) if two == "classes" else STORE.format(n=1)
    said = (
        [("mfc", OFFICIAL), ("mfc", "user_photo")]
        if two == "classes"
        else [("amiami", None), ("unlisted", None)]
    )[::order]
    empty_one, linked_one = world.published(1), world.published(2)
    again = _resaved(_photo(1))
    world.empty(again, 90, url, "mfc")
    world.rows.pop()
    for data in (again, _photo(2)):
        for source, source_class in said:
            world.export(data, 90, url, source, source_class)
    report = world.repair(allow_refused=1)
    assert report["counts"]["empty_images_not_all_known"] == 1
    assert report["counts"]["links"] == 1
    assert world.why(empty_one) == "no_origin"
    assert world.why(linked_one) == ("user_photo" if two == "classes" else "not_granted")


@pytest.mark.parametrize("beside", ["suppressed", "inactive", "no address", "torn", "too long"])
def test_a_class_does_not_lift_a_refusal_while_a_capture_is_not_placed(
    world: _World, beside: str
) -> None:
    copy = world.published(1, url=MFC_USER)
    world.rows[-1] = world.rows[-1]._replace(
        source_class=OFFICIAL, suppressed=beside == "suppressed", inactive=beside == "inactive"
    )
    if beside == "no address":
        world.export(_photo(1), 90, None, "mfc")
    if beside == "torn":
        for source_class in (OFFICIAL, "user_photo"):
            world.export(_photo(1), 90, MFC_USER.format(n=9), "mfc", source_class)
    if beside == "too long":
        world.export(_photo(1), 90, "https://a.example/" + "x" * 2048, "unlisted")
    report = world.repair(correct_classes=True)
    assert report["class_differences_by_change"] == {f"none -> {OFFICIAL}": 1}
    assert report["counts"]["class_corrections_withheld"] == 1
    assert report["counts"]["classes_corrected"] == 0
    assert world.why(copy) == "user_photo"


def test_a_class_that_refuses_is_corrected_whatever_else_is_known(world: _World) -> None:
    copy = world.published(1, url=MFC_USER, source_class=OFFICIAL)
    world.rows[-1] = world.rows[-1]._replace(source_class=None, suppressed=True, inactive=1)
    counts = world.repair(correct_classes=True, allow_refused=1)["counts"]
    assert (counts["classes_corrected"], counts["class_corrections_withheld"]) == (1, 0)
    assert world.why(copy) == "user_photo"


#: 91 and 92 were merged into 90: (where the capture is, where the removal is)
FAMILY = [(91, 90), (91, 92), (90, 91), (91, 91)]


def _family_capture(world: _World, captured: int, data: bytes, url: str) -> None:
    into = None if captured == 90 else 90
    world.export(data, captured, url, "amiami", merged_into=into, family=(91, 92))


@pytest.mark.parametrize(("captured", "removed"), FAMILY)
def test_an_address_removed_under_any_figure_of_the_family_counts(
    world: _World, captured: int, removed: int
) -> None:
    copy, url = world.published(1), STORE.format(n=9)
    world.seed(_photo(9), removed, url, "amiami")
    world.remove(FigureGallery.figure_id == _pid(removed))
    world.empty(_resaved(_photo(1)), captured, url, "amiami")
    world.rows.pop()
    _family_capture(world, captured, _resaved(_photo(1)), url)
    counts = world.repair()["counts"]
    assert (counts["links"], counts["links_not_written_removed"]) == (0, 1)
    assert world.why(copy) == "no_origin"


@pytest.mark.parametrize(("captured", "removed"), FAMILY)
def test_a_removal_in_the_family_is_seen_when_the_run_writes(
    world: _World, monkeypatch: pytest.MonkeyPatch, captured: int, removed: int
) -> None:
    copy, url = world.published(1), STORE.format(n=9)
    world.seed(_photo(9), removed, url, "amiami")
    _family_capture(world, captured, _photo(1), url)
    real = rep._write_links

    def after_the_removal(*args: Any) -> Any:
        world.remove(FigureGallery.figure_id == _pid(removed))
        return real(*args)

    monkeypatch.setattr(rep, "_write_links", after_the_removal)
    report = world.repair()
    assert (report["counts"]["links"], report["written"]) == (1, 0)
    assert report["counts"]["images_skipped_removed_meanwhile"] == 1
    assert world.why(copy) is None  # its own link is untouched


@pytest.mark.parametrize("by", ["seeder", "repair"])
def test_a_removal_at_one_figure_does_not_hide_an_origin_that_refuses(
    world: _World, by: str
) -> None:
    """At figures 1 and 80, removed from 80, then a collector's photo at
    another address of 80: it is recorded, and refuses the picture that
    figure 1 still shows."""
    copy, url = world.published(1), MFC_USER.format(n=1)
    world.seed(_photo(1), 80, STORE.format(n=80), "amiami")
    world.remove(FigureGallery.figure_id == _pid(80))
    assert world.why(copy) is None
    if by == "seeder":
        world.seed(_photo(1), 80, url, "mfc")
    else:
        world.export(_photo(1), 80, url, "mfc")
        assert world.repair(allow_refused=1)["counts"]["links_that_refuse"] == 1
    assert world.why(copy) == "user_photo"


def test_a_removal_outside_the_family_does_not_count(world: _World) -> None:
    copy, url = world.published(1), STORE.format(n=9)
    world.seed(_photo(9), 80, url, "amiami")
    world.remove(FigureGallery.figure_id == _pid(80))
    world.empty(_resaved(_photo(1)), 91, url, "amiami", merged_into=90)
    assert world.repair()["written"] == 1 and world.why(copy) is None


def test_another_sources_or_a_removed_link_is_not_compared(world: _World) -> None:
    world.published(1, source_class="unknown")
    world.rows[-1] = world.rows[-1]._replace(source="amiami", source_class=None)
    world.published(2, source_class="unknown")
    world.rows[-1] = world.rows[-1]._replace(source_class=None)
    link = world.db.execute(
        select(FigureGallery).where(FigureGallery.figure_id == _pid(2))
    ).scalar_one()
    link.deleted_at = AT
    world.db.commit()
    assert world.repair()["counts"]["class_differences"] == 0


def test_a_removed_link_beside_a_live_one_keeps_its_class(world: _World) -> None:
    world.published(1)
    world.seed(_photo(1), 90, MFC_USER.format(n=1), "mfc", "unknown")
    world.export(_photo(1), 90, MFC_USER.format(n=1), "mfc", "user_photo")
    world.remove(FigureGallery.figure_id == _pid(90))
    counts = world.repair(correct_classes=True)["counts"]
    assert (counts["class_differences"], counts["classes_corrected"]) == (0, 0)
    assert world.classes() == [None, "unknown"]


def test_a_class_changed_meanwhile_is_left(world: _World, monkeypatch: pytest.MonkeyPatch) -> None:
    world.published(1, url=MFC_USER, source_class="unknown")
    world.rows[-1] = world.rows[-1]._replace(source_class=OFFICIAL)
    real = rep._write_classes

    def meanwhile(db: Session, changes: Any) -> int:
        db.execute(select(FigureGallery)).scalar_one().source_class = "retailer_studio"
        db.commit()
        return real(db, changes)

    monkeypatch.setattr(rep, "_write_classes", meanwhile)
    assert world.repair(correct_classes=True)["counts"]["classes_corrected"] == 0
    assert world.classes() == ["retailer_studio"]


# --------------------------------------------------------------------------
# races and kills
# --------------------------------------------------------------------------


@pytest.mark.parametrize("gone", ["its only link", "a planned address", "one link of two"])
def test_a_removal_while_the_run_judges_is_seen_when_it_writes(
    world: _World, monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    copy = world.published(1, url=STORE, source="amiami")
    world.export(_photo(1), 90, MFC_ITEM.format(n=1), "mfc")  # planned beside its live link
    world.seed(_photo(9), 90, MFC_ITEM.format(n=1), "mfc")  # another image at that address
    if gone == "one link of two":
        world.seed(_photo(1), 80, MFC_ITEM.format(n=80), "mfc")
        world.export(_photo(1), 80, MFC_ITEM.format(n=80), "mfc")
    figure = _pid(90) if gone == "a planned address" else _pid(1)
    real = rep._write_links

    def after_the_removal(*args: Any) -> Any:
        world.remove(FigureGallery.figure_id == figure)
        return real(*args)

    monkeypatch.setattr(rep, "_write_links", after_the_removal)
    links = world.links()
    report = world.repair()
    skipped = gone != "one link of two"
    assert report["counts"]["images_skipped_removed_meanwhile"] == skipped
    assert report["written"] == world.links() - links == (not skipped)
    assert world.why(copy) == ("no_origin" if gone == "its only link" else None)


def test_a_run_that_breaks_off_keeps_every_25_images_it_wrote(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    for n in range(1, 27):
        world.empty(_photo(n), n, STORE.format(n=n), "amiami")
    calls: list[int] = []
    real = rep.record_origin

    def breaks_off(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        if len(calls) > 25:
            raise RuntimeError("connection lost")
        return real(*args, **kwargs)

    monkeypatch.setattr(rep, "record_origin", breaks_off)
    with pytest.raises(RuntimeError, match="connection lost"):
        world.repair()
    world.db.rollback()
    assert world.links() == 25
    monkeypatch.setattr(rep, "record_origin", real)
    assert world.repair()["written"] == 1


def test_a_seeder_that_writes_the_link_first_costs_nothing(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    copies = _mixed(world)
    real, calls = rep.record_origin, 0

    def raced(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise IntegrityError("INSERT", {}, Exception("uq_figure_source_url_image"))
        return real(*args, **kwargs)

    monkeypatch.setattr(rep, "record_origin", raced)
    links = world.links()
    world.repair()
    assert world.links() == links + 4
    assert {name: world.why(copy) for name, copy in copies.items()} == AFTER


def test_written_counts_the_rows_of_this_run_only(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One planned link a seeder writes first, one address is removed."""
    _mixed(world)
    world.seed(_photo(9), 93, STORE.format(n=6), "amiami")  # another image, at "alone"'s address
    real, gained = rep._write_links, []

    def meanwhile(*args: Any) -> Any:
        world.seed(_resaved(_photo(1)), 1, MFC_ITEM.format(n=1), "mfc")
        world.remove(FigureGallery.figure_id == _pid(93))
        before = world.links()
        result = real(*args)
        gained.append(world.links() - before)
        return result

    monkeypatch.setattr(rep, "_write_links", meanwhile)
    report = world.repair()
    assert report["counts"]["links"] == 4
    assert report["written"] == sum(gained) == 2


def test_only_a_published_mask_can_turn_refused(world: _World) -> None:
    copy = world.published(1)
    world.db.execute(select(ImageMask)).scalar_one().status = "withdrawn"
    world.db.commit()
    world.export(_photo(1), 90, MFC_USER.format(n=1), "mfc")
    report = world.repair()
    assert (report["stopped"], report["turned_refused"], report["written"]) == (None, [], 1)
    assert world.why(copy) == "user_photo"


def test_a_write_that_keeps_failing_ends_the_run(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mixed(world)

    def fails(*args: Any, **kwargs: Any) -> Any:
        raise IntegrityError("INSERT", {}, Exception("not the race"))

    monkeypatch.setattr(rep, "record_origin", fails)
    with pytest.raises(IntegrityError):
        world.repair()


def test_a_killed_run_leaves_no_image_with_half_its_origins(
    world: _World, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = world.published(1)
    again = _resaved(_photo(1))
    world.empty(again, 1, MFC_ITEM.format(n=1), "mfc")
    world.export(again, 90, MFC_USER.format(n=1), "mfc")
    real, calls = rep.record_origin, 0

    def dies(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(rep, "record_origin", dies)
    with pytest.raises(KeyboardInterrupt):
        world.repair()
    world.db.rollback()
    assert world.why(copy) == "no_origin"
    monkeypatch.setattr(rep, "record_origin", real)
    world.repair()
    assert world.why(copy) == "user_photo"


# --------------------------------------------------------------------------
# judged again: the copies refused for want of an origin
# --------------------------------------------------------------------------


def _refused(world: _World, copy: str, reason: str = "no_origin") -> None:
    world.db.add(
        ImageMask(
            source_sha256=copy,
            pipeline_version=MASK_PIPELINE_VERSION,
            status="ineligible",
            reason=reason,
        )
    )
    world.db.commit()


@pytest.mark.parametrize(
    "other", [{"status": "withdrawn"}, {"status": "held"}, {"pipeline_version": "mask-v0"}]
)
def test_only_a_refusal_of_this_pipeline_version_is_requeued(
    world: _World, other: dict[str, str]
) -> None:
    copy = world.seed(_photo(1), 1, MFC_ITEM.format(n=1), "mfc")
    _refused(world, copy)
    row = world.db.execute(select(ImageMask)).scalar_one()
    for name, value in other.items():
        setattr(row, name, value)
    world.db.commit()
    report = rep.requeue_refused(world.db, dry_run=False)
    assert (report["judged"], report["requeued"]) == (0, [])
    assert world.db.scalar(select(func.count()).select_from(ImageMask)) == 1


def _ineligible(world: _World) -> dict[str, str | None]:
    world.db.expire_all()
    rows = world.db.execute(select(ImageMask).where(ImageMask.status == "ineligible")).scalars()
    return {row.source_sha256: row.reason for row in rows}


def test_only_what_may_carry_a_mask_now_is_requeued(world: _World) -> None:
    good = world.seed(_photo(1), 1, MFC_ITEM.format(n=1), "mfc")
    photo = world.seed(_photo(2), 2, MFC_USER.format(n=2), "mfc")
    empty = world.empty(_photo(3), 3, STORE.format(n=3), "amiami")
    other = world.seed(_photo(4), 4, MFC_ITEM.format(n=4), "mfc")
    for copy in (good, photo, empty):
        _refused(world, copy)
    _refused(world, other, reason="user_photo")
    before = _ineligible(world)
    dry = rep.requeue_refused(world.db, dry_run=True, page_size=2)
    assert _ineligible(world) == before
    report = rep.requeue_refused(world.db, dry_run=False, page_size=2)
    assert dry == {**report, "dry_run": True}
    assert report["judged"] == 3 and report["requeued"] == [good]
    assert report["still_refused"] == {"no_origin": 1, "user_photo": 1}
    assert set(_ineligible(world)) == {photo, empty, other}


# --------------------------------------------------------------------------
# the commands
# --------------------------------------------------------------------------


def _ago(**time: float) -> str:
    return (dt.datetime.now(dt.UTC) - dt.timedelta(**time)).isoformat()


TIME = _ago(minutes=1)


def _line(row: rep.OriginRow) -> str:
    return json.dumps(row._asdict())


def _mark(prefix: str, rows: int, *, parts: int = 1, at: str = TIME, idle: int = 0) -> str:
    return json.dumps(
        {
            "end": prefix, "parts": parts, "exported_at": at, "rows": rows,
            "left_out_suppressed": 0, "left_out_inactive_figure": idle,
        }
    )  # fmt: skip


@pytest.fixture()
def run(world: _World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., int]:
    monkeypatch.setattr(cli, "open_stores", lambda sandbox: (world.db, world.media))
    monkeypatch.setattr(world.db, "close", lambda: None)

    def go(*args: str, lines: list[str] | None = None) -> int:
        path = tmp_path / "origins.jsonl"
        whole: list[str] = []
        for prefix in ALL_PREFIXES:
            rows = [row for row in world.exported() if row.blob_sha256.startswith(prefix)]
            whole += [*map(_line, rows), _mark(prefix, len(rows), parts=16)]
        path.write_text("\n".join(["", "a header", *(lines or whole), "(2 rows)"]))
        return cli.main([a.replace("WORKLIST", str(path)) for a in args])

    return go


def test_the_commands_are_dry_runs_until_apply(world: _World, run: Callable[..., int]) -> None:
    copies = _mixed(world)
    _refused(world, copies["alone"])
    links = world.links()
    record = ("record-origins", "--worklist", "WORKLIST")
    assert run(*record) == 0 and run("requeue-refused") == 0
    assert world.links() == links and copies["alone"] in _ineligible(world)
    assert run(*record, "--apply") == 0 and run("requeue-refused") == 0
    assert copies["alone"] in _ineligible(world)  # it may go now, and no one said --apply
    assert run("requeue-refused", "--apply") == 0
    assert _ineligible(world) == {}
    assert {name: world.why(copy) for name, copy in copies.items()} == AFTER
    mask = world.db.execute(
        select(ImageMask).where(ImageMask.source_sha256 == copies["same"])
    ).scalar_one()
    assert servable(world.db, world.db.get(PublicObject, mask.mask_sha256), GRANTS)


def test_the_command_stops_and_takes_its_switches(world: _World, run: Callable[..., int]) -> None:
    copy = world.published(1, url=MFC_USER, source_class=OFFICIAL)
    world.rows[-1] = world.rows[-1]._replace(source_class=None)
    record = ("record-origins", "--worklist", "WORKLIST", "--apply")
    assert run(*record) == 0 and world.classes() == [OFFICIAL]
    assert run(*record, "--correct-classes") == 1 and world.classes() == [OFFICIAL]
    assert run(*record, "--allow-refused", "-1") == 2
    assert run(*record, "--correct-classes", "--allow-refused", "1") == 0
    assert world.why(copy) == "user_photo"


def test_a_trial_of_some_ranges_is_only_a_dry_run(world: _World, run: Callable[..., int]) -> None:
    _mixed(world)
    links = world.links()
    rows = [_line(row) for row in world.exported()]
    trial = [*rows, _mark("0", len(rows))]
    record = ("record-origins", "--worklist", "WORKLIST")
    assert run(*record, lines=trial) == 0
    assert run(*record, "--apply", lines=trial) == 2 and world.links() == links
    assert run(*record, "--apply") == 0 and world.links() > links


@pytest.mark.parametrize(
    ("at", "why"),
    [
        (_ago(hours=23), None),
        (_ago(hours=24, minutes=1), "older than 24 hours"),
        (_ago(minutes=-2), None),  # two servers' clocks
        (_ago(hours=-1), "from the future"),
        ("2026-12-25T09:00:00", "without a time zone"),
        ("infinity", "not a time"),
    ],
    ids=["23 h", "24 h 1 min", "2 min ahead", "1 h ahead", "no zone", "infinity"],
)
def test_only_an_export_of_the_last_day_is_applied(
    world: _World, run: Callable[..., int], tmp_path: Path, at: str, why: str | None
) -> None:
    """A picture suppressed since is not known to an old one. A dry run
    reads it and says so."""
    _mixed(world)
    links = world.links()
    lines = []
    for prefix in ALL_PREFIXES:
        rows = [row for row in world.exported() if row.blob_sha256.startswith(prefix)]
        lines += [*map(_line, rows), _mark(prefix, len(rows), parts=16, at=at)]
    doubt = _read(tmp_path, lines)[1]["apply_refuses"]
    assert doubt is None if why is None else why in doubt
    record = ("record-origins", "--worklist", "WORKLIST")
    assert run(*record, lines=lines) == 0 and world.links() == links
    assert run(*record, "--apply", lines=lines) == (0 if why is None else 2)
    assert (world.links() > links) == (why is None)


def test_a_run_that_is_refused_writes_nothing(
    world: _World, run: Callable[..., int], monkeypatch: pytest.MonkeyPatch
) -> None:
    _mixed(world)
    links = world.links()
    record = ("record-origins", "--worklist", "WORKLIST", "--apply")
    assert run(*record, lines=["{not json"]) == 2
    assert run("record-origins", "--worklist", "/nowhere/x.jsonl", "--apply") == 2
    monkeypatch.setattr("app.workers.mask_policy.configured_store_grants", dict)
    assert run(*record) == 2 and run("requeue-refused", "--apply") == 2
    assert world.links() == links


def test_every_bad_row_is_named(world: _World, tmp_path: Path) -> None:
    for n in (1, 2):
        world.export(_photo(n), n, MFC_ITEM.format(n=n), "mfc")
    good = [_line(row) for row in world.exported()]
    first = json.loads(good[0])
    bad_rows = [
        "{not json",
        *(json.dumps({k: v for k, v in first.items() if k != lost}) for lost in first),
        *(
            json.dumps({**first, **change})
            for change in (
                {"blob_sha256": "x"}, {"url": ""}, {"source": None}, {"source_class": "new"},
                {"suppressed": 0}, {"inactive": -1}, {"captures": True},
                {"merged": 1}, {"merged": True}, {"family": "x"}, {"family": [None]},
                {"family": ["another"]},
            )
        ),
    ]  # fmt: skip
    mark = _mark("0", len(good))
    assert len(_read(tmp_path, [*good, mark])[0]) == 2
    for bad in bad_rows:
        with pytest.raises(ValueError, match="line 1: "):
            _read(tmp_path, [bad, *good[1:], mark])


def _read(tmp_path: Path, *files: Sequence[str]) -> tuple[list[rep.OriginRow], dict[str, Any]]:
    paths = []
    for n, lines in enumerate(files):
        paths.append(tmp_path / f"part-{n}.jsonl")
        paths[-1].write_text("\n".join(lines) + "\n")
    export = OriginExport(paths)
    return list(export), export.summary


def test_a_whole_export_is_read_from_one_file_or_several(world: _World, tmp_path: Path) -> None:
    for n in (1, 2, 3):
        world.export(_photo(n), n, MFC_ITEM.format(n=n), "mfc")
    rows = world.exported()
    a, b, c = (_line(row) for row in rows)
    first, second = [a, b, _mark("0", 2, parts=2, idle=3)], [c, _mark("1", 1, parts=2, idle=4)]
    summary = {
        "exported_at": TIME, "ranges": "0 1",
        "left_out_suppressed": 0, "left_out_inactive_figure": 7,
        "apply_refuses": "the export is a trial of 0 1, not the whole spine",
    }  # fmt: skip
    assert _read(tmp_path, [*first, *second]) == (rows, summary)
    assert _read(tmp_path, first, second) == (rows, summary)


def test_an_export_that_is_not_whole_is_refused(world: _World, tmp_path: Path) -> None:
    for n in (1, 2, 3):
        world.export(_photo(n), n, MFC_ITEM.format(n=n), "mfc")
    a, b, c = (_line(row) for row in world.exported())
    zero, one = [a, b, _mark("0", 2, parts=2)], [c, _mark("1", 1, parts=2)]
    yesterday = [c, _mark("1", 1, parts=2, at=_ago(hours=20))]
    for files, why in (
        (([a, b],), "no end mark"),  # cut at a line end
        (([],), "no end mark"),
        (([a, zero[-1]], one), "range 0 has 1 rows, its mark says 2"),
        ((zero,), "1 ranges read"),  # a whole part missing
        ((zero, [*one, a]), "no end mark"),  # rows after the last mark
        ((zero, zero), "read from .* already"),
        ((zero, yesterday), "parts of different exports"),
        ((zero, [c, _mark("1", 1, parts=3)]), "not whole"),
    ):
        with pytest.raises(ValueError, match=why):
            _read(tmp_path, *files)
    with pytest.raises(ValueError, match="not whole"):
        list(OriginExport([]))


def test_the_exports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    def printed(*args: str) -> str:
        assert mb.main(["sql", *args]) == 0
        sql = capsys.readouterr().out
        assert sql.startswith("BEGIN TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY;")
        assert sql.endswith("ROLLBACK;\n") and sql.count("BEGIN") == 1
        return sql

    assert "NOT EXISTS" in printed("empty-originals")
    for prefix, after in (("0", "1"), ("9", "a"), ("0f", "10")):
        sql = printed("origins-worklist", "--prefix", prefix)
        assert f">= '\\x{prefix.ljust(64, '0')}'" in sql and f"< '\\x{after.ljust(64, '0')}'" in sql
        assert "'parts', 1," in sql
    assert "pi.blob_sha256 < " not in printed("origins-worklist", "--prefix", "f")
    whole = printed("origins-worklist")
    assert whole.count("'parts', 16,") == 16 and "'end', 'f'" in whole
    for bad in (["G"], [""], ["x'; DROP"], ["0" * 9], ["0", "0a"], ["1", "1"]):
        args = [arg for prefix in bad for arg in ("--prefix", prefix)]
        assert mb.main(["sql", "origins-worklist", *args]) == 2
    with pytest.raises(ValueError, match="no prefix"):
        origins_worklist_sql([])

    shas = tmp_path / "empty.txt"
    shas.write_text("header\n" + "b" * 64 + "\n " + "a" * 64 + "\n" + "a" * 64 + "\n(2 rows)\n")
    sql = printed("origins-outcomes", "--originals", str(shas))
    assert sql.count("a" * 64) == 1 and sql.count("b" * 64) == 1
    shas.write_text("(0 rows)\n")
    assert mb.main(["sql", "origins-outcomes", "--originals", str(shas)]) == 2
