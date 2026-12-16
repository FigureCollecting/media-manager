"""SHOW-404: the replay publishes a mask exactly when the origin serves it.

The origin judges a mask on every request (app.publication.servable): no
capture of its bytes deleted, and some ``ok`` row whose clean copy is live
AND still mask-eligible over the current origins of every image behind it.
The replay used to publish on ``ok`` + a live copy alone, so the spine went
on listing masks the origin answered 404 for (a picture captured again as a
collector's photo, a gallery link soft-deleted, a store revoked). Both now
read one judgment, app.publication.mask_judgments.

The classes are SHOW-404's parity fixture (~/tmp/show404/fixture/gen_media.py
on the workstation: one object per servability class), built here through
the ORM, plus three ``held`` rows (MASKHELD: a held mask is never judged,
reported or withdrawn)."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from typing import Any

import pytest
from app import publication
from app.config import get_settings
from app.models import (
    FigureGallery,
    Image,
    ImageMask,
    ImageVersion,
    MaskStoreRevocation,
    PublicObject,
    PublicObjectImage,
    SpineMaskWithdrawal,
)
from app.publication import servable
from app.spine import replay as rp
from app.spine.media_client import RetryPolicy, SpineMediaClient, open_channel
from sqlalchemy import select
from sqlalchemy.orm import Session

from spine_fakes import AT, GROUND, FakeSpine, seed_copy, serve, sha

GRANTS = {"gkloot": ["www.gkloot.com"], "amiami": ["img.amiami.com"]}
ITEM = "https://static.myfigurecollection.net/upload/items/1/1.jpg"
PIC = "https://static.myfigurecollection.net/upload/pictures/1/1.jpg"

#: Mask label -> why the origin refuses it (None: it serves it).
EXPECTED: dict[str, str | None] = {
    "m1": None,  # an MFC item image
    "m2": "deleted",  # the copy's version soft-deleted
    "m4": "no_origin",  # no gallery link at all
    "m5": "user_photo",  # a collector's photo
    "m6": None,  # a collector's photo on the official gallery list
    "m7": None,  # a granted store, a granted host
    "m8": "not_granted",  # a granted store, another host
    "m9": "unknown_origin",  # source mfc, a host that is not MFC's
    "m10": "user_photo",  # an item image captured again as a collector's photo
    "m11": "withdrawn",  # a withdrawn row, never sent
    "m12": "withdrawn",  # a withdrawn row, its withdrawal already sent
    "m13": None,  # shared: one ok row refused (no_origin), one fine
    "m14": "deleted",  # a capture of the mask's own bytes soft-deleted
    "m16": "store_revoked",  # a persisted revocation
    "m17": None,  # an MFC item by query
    "m18": "no_origin",  # the only gallery link soft-deleted
    "m19": "deleted",  # the copy's image soft-deleted
    "m22": "user_photo",  # an MFC picture by query
    "m23": "unknown_origin",  # not http(s)
    "m24": "unknown_origin",  # userinfo in the URL
    "m25": None,  # a subdomain, upper case, a trailing dot
}
HELD = ("h1", "h2", "h3")


@pytest.fixture(autouse=True)
def _configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The replay passes no grants of its own: it reads the configured ones,
    as the origin's pods do (one ConfigMap for both)."""
    monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps(GRANTS))
    monkeypatch.setenv("MASK_STORE_REVOKED", "[]")
    monkeypatch.setenv("MASK_MFC_OFFICIAL_GALLERY", "true")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture()
def spine() -> Iterator[tuple[FakeSpine, str]]:
    fake = FakeSpine()
    with serve(fake) as url:
        yield fake, url


class _Fixture:
    """SHOW-404's classes. ``copy`` mirrors gen_media.py's: the copy's own
    image is reached through its version, other captures through links."""

    def __init__(self, db: Session) -> None:
        self.db = db
        self.versions = 0

    def image(self, label: str, *, deleted: bool = False) -> Image:
        image = Image(sha256=sha(f"img{label}"), mime="image/jpeg", width=1, height=1, bytes=1)
        image.deleted_at = AT if deleted else None
        self.db.add(image)
        self.db.flush()
        return image

    def gallery(
        self,
        image: Image,
        url: str,
        source: str,
        source_class: str | None = None,
        deleted: bool = False,
    ) -> None:
        self.db.add(
            FigureGallery(
                figure_id=f"f{image.id}",
                source_url=url,
                image_id=image.id,
                source=source,
                source_class=source_class,
                deleted_at=AT if deleted else None,
            )
        )

    def obj(self, address: str, kind: str, version: ImageVersion | None) -> None:
        clean = kind == "sanitized"
        self.db.add(
            PublicObject(
                sha256=address,
                kind=kind,
                mime="image/png",
                bytes=1,
                width=1,
                height=1,
                storage_key=f"o/{address}",
                image_version_id=version.id if version else None,
                pixel_sha256=sha(f"px{address}") if clean else None,
                own_pixel_sha256=sha(f"own{address}") if clean else None,
                created_at=AT,
            )
        )
        self.db.flush()

    def version(self, image: Image, *, deleted: bool = False) -> ImageVersion:
        self.versions += 1
        version = ImageVersion(image_id=image.id, version_no=1, storage_key=f"k{self.versions}")
        version.deleted_at = AT if deleted else None
        self.db.add(version)
        self.db.flush()
        return version

    def copy(
        self,
        label: str,
        *,
        version_deleted: bool = False,
        image_deleted: bool = False,
        gallery: tuple[tuple[Any, ...], ...] = (),
        linked: tuple[tuple[str | None, str, bool], ...] = (),
        no_version: bool = False,
    ) -> str:
        image = self.image(label, deleted=image_deleted)
        version = None if no_version else self.version(image, deleted=version_deleted)
        clean = sha(f"copy{label}")
        self.obj(clean, "sanitized", version)
        for link in gallery:
            self.gallery(image, *link)
        for url, source, link_deleted in linked:
            other = self.image(f"{label}{url}", deleted=link_deleted)
            self.db.add(PublicObjectImage(sha256=clean, image_id=other.id))
            if url:
                self.gallery(other, url, source)
        return clean

    def mask(self, label: str, source: str, status: str = "ok", version: str = "mask-v1") -> None:
        mask_sha = sha(label)
        if self.db.get(PublicObject, mask_sha) is None:
            self.obj(mask_sha, "mask", None)
        self.db.add(
            ImageMask(
                source_sha256=source,
                pipeline_version=version,
                status=status,
                reason={"withdrawn": "no_origin", "held": "full_frame"}.get(status),
                mask_sha256=mask_sha,
                created_at=AT,
                updated_at=AT,
                **GROUND,
            )
        )


def _classes(db: Session) -> dict[str, str]:
    """Builds every class; returns copy label -> clean copy address."""
    f = _Fixture(db)
    c: dict[str, str] = {}
    c["1"] = f.copy("1", gallery=((ITEM, "mfc"),))
    f.mask("m1", c["1"])
    c["2"] = f.copy("2", version_deleted=True, gallery=((ITEM + "2", "mfc"),))
    f.mask("m2", c["2"])
    c["3"] = f.copy("3", gallery=((ITEM + "3", "mfc"),), linked=((ITEM + "3b", "mfc", True),))
    c["4"] = f.copy("4")
    f.mask("m4", c["4"])
    c["5"] = f.copy("5", gallery=((PIC + "5", "mfc"),))
    f.mask("m5", c["5"])
    c["6"] = f.copy("6", gallery=((PIC + "6", "mfc", "manufacturer_press"),))
    f.mask("m6", c["6"])
    c["7"] = f.copy("7", gallery=(("https://www.gkloot.com/a.jpg", "gkloot"),))
    f.mask("m7", c["7"])
    c["8"] = f.copy("8", gallery=(("https://evil.example.com/a.jpg", "gkloot"),))
    f.mask("m8", c["8"])
    c["9"] = f.copy("9", gallery=(("https://other.example.com/upload/items/9.jpg", "mfc"),))
    f.mask("m9", c["9"])
    c["10"] = f.copy("10", gallery=((ITEM + "10", "mfc"),), linked=((PIC + "10", "mfc", False),))
    f.mask("m10", c["10"])
    c["11"] = f.copy("11", gallery=((PIC + "11", "mfc"),))
    f.mask("m11", c["11"], "withdrawn")
    c["12"] = f.copy("12", gallery=((PIC + "12", "mfc"),))
    f.mask("m12", c["12"], "withdrawn")
    db.add(
        SpineMaskWithdrawal(mask_sha256=sha("m12"), reason="no_origin", withdrawn_at=AT, sent_at=AT)
    )
    f.mask("m13", c["4"], version="mask-v2")  # refused there: no_origin
    f.mask("m13", c["1"], version="mask-v3")  # fine here: the origin's ANY rule
    f.mask("m14", c["1"], version="mask-v4")
    db.add(PublicObjectImage(sha256=sha("m14"), image_id=f.image("cap14", deleted=True).id))
    c["15"] = f.copy("15", no_version=True)
    c["16"] = f.copy("16", gallery=(("https://img.amiami.com/a.jpg", "amiami"),))
    f.mask("m16", c["16"])
    db.add(MaskStoreRevocation(source="amiami", revoked_at=AT))
    by_query = "https://myfigurecollection.net/?_tb=commit&objectType=item&objectId=7"
    c["17"] = f.copy("17", gallery=((by_query, "mfc"),))
    f.mask("m17", c["17"])
    c["18"] = f.copy("18", gallery=((ITEM + "18", "mfc", None, True),))
    f.mask("m18", c["18"])
    c["19"] = f.copy("19", image_deleted=True)
    f.mask("m19", c["19"])
    f.obj(sha("m20"), "mask", None)  # a mask object no row names
    f.obj(sha("matted21"), "matted", f.version(f.image("21")))
    picture = "https://myfigurecollection.net/?objectType=picture&objectId=7"
    c["22"] = f.copy("22", gallery=((picture, "mfc"),))
    f.mask("m22", c["22"])
    c["23"] = f.copy("23", gallery=(("ftp://www.gkloot.com/a.jpg", "gkloot"),))
    f.mask("m23", c["23"])
    c["24"] = f.copy("24", gallery=(("https://u@www.gkloot.com/a.jpg", "gkloot"),))
    f.mask("m24", c["24"])
    c["25"] = f.copy("25", gallery=(("https://cdn.WWW.GKLOOT.COM./a.jpg", "gkloot"),))
    f.mask("m25", c["25"])
    # MASKHELD: held on a copy the origin would serve a mask of, on one it
    # would refuse, and beside an ok row of the same copy.
    f.mask("h1", c["7"], "held", version="mask-v0")
    f.mask("h2", c["5"], "held", version="mask-v0")
    c["26"] = f.copy("26", gallery=((ITEM + "26", "mfc"),))
    f.mask("h3", c["26"], "held")
    db.commit()
    return c


def _objects(db: Session) -> list[PublicObject]:
    return list(db.execute(select(PublicObject).order_by(PublicObject.sha256)).scalars())


def _mask_rows(db: Session) -> list[tuple[Any, ...]]:
    db.expire_all()
    return [
        (r.id, r.source_sha256, r.pipeline_version, r.status, r.reason, r.mask_sha256, r.updated_at)
        for r in db.execute(select(ImageMask).order_by(ImageMask.id)).scalars()
    ]


def _run(db: Session, url: str, **config: Any) -> tuple[int, list[dict[str, Any]]]:
    lines: list[dict[str, Any]] = []
    code = rp.run_replay(
        db,
        rp.ReplayConfig(**config),
        connect=lambda: SpineMediaClient(
            open_channel(url),
            policy=RetryPolicy(max_attempts=2, initial_backoff=0.01),
            sleep=lambda s: None,
        ),
        emit=lines.append,
    )
    return code, lines


def _stored(lines: list[dict[str, Any]], rpc: str) -> int:
    return sum(line[rpc]["stored"] for line in lines if line["event"] == "batch")


def _depict_all(db: Session, fake: FakeSpine) -> None:
    for origin in db.execute(select(Image.sha256)).scalars():
        fake.depict(origin)


# ---------------------------------------------------------------------------
# A1: the replay and the origin agree on every class
# ---------------------------------------------------------------------------


def test_the_fixture_holds_the_classes_it_names(db_session: Session) -> None:
    """The origin's own verdict per class, so the parity below cannot pass on
    a fixture that lost its refusals."""
    _classes(db_session)
    for label, refusal in EXPECTED.items():
        obj = db_session.get(PublicObject, sha(label))
        assert servable(db_session, obj) is (refusal is None), label
    for label in (*HELD, "m20", "matted21"):
        assert not servable(db_session, db_session.get(PublicObject, sha(label))), label


def test_the_plan_publishes_a_mask_exactly_when_the_origin_serves_it(
    db_session: Session,
) -> None:
    _classes(db_session)
    plan = rp.load_plan(db_session)
    served = {o.sha256 for o in _objects(db_session) if servable(db_session, o)}
    masks = {o.sha256 for o in _objects(db_session) if o.kind != "sanitized"}
    copies = {o.sha256 for o in _objects(db_session) if o.kind == "sanitized"}
    assert plan.published == served & masks
    assert plan.live == served & copies
    reported = {m.mask_sha256 for records in plan.reports.values() for m in records}
    assert reported == served & masks
    withdrawn = {w.mask_sha256 for ws in plan.withdrawals.values() for w in ws}
    assert withdrawn == {sha(label) for label, refusal in EXPECTED.items() if refusal is not None}


def test_a_run_leaves_the_spine_listing_exactly_what_the_origin_serves(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    _classes(db_session)
    _depict_all(db_session, fake)
    code, _ = _run(db_session, url)
    assert code == rp.EXIT_DONE
    for obj in _objects(db_session):
        if obj.kind == "sanitized":
            continue
        assert fake.published(obj.sha256) is servable(db_session, obj), obj.sha256[:8]
    # every refused mask with a row is withdrawn BY NAME, with the origin's reason
    reasons = {m.mask_sha256.hex(): m.reason for m in fake.sent("WithdrawMask") if not m.restore}
    assert reasons == {
        sha(label): ("no_origin" if refusal == "withdrawn" else refusal)
        for label, refusal in EXPECTED.items()
        if refusal is not None
    }


def test_a_row_is_reported_only_for_a_copy_that_may_carry_it(db_session: Session) -> None:
    """m13: the origin serves the bytes through copy 1; copy 4 (no origin) has
    an ok row of them too. The bytes stay, and copy 4's row is not reported."""
    c = _classes(db_session)
    plan = rp.load_plan(db_session)
    carriers = {
        m.clean_sha256
        for records in plan.reports.values()
        for m in records
        if m.mask_sha256 == sha("m13")
    }
    assert carriers == {c["1"]}
    assert sha("m13") not in {w.mask_sha256 for w in plan.withdrawals_for(c["4"])}


# ---------------------------------------------------------------------------
# A2, A5, A6, A7: drift, withdrawal, rerun, restore
# ---------------------------------------------------------------------------


def _drift(db: Session, origin: str, *, deleted: bool) -> None:
    image = db.execute(select(Image).where(Image.sha256 == origin)).scalar_one()
    link = db.execute(select(FigureGallery).where(FigureGallery.image_id == image.id)).scalar_one()
    link.deleted_at = AT if deleted else None
    db.commit()


def test_a_mask_that_drifts_out_of_eligibility_is_withdrawn_and_its_photo_stays(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    a = seed_copy(db_session, "a")
    pid = fake.depict(a["origin"])
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    mask = db_session.get(PublicObject, a["masks"][0])
    assert fake.published(a["masks"][0]) and servable(db_session, mask)

    _drift(db_session, a["origin"], deleted=True)  # its only origin goes: no_origin
    assert not servable(db_session, mask)
    before = _mask_rows(db_session)
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE
    assert not fake.published(a["masks"][0])
    sent = [m for m in fake.sent("WithdrawMask") if not m.restore]
    assert [(m.mask_sha256.hex(), m.reason) for m in sent] == [(a["masks"][0], "no_origin")]
    assert _stored(lines, "WithdrawMask") == 1
    # the photo: its clean copy is still registered, its depiction still derived
    assert bytes.fromhex(a["clean"]) in fake.registry
    assert fake.depictions[pid]["state"] == "derived"
    assert servable(db_session, db_session.get(PublicObject, a["clean"]))
    # the replay judges; it never writes the mask rows (that is reevaluate's)
    assert _mask_rows(db_session) == before

    # A6: a rerun withdraws nothing new
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE
    assert _stored(lines, "WithdrawMask") == 0 and _stored(lines, "ReportMask") == 0
    assert db_session.execute(select(SpineMaskWithdrawal.mask_sha256)).scalars().all() == [
        a["masks"][0]
    ]

    # A7: eligible again -> reported and restored
    _drift(db_session, a["origin"], deleted=False)
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE
    assert fake.published(a["masks"][0]) and _stored(lines, "RestoreMask") == 1
    assert db_session.get(SpineMaskWithdrawal, a["masks"][0]) is None


def test_a_second_run_over_every_class_stores_nothing(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    _classes(db_session)
    _depict_all(db_session, fake)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    listed = {key: dict(value) for key, value in fake.masks.items()}
    tombstones = dict(fake.tombstones)
    code, lines = _run(db_session, url)
    assert code == rp.EXIT_DONE
    for rpc in ("ReportDerivative", "ReportMask", "RestoreMask", "WithdrawMask"):
        assert _stored(lines, rpc) == 0, rpc
    assert fake.masks == listed and fake.tombstones == tombstones


# ---------------------------------------------------------------------------
# A3: MASKHELD
# ---------------------------------------------------------------------------


def test_held_masks_are_never_judged_reported_or_withdrawn(
    db_session: Session, spine: tuple[FakeSpine, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, url = spine
    _classes(db_session)
    _depict_all(db_session, fake)
    held = {bytes.fromhex(sha(label)) for label in HELD}
    judged: list[str] = []
    real = publication.mask_judgments

    def spy(db: Session, mask_sha256: str, *args: Any, **kwargs: Any) -> Any:
        judged.append(mask_sha256)
        return real(db, mask_sha256, *args, **kwargs)

    monkeypatch.setattr(publication, "mask_judgments", spy)
    before = _mask_rows(db_session)
    assert sum(1 for row in before if row[3] == "held") == len(HELD)
    for dry_run in (True, False, False):
        assert _run(db_session, url, dry_run=dry_run)[0] == rp.EXIT_DONE
    assert judged and not {bytes.fromhex(m) for m in judged} & held
    for rpc in ("ReportMask", "WithdrawMask"):
        assert not {m.mask_sha256 for m in fake.sent(rpc)} & held, rpc
    assert not held & set(fake.tombstones)
    # no image_masks row -- held or not -- is changed by a replay
    assert _mask_rows(db_session) == before


# ---------------------------------------------------------------------------
# A4: derivatives unaffected
# ---------------------------------------------------------------------------


def test_every_live_copy_is_still_reported_whatever_its_mask(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    c = _classes(db_session)
    _depict_all(db_session, fake)
    assert _run(db_session, url)[0] == rp.EXIT_DONE
    reported = {r.derivative_sha256.hex() for r in fake.sent("ReportDerivative")}
    live = {
        o.sha256 for o in _objects(db_session) if o.kind == "sanitized" and servable(db_session, o)
    }
    assert reported == live
    # the copies whose masks the origin refuses are among them
    refused = ("4", "5", "8", "9", "10", "16", "18", "22", "23", "24")
    assert {c[label] for label in refused} <= reported
    # and the replay still cannot withdraw a derivative: only masks are named
    assert not {m.mask_sha256.hex() for m in fake.sent("WithdrawMask")} & set(c.values())


# ---------------------------------------------------------------------------
# A9 and failure class 2: one judgment, and an error is never a refusal
# ---------------------------------------------------------------------------


def test_the_origin_and_the_replay_read_the_same_judgment(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = seed_copy(db_session, "a")
    mask = db_session.get(PublicObject, a["masks"][0])
    assert servable(db_session, mask)
    assert rp.load_plan(db_session).published == {a["masks"][0]}

    def refuse(db: Session, mask_sha256: str, *args: Any, **kwargs: Any) -> Any:
        return iter([(a["clean"], "refused_by_the_test")])

    monkeypatch.setattr(publication, "mask_judgments", refuse)
    assert not servable(db_session, mask)
    plan = rp.load_plan(db_session)
    assert plan.published == set() and plan.reports_for(a["clean"]) == []
    assert [(w.mask_sha256, w.reason) for w in plan.withdrawals_for(a["clean"])] == [
        (a["masks"][0], "refused_by_the_test")
    ]


def test_a_judgment_that_raises_stops_the_run_and_withdraws_nothing(
    db_session: Session, spine: tuple[FakeSpine, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A database fault (a missing grant, an outage) must never be read as
    'the origin refuses it': that would withdraw every mask on the spine."""
    fake, url = spine
    a = seed_copy(db_session, "a")
    fake.depict(a["origin"])
    assert _run(db_session, url)[0] == rp.EXIT_DONE and fake.published(a["masks"][0])

    def broken(*args: Any, **kwargs: Any) -> str | None:
        raise PermissionError("permission denied for table figure_galleries")

    monkeypatch.setattr(publication, "mask_refusal", broken)
    with pytest.raises(PermissionError):
        _run(db_session, url)
    assert fake.sent("WithdrawMask") == []
    assert fake.published(a["masks"][0])
    assert db_session.execute(select(SpineMaskWithdrawal)).scalars().all() == []


def test_the_judgment_reads_the_revocations_once_per_load(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The origin reads the persisted revocations per request; the replay
    reads them once per batch of copies it loads, not once per mask."""
    for tag in ("a", "b", "c"):
        seed_copy(db_session, tag, masks=(("mask-v1", "ok", f"m{tag}"),))
    calls: list[dt.datetime] = []
    real = publication.store_revocations

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(AT)
        return real(*args, **kwargs)

    monkeypatch.setattr(publication, "store_revocations", counted)
    plan = rp.load_plan(db_session)
    assert len(plan.published) == 3 and len(calls) == 1


def test_a_load_judges_its_own_copies_only_and_forgets_the_last_ones(db_session: Session) -> None:
    """The run loads one batch's copies at a time: a verdict from an earlier
    batch must not stand in for a fresh one (the picture may have drifted
    since), and the run must not grow by a mask per original it has passed."""
    a = seed_copy(db_session, "a", masks=(("mask-v1", "ok", "ma"),))
    b = seed_copy(db_session, "b", masks=(("mask-v1", "ok", "shared"),))
    c = seed_copy(db_session, "c", masks=(("mask-v1", "ok", "shared"),), origins=False)
    plan = rp.load_plan(db_session, details=False)
    assert plan.published == set()  # nothing is judged in the index
    plan.load(db_session, [a["clean"], b["clean"]])
    assert plan.published == {a["masks"][0], b["masks"][0]}
    _drift(db_session, b["origin"], deleted=True)  # the shared mask loses its one carrier
    plan.load(db_session, [c["clean"]])
    assert plan.published == set()
    assert [(w.mask_sha256, w.reason) for w in plan.withdrawals_for(c["clean"])] == [
        (c["masks"][0], "no_origin")
    ]


def test_a_withdrawn_row_is_never_reported_even_beside_an_ok_row_of_the_same_bytes(
    db_session: Session,
) -> None:
    """One copy, two pipeline versions, the same mask bytes: the old version
    withdrawn, the new one ok. The bytes are served, so nothing is withdrawn;
    only the ok row is reported."""
    a = seed_copy(
        db_session, "a", masks=(("mask-v1", "withdrawn", "same"), ("mask-v2", "ok", "same"))
    )
    plan = rp.load_plan(db_session)
    assert plan.published == {a["masks"][0]}
    assert [m.pipeline_version for m in plan.reports_for(a["clean"])] == ["mask-v2"]
    assert plan.withdrawals_for(a["clean"]) == []


def test_the_plan_line_counts_the_ok_rows_it_will_judge(db_session: Session) -> None:
    """The masks are judged per batch, so the plan line cannot say how many
    are published; it says how many ok rows there are to judge."""
    seed_copy(db_session, "a", masks=(("mask-v1", "ok", "ma"), ("mask-v0", "held", "mh")))
    seed_copy(db_session, "b", masks=(("mask-v1", "withdrawn", "mb"),))
    seed_copy(db_session, "c", masks=(("mask-v1", "ok", "mc"),), origins=False)
    lines: list[dict[str, Any]] = []
    code = rp.run_replay(
        db_session,
        rp.ReplayConfig(dry_run=True),
        connect=lambda: (_ for _ in ()).throw(AssertionError("a dry run opens no channel")),
        emit=lines.append,
    )
    assert code == rp.EXIT_DONE
    plan_line = next(line for line in lines if line["event"] == "plan")
    assert plan_line["ok_mask_rows"] == 2 and "published_masks" not in plan_line
    would = [(line["rpc"], line.get("reason")) for line in lines if line["event"] == "would_send"]
    assert ("WithdrawMask", "no_origin") in would and ("WithdrawMask", "store_revoked") in would


def test_shared_bytes_refused_for_different_reasons_carry_each_rows_own_reason(
    db_session: Session,
) -> None:
    """CHAL1 SHOULD 3 (survivor 1): one mask's bytes on two copies, both
    refused, each for its own reason (no origin left; a collector's photo).
    Each copy's withdrawal names its own row's refusal, never the first
    row's."""
    x = seed_copy(db_session, "x", masks=(("mask-v1", "ok", "shared"),), origins=False)
    y = seed_copy(db_session, "y", masks=(("mask-v1", "ok", "shared"),), origins=False)
    image = db_session.execute(select(Image).where(Image.sha256 == y["origin"])).scalar_one()
    db_session.add(FigureGallery(figure_id="fy", source_url=PIC, image_id=image.id, source="mfc"))
    db_session.commit()
    plan = rp.load_plan(db_session, details=False)
    plan.load(db_session, [x["clean"], y["clean"]])
    assert plan.published == set()
    reasons = {
        copy: [(w.mask_sha256, w.reason) for w in plan.withdrawals_for(copy)]
        for copy in (x["clean"], y["clean"])
    }
    assert reasons == {
        x["clean"]: [(x["masks"][0], "no_origin")],
        y["clean"]: [(y["masks"][0], "user_photo")],
    }


def test_an_ok_row_missing_from_its_judgment_is_never_reported(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CHAL1 SHOULD 3 (survivor 3): the batch reads its ok rows, then judges
    their bytes; a row that stopped being ok in between (withdrawn by
    reevaluate, held) is not in the judgment. It is never reported, and its
    bytes, served by no row, are withdrawn with no reason recorded."""
    a = seed_copy(db_session, "a", masks=(("mask-v1", "ok", "ma"),))
    real = publication.mask_judgments

    def changed_meanwhile(db: Session, mask_sha256: str, *args: Any, **kwargs: Any) -> Any:
        return iter(()) if mask_sha256 == a["masks"][0] else real(db, mask_sha256, *args, **kwargs)

    monkeypatch.setattr(publication, "mask_judgments", changed_meanwhile)
    plan = rp.load_plan(db_session, details=False)
    plan.load(db_session, [a["clean"]])
    assert plan.reports_for(a["clean"]) == []
    assert plan.objectless == {}
    assert [(w.mask_sha256, w.reason) for w in plan.withdrawals_for(a["clean"])] == [
        (a["masks"][0], rp.NO_REASON)
    ]
