"""SHOW-404: ``masks reevaluate`` is the only run that withdraws by the grants.

The origin judges a mask on every request (app.publication.servable). What
the spine lists follows from two steps: reevaluate judges each ``ok`` and
``withdrawn`` row by the origin's own row rule (mask_row_refusal) and writes
image_masks.status, under one limit for the whole run; the replay sends what
the status says and judges nothing by the grants. So no stop or resume of a
replay can split a limit (CHAL3 B3), and a wrong grants list withdraws
nothing: reevaluate refuses it, or stops at its limit.

The classes are SHOW-404's parity fixture (one object per servability class),
built here through the ORM, plus three ``held`` rows."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterator
from typing import Any

import app.cli.mask_report  # noqa: F401  (loaded, so the guard below can patch it)
import grpc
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
from app.publication import mask_row_refusal, servable
from app.spine import replay as rp
from app.spine.media_client import RetryPolicy, SpineMediaClient, open_channel
from app.workers import mask_job, mask_policy
from app.workers.mask_job import reevaluate_masks, revoke_store
from app.workers.withdrawal_limit import WithdrawalLimit
from sqlalchemy import select
from sqlalchemy.orm import Session

from spine_fakes import AT, GROUND, FakeSpine, serve, sha

GRANTS = {"gkloot": ["www.gkloot.com"], "amiami": ["img.amiami.com"]}
ITEM = "https://static.myfigurecollection.net/upload/items/1/1.jpg"
PIC = "https://static.myfigurecollection.net/upload/pictures/1/1.jpg"

#: Three wrong grants lists: none at all, a store dropped, its list emptied.
BAD_GRANTS: dict[str, dict[str, list[str]]] = {
    "none": {},
    "dropped": {"amiami": GRANTS["amiami"]},
    "emptied": {**GRANTS, "gkloot": []},
}
#: 5 withdrawals, no share: as on prod, where the count (500) binds.
LIMIT = WithdrawalLimit(max_count=5, max_percent=100)
NO_LIMIT = WithdrawalLimit(allowed=1000)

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


def _grants(monkeypatch: pytest.MonkeyPatch, value: object) -> None:
    monkeypatch.setenv("MASK_STORE_GRANTS", json.dumps(value))
    get_settings.cache_clear()


@pytest.fixture(autouse=True)
def _configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("MASK_STORE_REVOKED", "[]")
    monkeypatch.setenv("MASK_MFC_OFFICIAL_GALLERY", "true")
    _grants(monkeypatch, GRANTS)
    yield
    get_settings.cache_clear()


@pytest.fixture()
def spine() -> Iterator[tuple[FakeSpine, str]]:
    fake = FakeSpine()
    with serve(fake) as url:
        yield fake, url


class ParityFixture:
    """SHOW-404's classes. ``copy``: the copy's own image is reached through
    its version, other captures through links."""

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
        linked: tuple[tuple[str, str], ...] = (),
    ) -> str:
        image = self.image(label, deleted=image_deleted)
        clean = sha(f"copy{label}")
        self.obj(clean, "sanitized", self.version(image, deleted=version_deleted))
        for link in gallery:
            self.gallery(image, *link)
        for url, source in linked:
            other = self.image(f"{label}{url}")
            self.db.add(PublicObjectImage(sha256=clean, image_id=other.id))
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


def _classes(db: Session) -> None:
    f = ParityFixture(db)
    one = f.copy("1", gallery=((ITEM, "mfc"),))
    f.mask("m1", one)
    f.mask("m2", f.copy("2", version_deleted=True, gallery=((ITEM + "2", "mfc"),)))
    four = f.copy("4")
    f.mask("m4", four)
    five = f.copy("5", gallery=((PIC + "5", "mfc"),))
    f.mask("m5", five)
    f.mask("m6", f.copy("6", gallery=((PIC + "6", "mfc", "manufacturer_press"),)))
    seven = f.copy("7", gallery=(("https://www.gkloot.com/a.jpg", "gkloot"),))
    f.mask("m7", seven)
    f.mask("m8", f.copy("8", gallery=(("https://evil.example.com/a.jpg", "gkloot"),)))
    f.mask("m9", f.copy("9", gallery=(("https://other.example.com/upload/items/9.jpg", "mfc"),)))
    f.mask("m10", f.copy("10", gallery=((ITEM + "10", "mfc"),), linked=((PIC + "10", "mfc"),)))
    f.mask("m11", f.copy("11", gallery=((PIC + "11", "mfc"),)), "withdrawn")
    f.mask("m12", f.copy("12", gallery=((PIC + "12", "mfc"),)), "withdrawn")
    db.add(
        SpineMaskWithdrawal(mask_sha256=sha("m12"), reason="no_origin", withdrawn_at=AT, sent_at=AT)
    )
    f.mask("m13", four, version="mask-v2")  # refused there: no_origin
    f.mask("m13", one, version="mask-v3")  # fine here: the origin's ANY rule
    f.mask("m14", one, version="mask-v4")
    db.add(PublicObjectImage(sha256=sha("m14"), image_id=f.image("cap14", deleted=True).id))
    f.mask("m16", f.copy("16", gallery=(("https://img.amiami.com/a.jpg", "amiami"),)))
    db.add(MaskStoreRevocation(source="amiami", revoked_at=AT))
    by_query = "https://myfigurecollection.net/?_tb=commit&objectType=item&objectId=7"
    f.mask("m17", f.copy("17", gallery=((by_query, "mfc"),)))
    f.mask("m18", f.copy("18", gallery=((ITEM + "18", "mfc", None, True),)))
    f.mask("m19", f.copy("19", image_deleted=True))
    picture = "https://myfigurecollection.net/?objectType=picture&objectId=7"
    f.mask("m22", f.copy("22", gallery=((picture, "mfc"),)))
    f.mask("m23", f.copy("23", gallery=(("ftp://www.gkloot.com/a.jpg", "gkloot"),)))
    f.mask("m24", f.copy("24", gallery=(("https://u@www.gkloot.com/a.jpg", "gkloot"),)))
    f.mask("m25", f.copy("25", gallery=(("https://cdn.WWW.GKLOOT.COM./a.jpg", "gkloot"),)))
    # held on a copy the origin would serve a mask of, on one it would
    # refuse, and alone on a third
    f.mask("h1", seven, "held", version="mask-v0")
    f.mask("h2", five, "held", version="mask-v0")
    f.mask("h3", f.copy("26", gallery=((ITEM + "26", "mfc"),)), "held")
    db.commit()


class Killed(Exception):
    pass


def _replay(
    db: Session,
    url: str,
    *,
    kill_at: int | None = None,
    at: Callable[[int], None] | None = None,
    **config: Any,
) -> int | None:
    """The replay's exit code; None when it was killed at batch ``kill_at``
    (0-based). ``at`` runs before each batch."""

    def item(index: int, fn: Callable[[], Any]) -> Any:
        if index == kill_at:
            raise Killed
        if at is not None:
            at(index)
        return fn()

    try:
        return rp.run_replay(
            db,
            rp.ReplayConfig(**config),
            connect=lambda: SpineMediaClient(
                open_channel(url),
                policy=RetryPolicy(max_attempts=2, initial_backoff=0.01),
                sleep=lambda s: None,
            ),
            emit=lambda line: None,
            sleep=lambda s: None,
            item=item,
        )
    except Killed:
        db.rollback()
        return None


def _depict_all(db: Session, fake: FakeSpine) -> None:
    for origin in db.execute(select(Image.sha256)).scalars():
        fake.depict(origin)


def _served(db: Session, label: str) -> bool:
    db.expire_all()
    obj = db.get(PublicObject, sha(label))
    assert obj is not None
    return servable(db, obj)


def _differences(db: Session, fake: FakeSpine) -> dict[str, tuple[bool, bool]]:
    """Mask label -> (the origin serves it, the spine lists it) where they differ."""
    pairs = {label: (_served(db, label), fake.published(sha(label))) for label in EXPECTED}
    return {label: pair for label, pair in pairs.items() if pair[0] != pair[1]}


def _rows(db: Session, *labels: str) -> list[tuple[Any, ...]]:
    db.expire_all()
    query = select(ImageMask).order_by(ImageMask.id)
    if labels:
        query = query.where(ImageMask.mask_sha256.in_([sha(label) for label in labels]))
    return [
        (r.id, r.mask_sha256, r.status, r.reason, r.updated_at) for r in db.execute(query).scalars()
    ]


def _stores(db: Session, n_mfc: int, n_gk: int) -> tuple[ParityFixture, list[str]]:
    """``n_mfc`` MFC item masks and ``n_gk`` gkloot masks, all ok."""
    f = ParityFixture(db)
    for i in range(n_mfc):
        f.mask(f"m{i}", f.copy(f"m{i}", gallery=((ITEM + f"m{i}", "mfc"),)))
    for i in range(n_gk):
        url = f"https://www.gkloot.com/{i}.jpg"
        f.mask(f"g{i}", f.copy(f"g{i}", gallery=((url, "gkloot"),)))
    db.commit()
    return f, [f"g{i}" for i in range(n_gk)]


def _link(db: Session, label: str, *, deleted: bool) -> None:
    """Soft-delete (or bring back) the gallery links of copy ``label``."""
    image = db.execute(select(Image).where(Image.sha256 == sha(f"img{label}"))).scalar_one()
    for link in db.execute(
        select(FigureGallery).where(FigureGallery.image_id == image.id)
    ).scalars():
        link.deleted_at = AT if deleted else None
    db.commit()


# ---------------------------------------------------------------------------
# The replay judges nothing by the grants
# ---------------------------------------------------------------------------

JUDGMENTS = (
    "mask_refusal",
    "mask_row_refusal",
    "store_revocations",
    "configured_store_grants",
    "configured_revocations",
    "mask_eligibility",
)


def test_a_replay_calls_no_grants_judgment(
    db_session: Session, spine: tuple[FakeSpine, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every name of the grants judgment raises, in every app module that
    holds it; the replay (a dry run and a real one) still finishes."""
    fake, url = spine
    _classes(db_session)
    _depict_all(db_session, fake)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the replay judged a mask by the grants")

    patched = set()
    for name, module in list(sys.modules.items()):
        for judgment in JUDGMENTS if name.split(".")[0] == "app" else ():
            if hasattr(module, judgment):
                monkeypatch.setattr(module, judgment, forbidden)
                patched.add(judgment)
    assert patched == set(JUDGMENTS)
    with pytest.raises(AssertionError):
        publication.mask_refusal(db_session, sha("copy1"))
    assert _replay(db_session, url, dry_run=True) == rp.EXIT_DONE
    assert _replay(db_session, url) == rp.EXIT_DONE
    assert fake.published(sha("m1"))


@pytest.mark.parametrize("stop_at", [5, 8, 11])
def test_a_lease_failure_and_its_retry_withdraw_nothing(
    db_session: Session,
    spine: tuple[FakeSpine, str],
    monkeypatch: pytest.MonkeyPatch,
    stop_at: int,
) -> None:
    """CHAL3 probe 1: gkloot is dropped, the spine fails one batch's lease
    past the retries (exit 3) and the Job's retry resumes."""
    fake, url = spine
    _, gk = _stores(db_session, 6, 8)
    _depict_all(db_session, fake)
    assert _replay(db_session, url) == rp.EXIT_DONE
    _grants(monkeypatch, BAD_GRANTS["dropped"])

    def fail(index: int) -> None:
        if index == stop_at:
            fake.fail("LeasePendingImages", *[grpc.StatusCode.UNAVAILABLE] * 2)

    assert _replay(db_session, url, at=fail, batch_size=1) == 3
    fake.failures.clear()
    assert _replay(db_session, url, batch_size=1) == rp.EXIT_DONE
    assert [m for m in gk if not fake.published(sha(m))] == []


@pytest.mark.parametrize("shared", [False, True], ids=["own-bytes", "shared-bytes"])
@pytest.mark.parametrize("grants", BAD_GRANTS.values(), ids=BAD_GRANTS.keys())
def test_no_wrong_grants_list_withdraws_at_any_stop(
    db_session: Session,
    spine: tuple[FakeSpine, str],
    monkeypatch: pytest.MonkeyPatch,
    grants: dict[str, list[str]],
    shared: bool,
) -> None:
    """CHAL3 probe 2, at every batch: reevaluate stops at its limit, a replay
    is killed and resumed, and all 8 gkloot masks stay listed. ``shared``: a
    withdrawn row of another copy names the same mask bytes, which the old
    replay's limit did not count."""
    fake, url = spine
    f, gk = _stores(db_session, 6, 8)
    if shared:
        for i, label in enumerate(gk):
            other = f.copy(f"x{i}", gallery=((PIC + f"x{i}", "mfc"),))
            f.mask(label, other, "withdrawn", "mask-v0")
        db_session.commit()
    _depict_all(db_session, fake)
    batches: list[int] = []
    assert _replay(db_session, url, at=batches.append, batch_size=1) == rp.EXIT_DONE
    assert len(batches) >= 14
    _grants(monkeypatch, grants)
    before = _rows(db_session)
    for kill_at in batches:
        report = reevaluate_masks(db_session, dry_run=False, limit=LIMIT)
        assert report["stopped"] == "8 withdrawals is more than the limit of 5 a run"
        assert report["withdrawal_reasons"] == {"not_granted": 8}
        assert _replay(db_session, url, kill_at=kill_at, batch_size=1) is None
        assert _replay(db_session, url, batch_size=1) == rp.EXIT_DONE
        assert [m for m in gk if not fake.published(sha(m))] == [], kill_at
    assert _rows(db_session) == before


def test_a_withdrawal_and_its_restore_each_land_in_one_split_pass(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    _stores(db_session, 6, 4)
    _depict_all(db_session, fake)
    batches: list[int] = []
    _replay(db_session, url, at=batches.append, batch_size=1)
    assert len(batches) >= 10
    for kill_at in batches:
        for deleted, changed in ((True, "withdrawn"), (False, "restored")):
            _link(db_session, "g2", deleted=deleted)
            report = reevaluate_masks(db_session, dry_run=False, limit=LIMIT)
            assert report[changed] == [sha("copyg2")]
            assert _replay(db_session, url, kill_at=kill_at, batch_size=1) is None
            assert _replay(db_session, url, batch_size=1) == rp.EXIT_DONE
            assert fake.published(sha("g2")) is not deleted, (kill_at, changed)


# ---------------------------------------------------------------------------
# One row rule: reevaluate, then one replay, equals the origin
# ---------------------------------------------------------------------------


def test_the_fixture_holds_the_classes_it_names(db_session: Session) -> None:
    """The origin's own verdict per class, so the parity below cannot pass on
    a fixture that lost its refusals."""
    _classes(db_session)
    assert {label: _served(db_session, label) for label in (*EXPECTED, *HELD)} == {
        **{label: refusal is None for label, refusal in EXPECTED.items()},
        **dict.fromkeys(HELD, False),
    }


def test_reevaluate_then_one_replay_lists_exactly_what_the_origin_serves(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    fake, url = spine
    _classes(db_session)
    _depict_all(db_session, fake)
    held = _rows(db_session, *HELD)
    assert len(held) == len(HELD)
    _replay(db_session, url)
    assert _differences(db_session, fake) != {}  # the drift SHOW-404 found

    first = reevaluate_masks(db_session, dry_run=False, limit=NO_LIMIT)
    assert first["withdrawal_reasons"] == {
        "deleted": 3,
        "no_origin": 3,  # m4, m18 and m13's row on copy 4
        "not_granted": 1,
        "store_revoked": 1,
        "unknown_origin": 3,
        "user_photo": 3,
    }
    assert sum(first["withdrawal_reasons"].values()) == len(first["withdrawn"])
    _replay(db_session, url)
    assert _differences(db_session, fake) == {}
    for label in HELD:
        assert not fake.published(sha(label)), label

    after = _rows(db_session)
    second = reevaluate_masks(db_session, dry_run=False, limit=NO_LIMIT)
    assert (second["withdrawn"], second["restored"], second["withdrawal_reasons"]) == ([], [], {})
    _replay(db_session, url)
    assert _rows(db_session) == after
    assert _rows(db_session, *HELD) == held
    assert _differences(db_session, fake) == {}


def test_a_mask_whose_own_bytes_were_deleted_is_withdrawn_until_they_come_back(
    db_session: Session, spine: tuple[FakeSpine, str]
) -> None:
    """m14: the clean copy may carry a mask, but a capture of the mask's very
    bytes is soft-deleted, which the origin refuses."""
    fake, url = spine
    _classes(db_session)
    _depict_all(db_session, fake)

    def state() -> tuple[str, str | None]:
        ((_, _, status, reason, _),) = _rows(db_session, "m14")
        return status, reason

    for _ in range(2):  # withdrawn, and still withdrawn on the next run
        reevaluate_masks(db_session, dry_run=False, limit=NO_LIMIT)
        assert state() == ("withdrawn", "deleted")
    _replay(db_session, url)
    assert not fake.published(sha("m14"))

    capture = db_session.execute(select(Image).where(Image.sha256 == sha("imgcap14"))).scalar_one()
    capture.deleted_at = None
    db_session.commit()
    report = reevaluate_masks(db_session, dry_run=False, limit=NO_LIMIT)
    assert (report["restored"], report["withdrawal_reasons"]) == ([sha("copy1")], {})
    assert state() == ("ok", None)
    _replay(db_session, url)
    assert fake.published(sha("m14")) and _served(db_session, "m14")


def test_a_row_with_no_mask_bytes_is_judged_by_its_copy(db_session: Session) -> None:
    """mask_sha256 is nullable: no capture can be behind bytes no row names."""
    _classes(db_session)
    assert mask_row_refusal(db_session, None, sha("copy1")) is None
    assert mask_row_refusal(db_session, None, sha("copy5")) == "user_photo"
    assert mask_row_refusal(db_session, sha("m14"), sha("copy1")) == "deleted"


@pytest.mark.parametrize("restore", [False, True], ids=["withdraw", "restore"])
@pytest.mark.parametrize("flip_at", range(11))
def test_reevaluate_writing_during_a_replay_heals_in_the_next_pass(
    db_session: Session, spine: tuple[FakeSpine, str], flip_at: int, restore: bool
) -> None:
    """Two copies' rows name one mask (g0). reevaluate writes one of the rows
    while a replay is at batch ``flip_at``; after the next pass the spine
    equals the origin."""
    fake, url = spine
    f, gk = _stores(db_session, 6, 4)
    f.mask("g0", f.copy("x", gallery=((ITEM + "x", "mfc"),)), "ok", "mask-v0")
    db_session.commit()
    _depict_all(db_session, fake)
    _replay(db_session, url)
    if restore:  # both rows withdrawn; one comes back during the replay
        _link(db_session, "g0", deleted=True)
        _link(db_session, "x", deleted=True)
        reevaluate_masks(db_session, dry_run=False, limit=LIMIT)
        assert not _served(db_session, "g0")
    flipped: list[int] = []

    def flip(index: int) -> None:
        if index == flip_at:
            _link(db_session, "x", deleted=not restore)
            report = reevaluate_masks(db_session, dry_run=False, limit=LIMIT)
            flipped.extend([index] * len(report["restored" if restore else "withdrawn"]))

    assert _replay(db_session, url, at=flip, batch_size=1) == rp.EXIT_DONE
    assert flipped == [flip_at]
    assert _replay(db_session, url, batch_size=1) == rp.EXIT_DONE
    assert [m for m in gk if not (_served(db_session, m) and fake.published(sha(m)))] == []


# ---------------------------------------------------------------------------
# A cut run, its transactions, and the commands without a limit
# ---------------------------------------------------------------------------


def _refused(db: Session, n_refused: int, n_restore: int) -> None:
    f = ParityFixture(db)
    for i in range(n_refused):
        f.mask(f"r{i}", f.copy(f"r{i}", gallery=((PIC + f"r{i}", "mfc"),)))
    for i in range(n_restore):
        f.mask(f"b{i}", f.copy(f"b{i}", gallery=((ITEM + f"b{i}", "mfc"),)), "withdrawn")
    db.commit()


def _killing(monkeypatch: pytest.MonkeyPatch, kill_at: int) -> None:
    """The ``kill_at``-th judgment (1-based) ends the run as a SIGKILL would:
    not an Exception, so nothing in reevaluate handles it."""
    calls = 0

    def judged(*args: Any, **kwargs: Any) -> str | None:
        nonlocal calls
        calls += 1
        if calls == kill_at:
            raise KeyboardInterrupt
        return mask_row_refusal(*args, **kwargs)

    monkeypatch.setattr(mask_job, "mask_row_refusal", judged)


@pytest.mark.parametrize("kill_at", range(1, 13))
def test_a_killed_run_never_writes_more_than_the_judged_set(
    db_session: Session, monkeypatch: pytest.MonkeyPatch, kill_at: int
) -> None:
    """4 rows to withdraw, 2 to restore: judgments 1-6 judge, 7-12 write.
    Killed while judging, nothing is written; killed while writing and run
    again, the two runs together write exactly the judged set."""
    _refused(db_session, 4, 2)
    before = _rows(db_session)
    _killing(monkeypatch, kill_at)
    with pytest.raises(KeyboardInterrupt):
        reevaluate_masks(db_session, dry_run=False, limit=LIMIT, batch_size=2)
    db_session.rollback()
    after = _rows(db_session)
    assert sum(a != b for a, b in zip(before, after, strict=True)) == max(0, kill_at - 7)
    monkeypatch.setattr(mask_job, "mask_row_refusal", mask_row_refusal)
    reevaluate_masks(db_session, dry_run=False, limit=LIMIT, batch_size=2)
    assert [row[2] for row in _rows(db_session)] == ["withdrawn"] * 4 + ["ok"] * 2


@pytest.mark.parametrize(("max_count", "written"), [(5, False), (6, True)], ids=["over", "at"])
def test_the_limit_is_one_for_the_whole_run_not_one_a_page(
    db_session: Session, max_count: int, written: bool
) -> None:
    """6 withdrawals and 2 restores, a row a page: no page alone is over a
    limit of 5, the run is, and then nothing is written, restores included."""
    _refused(db_session, 6, 2)
    before = _rows(db_session)
    limit = WithdrawalLimit(max_count=max_count, max_percent=100)
    report = reevaluate_masks(db_session, dry_run=False, limit=limit, batch_size=1)
    assert report["withdrawal_reasons"] == {"user_photo": 6}
    if written:
        assert (len(report["withdrawn"]), len(report["restored"])) == (6, 2)
        assert [row[2] for row in _rows(db_session)] == ["withdrawn"] * 6 + ["ok"] * 2
    else:
        assert report["stopped"] == "6 withdrawals is more than the limit of 5 a run"
        assert (report["withdrawn"], report["restored"]) == ([], [])
        assert _rows(db_session) == before


def test_no_transaction_covers_more_rows_than_the_constant(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An open transaction holds the locks a migration's ALTER waits for
    (CHAL3 SHOULD 1; on postgres in test_reevaluate_pg.py)."""
    assert mask_job.JUDGED_PER_TRANSACTION == 100
    _refused(db_session, 0, 7)
    monkeypatch.setattr(mask_job, "JUDGED_PER_TRANSACTION", 3)
    events: list[str] = []
    rollback = db_session.rollback

    def rolled_back() -> None:
        events.append("|")
        rollback()

    def judged(*args: Any, **kwargs: Any) -> str | None:
        events.append("j")
        return mask_row_refusal(*args, **kwargs)

    monkeypatch.setattr(db_session, "rollback", rolled_back)
    monkeypatch.setattr(mask_job, "mask_row_refusal", judged)
    reevaluate_masks(db_session, dry_run=True, batch_size=5)
    assert "".join(events) == "|jjj|jjj|j"


def test_the_reasons_survive_a_run_the_limit_stops(db_session: Session) -> None:
    """The count alone could hide a dropped store: an operator reads the
    reasons before allowing it. They count what was judged, so a dry run, a
    stopped run and the run that writes agree."""
    _classes(db_session)
    dry = reevaluate_masks(db_session, dry_run=True, limit=NO_LIMIT)
    stopped = reevaluate_masks(db_session, dry_run=False, limit=LIMIT)
    assert (stopped["withdrawn"], stopped["restored"]) == ([], [])
    assert stopped["stopped"] == "14 withdrawals is more than the limit of 5 a run"
    applied = reevaluate_masks(db_session, dry_run=False, limit=NO_LIMIT)
    assert dry["withdrawal_reasons"] == stopped["withdrawal_reasons"]
    assert applied["withdrawal_reasons"] == stopped["withdrawal_reasons"]
    assert sum(stopped["withdrawal_reasons"].values()) == 14 == len(applied["withdrawn"])


def test_revoke_store_still_withdraws_a_whole_store(db_session: Session) -> None:
    """An explicit command for one store: no limit, and the reason says so."""
    _, gk = _stores(db_session, 1, 8)
    report = revoke_store(db_session, "gkloot", dry_run=False)["reevaluate"]
    assert (len(report["withdrawn"]), report["stopped"]) == (8, None)
    assert report["withdrawal_reasons"] == {"store_revoked": 8}
    assert {row[2:4] for row in _rows(db_session, *gk)} == {("withdrawn", "store_revoked")}


@pytest.fixture()
def task(db_session: Session, monkeypatch: pytest.MonkeyPatch) -> Callable[..., dict[str, Any]]:
    """The Celery task, on the test's session."""
    from contextlib import contextmanager

    from app.workers import tasks

    @contextmanager
    def session() -> Iterator[Session]:
        yield db_session

    monkeypatch.setattr(tasks, "worker_session", session)
    return tasks.reevaluate_published_masks


@pytest.mark.parametrize(
    "grants", [None, {}, {"gkloot": [], "amiami": []}], ids=["null", "none", "all-empty"]
)
@pytest.mark.parametrize("apply", [False, True], ids=["dry-run", "apply"])
def test_the_task_refuses_grants_that_name_no_store_domain(
    db_session: Session,
    task: Callable[..., dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
    grants: object,
    apply: bool,
) -> None:
    """The one other way to run a whole-table apply: it gets the CLI's check."""
    _, gk = _stores(db_session, 1, 8)
    before = _rows(db_session)
    _grants(monkeypatch, grants)
    with pytest.raises(mask_policy.GrantsMissing, match="names no store domain"):
        task(apply=apply)
    assert _rows(db_session) == before


def test_the_task_obeys_the_withdrawal_limit(
    db_session: Session, task: Callable[..., dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dropped store: 8 of 9 rows is over 1 %, so nothing is written; with
    the grants right again the task writes what drifted."""
    _stores(db_session, 199, 8)
    before = _rows(db_session)
    _grants(monkeypatch, BAD_GRANTS["dropped"])
    report = task(apply=True)
    assert report["stopped"] == "8 withdrawals is more than 1 % of the 207 rows judged"
    assert (report["withdrawn"], report["withdrawal_reasons"]) == ([], {"not_granted": 8})
    assert _rows(db_session) == before

    _grants(monkeypatch, GRANTS)
    _link(db_session, "g2", deleted=True)
    assert task()["withdrawn"] == [sha("copyg2")]  # a dry run by default
    assert _rows(db_session) == before
    report = task(apply=True)
    assert (report["withdrawn"], report["stopped"]) == ([sha("copyg2")], None)
    assert [row[2:4] for row in _rows(db_session, "g2")] == [("withdrawn", "no_origin")]


def test_the_judgment_names_are_the_policys() -> None:
    """The guard above patches by name: a renamed judgment must not slip by."""
    assert all(hasattr(publication, n) or hasattr(mask_policy, n) for n in JUDGMENTS)
