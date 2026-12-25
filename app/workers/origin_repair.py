"""Give every image the origins the spine knows for its bytes.

A picture is judged by the gallery links of its images (app.publication); an
image with none is refused ``no_origin``. The spine knows every capture
(``mask_batch sql origins-worklist``).

``record_missing_origins`` writes the missing links; the judgment itself is
untouched, so a picture is then served or refused by its TRUE origins. An
image with no link gets its links only when the spine places ALL its captures
(none suppressed, hidden, without an address, or of a figure that is not
active), since a link would lift the refusal; otherwise it stays empty, so
refused. Those that only a missing address or an inactive figure keeps
refused are counted apart. A link more on an image that has a live one can
only make the judgment stricter, so it is written whatever else is known. An
image whose every link was removed gets none: it is refused for that, and a
link would lift it. Removals are read again, under a lock, in the
transaction that writes.

A merged figure's captures are recorded for the figure they were captured for,
as every seeder records them: a merge can be undone, and each figure's origin
keeps its own link. But an address removed under any figure of the family
(all that were merged together) gets no link under the others.

THE CLASS. A link whose class is not the spine's for that very capture is
counted, and corrected only when asked (``correct_classes``).

``requeue_refused`` clears the ``ineligible`` rows refused for want of an
origin whose copy may carry a mask now, so the next mask run mints it.
Neither runs a model."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import batched, groupby
from typing import Any, NamedTuple

from sqlalchemy import ColumnElement, Row, select, tuple_, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from ..models import (
    FigureGallery,
    ImageMask,
    ImageVersion,
    PublicObject,
    PublicObjectImage,
    UserImageLink,
)
from ..models import Image as ImageModel
from ..publication import images_behind, mask_refusal, store_revocations
from .mask import MASK_PIPELINE_VERSION
from .mask_policy import MASKABLE, ImageOrigin, Revoked, classify_origin
from .mask_seed import lock_images, record_origin

#: Images whose links one transaction writes: few, as it keeps them locked while it reads and writes.
IMAGES_PER_COMMIT = 25
#: Originals read, copies judged or rows written per transaction.
PAGE = 500
#: figure_galleries.source_url.
URL_MAX = 2048


class OriginRow(NamedTuple):
    """One capture the spine recorded (app.cli.origin_export)."""

    blob_sha256: str
    #: the figure it was captured for, merged since or not
    product_id: str
    #: None: the spine has no address for it
    url: str | None
    source: str
    source_class: str | None
    #: Whether ANY capture of these bytes is suppressed (that one is not exported).
    suppressed: bool
    #: How many captures of these bytes were left out: their figure is not active.
    inactive: int
    #: How many rows these bytes have in the export, this one included.
    captures: int
    #: Whether that figure was merged into another entry.
    merged: bool = False
    #: Every figure merged together with it, itself included; empty for none.
    family: tuple[str, ...] = ()


#: A gallery link's key for one image: (figure_id, source_url).
_Key = tuple[str, str]


class _ClassChange(NamedTuple):
    link_id: int
    old: str | None
    new: str | None


@dataclass
class _Plan:
    #: image id -> the links to write
    links: dict[int, dict[_Key, ImageOrigin]] = field(default_factory=dict)
    #: image id -> every address a removal of which forbids those links: their
    #: keys, under every figure of the family
    addresses: dict[int, set[_Key]] = field(default_factory=dict)
    #: image id -> its links whose class is not the spine's and may be corrected
    classes: dict[int, list[_ClassChange]] = field(default_factory=dict)
    #: every class difference, ``old -> new``, corrected or not
    differences: Counter[str] = field(default_factory=Counter)
    #: empty image id -> the links it would get but for a capture with no
    #: address: never written, only judged to count what that costs
    withheld: dict[int, dict[_Key, ImageOrigin]] = field(default_factory=dict)
    #: the empty images with no address at all
    unplaced: set[int] = field(default_factory=set)
    #: as ``withheld``, but for a capture of a figure that is not active
    idle: dict[int, dict[_Key, ImageOrigin]] = field(default_factory=dict)
    counts: Counter[str] = field(default_factory=Counter)


class _Known(NamedTuple):
    """What the export says of one original."""

    rows: list[OriginRow]
    #: by link key, a class beating none (the seed's rule); of a torn key the
    #: one that refuses a mask, if any does
    origins: dict[_Key, ImageOrigin]
    #: link key -> the same address under every figure of the family, its own too
    addresses: dict[_Key, set[_Key]]
    #: the keys the spine holds two classes or two sources for
    torn: set[_Key]
    #: the keys of a merged figure
    merged: set[_Key]

    @property
    def placed(self) -> bool:
        """Whether every capture can be recorded, but for its address."""
        return not self.torn and not any(row.suppressed or row.inactive for row in self.rows)

    @property
    def addressed(self) -> bool:
        return all(row.url is not None for row in self.rows)


def _empty_images(db: Session) -> dict[int, str]:
    """Every image a capture route recorded that has no gallery link at all
    (a removed link is one) and is not deleted: its id -> its sha."""
    linked = select(FigureGallery.id).where(FigureGallery.image_id == ImageModel.id).exists()
    rows = db.execute(
        select(ImageModel.id, ImageModel.sha256).where(
            ~linked, ImageModel.pixel_sha256.is_not(None), ImageModel.deleted_at.is_(None)
        )
    )
    return dict(rows.tuples().all())


def _removed(db: Session, keys: Iterable[_Key]) -> set[_Key]:
    """Those of ``keys`` some image's link was soft-deleted for: no link
    brings them back (app.workers.mask_seed.link_state)."""
    pair = tuple_(FigureGallery.figure_id, FigureGallery.source_url)
    gone: set[_Key] = set()
    for part in batched(sorted(keys), PAGE):
        rows = db.execute(
            select(FigureGallery.figure_id, FigureGallery.source_url).where(
                pair.in_(part), FigureGallery.deleted_at.is_not(None)
            )
        )
        gone.update((figure, url) for figure, url in rows)
    return gone


def _known(sha: str, rows: list[OriginRow], revoked: Revoked) -> _Known:
    """One original's captures; refused (ValueError) when they are not as
    many as each says there are: one that is missing could be the origin that
    refuses the picture."""
    if any(row.captures != len(rows) for row in rows):
        raise ValueError(
            f"original {sha}: {len(rows)} captures read, {rows[0].captures} exported: "
            "the export is not whole"
        )
    known = _Known(rows, {}, {}, set(), set())
    #: key -> source -> its classes; a class beats none, as in the seed. The
    #: spine holds one row a source there (unique on product, source, bytes).
    said: dict[_Key, dict[str, set[str]]] = {}
    for row in rows:
        if row.url is None:
            continue
        key = (row.product_id, row.url)
        known.addresses[key] = {key, *((figure, row.url) for figure in row.family)}
        if row.merged:
            known.merged.add(key)
        classes = said.setdefault(key, {}).setdefault(row.source, set())
        if row.source_class is not None:
            classes.add(row.source_class)
    for key, sources in said.items():
        origins = [
            ImageOrigin(key[1], source, source_class)
            for source, classes in sorted(sources.items())
            for source_class in (sorted(classes) if classes else (None,))
        ]
        if len(origins) > 1:
            known.torn.add(key)
        known.origins[key] = next((o for o in origins if _refuses(o, revoked)), origins[0])
    return known


def _refuses(origin: ImageOrigin, revoked: Revoked) -> bool:
    return classify_origin(origin, revoked=revoked) not in MASKABLE


def _origin(link: FigureGallery) -> ImageOrigin:
    return ImageOrigin(link.source_url, link.source, link.source_class)


def _plan(
    db: Session, captures: Iterable[OriginRow], empty: Mapping[int, str], revoked: Revoked
) -> _Plan:
    """What to write, read from the export and the database; nothing written."""
    plan = _Plan()
    uploaded = set(db.execute(select(UserImageLink.image_id).distinct()).scalars())
    originals = (
        (sha, _known(sha, list(rows), revoked))
        for sha, rows in groupby(captures, lambda c: c.blob_sha256)
    )
    for page in batched(originals, PAGE):
        ids: dict[str, int] = {}
        deleted: set[int] = set()
        for sha, image_id, deleted_at in db.execute(
            select(ImageModel.sha256, ImageModel.id, ImageModel.deleted_at).where(
                ImageModel.sha256.in_([sha for sha, _original in page])
            )
        ):
            ids[sha] = image_id
            if deleted_at is not None:
                deleted.add(image_id)
        links: dict[int, dict[_Key, FigureGallery]] = {}
        for link in db.execute(
            select(FigureGallery).where(FigureGallery.image_id.in_(ids.values()))
        ).scalars():
            links.setdefault(link.image_id, {})[link.figure_id, link.source_url] = link
        wanted: list[tuple[int, _Known, set[_Key]]] = []
        held: list[tuple[int, _Known, _Key, FigureGallery]] = []
        for sha, known in page:
            plan.counts["captures"] += len(known.rows)
            if sha not in ids:
                plan.counts["originals_not_seeded"] += 1
                continue
            image_id = ids[sha]
            if image_id in deleted:
                plan.counts["images_deleted"] += 1
                continue
            own = links.get(image_id, {})
            if not own and image_id not in empty:
                plan.counts["images_only_uploaded"] += 1  # no capture route recorded it
                continue
            if own and all(link.deleted_at is not None for link in own.values()):
                plan.counts["images_with_every_link_removed"] += 1
                continue
            held += [(image_id, known, key, own[key]) for key in known.origins if key in own]
            wanted.append((image_id, known, known.origins.keys() - own.keys()))
        removed = _removed(
            db,
            {k for _id, known, missing in wanted for key in missing for k in known.addresses[key]},
        )
        for image_id, known, missing in wanted:
            _place(plan, image_id, known, missing, removed, empty)
            if image_id in plan.links and image_id in uploaded:
                plan.counts["images_a_member_uploaded_too"] += 1
        lost = {i for i, _known, missing in wanted if missing - plan.links.get(i, {}).keys()}
        for image_id, known, key, link in held:
            whole = known.placed and known.addressed and image_id not in lost
            _compare(plan, link, known.origins[key], key in known.torn, whole, revoked)
        db.rollback()  # read only: no transaction open across the run
    return plan


def _compare(
    plan: _Plan,
    link: FigureGallery,
    origin: ImageOrigin,
    torn: bool,
    whole: bool,
    revoked: Revoked,
) -> None:
    """Count the link's class against the spine's for the same capture. ALL,
    NOT ANY, here too: a correction that would lift the link's refusal waits
    while any capture of the image cannot be recorded (not ``whole``). Of a
    torn address only a correction that refuses is a difference."""
    if torn:
        plan.counts["links_the_spine_is_torn_about"] += 1
        if not _refuses(origin, revoked):
            return
    if (
        link.deleted_at is not None
        or link.source != origin.source
        or link.source_class == origin.source_class
    ):
        return
    plan.differences[f"{link.source_class or 'none'} -> {origin.source_class or 'none'}"] += 1
    lifts = _refuses(_origin(link), revoked) and not _refuses(origin, revoked)
    if lifts and not whole:
        plan.counts["class_corrections_withheld"] += 1
        return
    change = _ClassChange(link.id, link.source_class, origin.source_class)
    plan.classes.setdefault(link.image_id, []).append(change)


def _place(
    plan: _Plan,
    image_id: int,
    known: _Known,
    missing: set[_Key],
    removed: set[_Key],
    empty: Mapping[int, str],
) -> None:
    """Plan one image's missing links. For an empty image ALL, NOT ANY: one
    capture that cannot be recorded leaves it empty, so refused."""
    fits = {}
    for key in sorted(missing):
        if len(key[1]) > URL_MAX:
            plan.counts["links_not_written_url_too_long"] += 1
        elif not removed.isdisjoint(known.addresses[key]):
            plan.counts["links_not_written_removed"] += 1
        else:
            fits[key] = known.origins[key]
    addresses = {k for key in fits for k in known.addresses[key]}
    if image_id not in empty:
        if fits:
            plan.links[image_id], plan.addresses[image_id] = fits, addresses
    elif known.torn or any(row.suppressed for row in known.rows) or len(fits) < len(missing):
        plan.counts["empty_images_not_all_known"] += 1
    elif not known.placed:
        plan.counts["empty_images_with_an_inactive_figure"] += 1
        if known.addressed:
            plan.idle[image_id] = fits
    elif known.addressed:
        plan.links[image_id], plan.addresses[image_id] = fits, addresses
    elif fits:
        plan.counts["empty_images_no_address_beside_a_live_capture"] += 1
        plan.withheld[image_id] = fits
    else:
        plan.counts["empty_images_no_address_at_all"] += 1
        plan.unplaced.add(image_id)
    plan.counts["links_for_merged_figures"] += len(
        plan.links.get(image_id, {}).keys() & known.merged
    )


def _copies_behind(db: Session, images: Sequence[int]) -> set[str]:
    """The clean copies those images are behind: linked, or their own."""
    linked = (
        select(PublicObjectImage.sha256)
        .join(PublicObject, PublicObject.sha256 == PublicObjectImage.sha256)
        .where(PublicObjectImage.image_id.in_(images), PublicObject.kind == "sanitized")
    )
    owned = (
        select(PublicObject.sha256)
        .join(ImageVersion, ImageVersion.id == PublicObject.image_version_id)
        .where(ImageVersion.image_id.in_(images), PublicObject.kind == "sanitized")
    )
    return {*db.execute(linked).scalars(), *db.execute(owned).scalars()}


class _Verdict(NamedTuple):
    """``eligible``, or the refusal and the source of the origin it is for."""

    reason: str
    source: str | None = None


ELIGIBLE = _Verdict("eligible")


def _verdict(pool: Iterable[Sequence[ImageOrigin]], revoked: Revoked) -> _Verdict:
    """The origins of each image behind a copy, judged as
    app.publication.mask_refusal judges them: all, never any."""
    for origins in pool:
        for origin in origins or [ImageOrigin(url=None)]:
            kind = classify_origin(origin, revoked=revoked)
            if kind not in MASKABLE:
                return _Verdict(kind, origin.source)
    return ELIGIBLE


class _Judged(NamedTuple):
    copy: str
    published: bool
    now: _Verdict
    #: with the missing links
    linked: _Verdict
    #: with the missing links and the spine's classes
    corrected: _Verdict
    #: the images behind it still without an origin, beside one that has one
    left_empty: frozenset[int] = frozenset()
    #: what alone keeps it refused, when one of KEPT_BY does
    kept_by: str | None = None


#: What can keep a copy refused though nothing known speaks against it.
KEPT_BY = ("no_address_beside_a_live_capture", "no_address_at_all", "inactive_figure")


def _kept_by(plan: _Plan, linked: Mapping[int, list[ImageOrigin]], revoked: Revoked) -> str | None:
    """The one of KEPT_BY that keeps a refused copy refused, each taken away
    in turn: with the withheld links it would be served; or if the images
    with no address at all did not count either; or with the links of images
    that also have a capture of an inactive figure."""
    pool = {
        image_id: origins + list(plan.withheld.get(image_id, {}).values())
        for image_id, origins in linked.items()
    }
    if _verdict(pool.values(), revoked) == ELIGIBLE:
        return "no_address_beside_a_live_capture"
    placed = {i: origins for i, origins in pool.items() if i not in plan.unplaced}
    if placed and _verdict(placed.values(), revoked) == ELIGIBLE:
        return "no_address_at_all"
    active = [o + list(plan.idle.get(i, {}).values()) for i, o in placed.items()]
    if active and _verdict(active, revoked) == ELIGIBLE:
        return "inactive_figure"
    return None


def _judged(db: Session, plan: _Plan, images: Iterable[int], revoked: Revoked) -> Iterator[_Judged]:
    """Every clean copy behind ``images``, now and after the plan."""
    copies: set[str] = set()
    for part in batched(sorted(images), PAGE):
        copies |= _copies_behind(db, part)
        db.rollback()
    for shas in batched(sorted(copies), PAGE):
        published = set(
            db.execute(
                select(ImageMask.source_sha256).where(
                    ImageMask.source_sha256.in_(shas), ImageMask.status == "ok"
                )
            ).scalars()
        )
        for copy in shas:
            ids = images_behind(db, copy)
            if ids is None:
                gone = _Verdict("deleted")
                yield _Judged(copy, copy in published, gone, gone, gone)
                continue
            rows: dict[int, list[FigureGallery]] = {image_id: [] for image_id in ids}
            for link in db.execute(
                select(FigureGallery)
                .where(FigureGallery.image_id.in_(ids), FigureGallery.deleted_at.is_(None))
                .order_by(FigureGallery.id)
            ).scalars():
                rows[link.image_id].append(link)
            now, corrected = [], []
            linked: dict[int, list[ImageOrigin]] = {}
            for image_id in ids:
                new = {c.link_id: c.new for c in plan.classes.get(image_id, ())}
                more = list(plan.links.get(image_id, {}).values())
                held = [ImageOrigin(g.source_url, g.source, g.source_class) for g in rows[image_id]]
                right = [
                    ImageOrigin(g.source_url, g.source, new.get(g.id, g.source_class))
                    for g in rows[image_id]
                ]
                now.append(held)
                linked[image_id] = held + more
                corrected.append(right + more)
            left = frozenset(i for i, origins in linked.items() if not origins)
            after = _verdict(linked.values(), revoked)
            yield _Judged(
                copy,
                copy in published,
                _verdict(now, revoked),
                after,
                _verdict(corrected, revoked),
                left if len(left) < len(ids) else frozenset(),
                None if after == ELIGIBLE else _kept_by(plan, linked, revoked),
            )
        db.rollback()


def _change(judged: Iterable[tuple[_Verdict, _Verdict]]) -> dict[str, object]:
    """How the published copies' verdicts change, by reason and source."""
    refused: Counter[str] = Counter()
    served: Counter[str] = Counter()
    still: Counter[str] = Counter()
    unchanged = 0
    for before, after in judged:
        name = " ".join(part for part in after if part)
        if after == ELIGIBLE:
            if before == ELIGIBLE:
                unchanged += 1
            else:
                served[before.reason] += 1
        elif before == ELIGIBLE:
            refused[name] += 1
        else:
            still[name] += 1
    return {
        "still_served": unchanged,
        "refused_to_served": dict(sorted(served.items())),
        "served_to_refused": dict(sorted(refused.items())),
        "still_refused": dict(sorted(still.items())),
    }


def _forbidden(db: Session, plan: _Plan, images: Sequence[int]) -> set[int]:
    """Those of ``images`` a removal forbids a link since they were planned:
    every link they have was removed, or a link at one of their addresses.
    Read as it stands now and locked FOR SHARE until the commit, as the
    seeder's own check (app.workers.mask_seed.link_state): a removal is seen,
    or it waits and then finds the links written here."""
    lock_images(db, images)
    columns = (
        FigureGallery.image_id,
        FigureGallery.figure_id,
        FigureGallery.source_url,
        FigureGallery.deleted_at,
    )

    def locked(where: ColumnElement[bool]) -> list[Row[Any]]:
        query = select(*columns).where(where).order_by(FigureGallery.id)
        return list(db.execute(query.with_for_update(read=True)))

    live: dict[int, bool] = {}
    for row in locked(FigureGallery.image_id.in_(images)):
        live[row.image_id] = live.get(row.image_id, False) or row.deleted_at is None
    gone: set[_Key] = set()
    pair = tuple_(FigureGallery.figure_id, FigureGallery.source_url)
    for keys in batched(sorted({k for i in images for k in plan.addresses[i]}), PAGE):
        gone |= {(r.figure_id, r.source_url) for r in locked(pair.in_(keys)) if r.deleted_at}
    return {i for i in images if not live.get(i, True) or not gone.isdisjoint(plan.addresses[i])}


def _write_links(db: Session, plan: _Plan, images: Sequence[int]) -> tuple[int, int]:
    """The links of these images, in one transaction: an empty image stays
    empty or gets all of them. How many were written, and how many images
    were skipped (``_forbidden``). A seeder that wrote one of them first
    wins; the images are then written again, finding its link."""
    for last in (False, True):
        try:
            forbidden = _forbidden(db, plan, images)
            written = 0
            for image_id in images:
                if image_id in forbidden:
                    continue
                for (figure_id, _url), origin in plan.links[image_id].items():
                    written += record_origin(db, image_id, figure_id, origin) == "free"
            db.commit()
            return written, len(forbidden)
        except IntegrityError:
            db.rollback()
            if last:
                raise
    raise AssertionError("unreachable")  # pragma: no cover


def _write_classes(db: Session, changes: Iterable[_ClassChange]) -> int:
    """Correct each link that still has the class it was judged with."""
    written = 0
    for part in batched(changes, PAGE):
        for change in part:
            found = db.execute(
                select(FigureGallery.id)
                .where(
                    FigureGallery.id == change.link_id,
                    FigureGallery.source_class.is_not_distinct_from(change.old),
                )
                .with_for_update()
            ).first()
            if found is not None:
                db.execute(
                    update(FigureGallery)
                    .where(FigureGallery.id == change.link_id)
                    .values(source_class=change.new)
                    .execution_options(synchronize_session=False)
                )
                written += 1
        db.commit()
    db.expire_all()
    return written


def record_missing_origins(
    db: Session,
    captures: Iterable[OriginRow],
    *,
    dry_run: bool = True,
    correct_classes: bool = False,
    allow_refused: int = 0,
) -> dict[str, object]:
    """Write every image the links ``captures`` give it and it lacks, and
    with ``correct_classes`` the spine's class on the links that differ. The
    rows of one original stand together in ``captures``.

    Everything is read and judged before anything is written. A run that
    would turn more than ``allow_refused`` published masks from served to
    refused writes NOTHING and says so under ``stopped``; ``turned_refused``
    names every one (a dry run's too). A rerun goes on with what is missing.

    ``published_with_links`` is what the missing links change for the copies
    with a published mask, ``published_with_links_and_classes`` what the
    class corrections change as well, whether or not this run writes them.
    ``kept_refused_by`` counts the copies that would be served but for a
    capture the spine has no address for, or one of a figure that is not
    active. ``written`` counts what this run wrote; an image a removal
    reached meanwhile is skipped and counted."""
    revoked = store_revocations(db)
    empty = _empty_images(db)
    plan = _plan(db, captures, empty, revoked)

    links: list[tuple[_Verdict, _Verdict]] = []
    classes: list[tuple[_Verdict, _Verdict]] = []
    others: Counter[str] = Counter()
    turned: list[dict[str, str | None]] = []
    beside_good: set[int] = set()
    kept = {f"{of}_{why}": 0 for of in ("published", "other") for why in KEPT_BY}
    for j in _judged(db, plan, {*empty, *plan.links, *plan.classes}, revoked):
        after = j.corrected if correct_classes else j.linked
        beside_good |= j.left_empty
        if j.kept_by is not None:
            kept[f"{'published' if j.published else 'other'}_{j.kept_by}"] += 1
        if not j.published:
            others[after.reason] += 1
            continue
        links.append((j.now, j.linked))
        classes.append((j.now, j.corrected))
        if j.now == ELIGIBLE and after != ELIGIBLE:
            turned.append({"clean_sha256": j.copy, "reason": after.reason, "source": after.source})

    stopped = None
    if len(turned) > allow_refused:
        stopped = (
            f"{len(turned)} published masks would turn from served to refused, more than the "
            f"{allow_refused} allowed: nothing was written"
        )
    written = skipped = corrected = 0
    if not dry_run and stopped is None:
        for part in batched(plan.links, IMAGES_PER_COMMIT):
            wrote, forbidden = _write_links(db, plan, part)
            written, skipped = written + wrote, skipped + forbidden
        if correct_classes:
            # by id, the order every writer locks links in
            corrected = _write_classes(db, sorted(c for cs in plan.classes.values() for c in cs))

    kinds = Counter(
        classify_origin(origin, revoked=revoked)
        for origins in plan.links.values()
        for origin in origins.values()
    )
    left = [sha for image_id, sha in empty.items() if image_id not in plan.links]
    return {
        "dry_run": dry_run,
        "stopped": None if dry_run else stopped,
        "counts": {
            "empty_images": len(empty),
            "empty_images_with_an_origin": len(empty) - len(left),
            "empty_images_left": len(left),
            "empty_images_left_beside_a_good_one": len(beside_good),
            "links": sum(kinds.values()),
            "links_that_refuse": sum(n for kind, n in kinds.items() if kind not in MASKABLE),
            "links_on_images_that_have_one": sum(
                len(origins) for image_id, origins in plan.links.items() if image_id not in empty
            ),
            "class_differences": sum(plan.differences.values()),
            "classes_corrected": corrected,
            "images_skipped_removed_meanwhile": skipped,
            **{
                name: plan.counts[name]
                for name in (
                    "links_for_merged_figures",
                    "captures",
                    "originals_not_seeded",
                    "images_deleted",
                    "images_only_uploaded",
                    "images_a_member_uploaded_too",
                    "empty_images_not_all_known",
                    "empty_images_with_an_inactive_figure",
                    "empty_images_no_address_beside_a_live_capture",
                    "empty_images_no_address_at_all",
                    "images_with_every_link_removed",
                    "links_not_written_removed",
                    "links_not_written_url_too_long",
                    "links_the_spine_is_torn_about",
                    "class_corrections_withheld",
                )
            },
        },
        "links_by_origin": dict(sorted(kinds.items())),
        "class_differences_by_change": dict(sorted(plan.differences.items())),
        "published_with_links": _change(links),
        "published_with_links_and_classes": _change(classes),
        "kept_refused_by": kept,
        "other_copies": dict(sorted(others.items())),
        "turned_refused": turned,
        "without_origin": sorted(left),
        "written": written + corrected,
    }


def requeue_refused(
    db: Session, *, dry_run: bool = True, page_size: int = PAGE
) -> dict[str, object]:
    """Judge again every copy refused ``no_origin`` at this pipeline version
    and clear the row of each that may carry a mask now: the next mask run
    takes it. A row still refused stays as it is."""
    requeued: list[str] = []
    refused: Counter[str] = Counter()
    judged = after = 0
    while True:
        rows = (
            db.execute(
                select(ImageMask)
                .where(
                    ImageMask.id > after,
                    ImageMask.status == "ineligible",
                    ImageMask.reason == "no_origin",
                    ImageMask.pipeline_version == MASK_PIPELINE_VERSION,
                )
                .order_by(ImageMask.id)
                .limit(page_size)
            )
            .scalars()
            .all()
        )
        if not rows:
            break
        after = rows[-1].id
        for row in rows:
            judged += 1
            refusal = mask_refusal(db, row.source_sha256)
            if refusal is not None:
                refused[refusal] += 1
                continue
            requeued.append(row.source_sha256)
            if not dry_run:
                db.delete(row)
        if dry_run:
            db.rollback()
        else:
            db.commit()
    return {
        "dry_run": dry_run,
        "judged": judged,
        "still_refused": dict(sorted(refused.items())),
        "requeued": requeued,
    }
