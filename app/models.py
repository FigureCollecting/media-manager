from __future__ import annotations

import datetime as dt
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
    false,
)
from sqlalchemy.dialects.postgresql import CITEXT, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class Image(Base):
    __tablename__ = "images"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    phash: Mapped[str | None] = mapped_column(String(64))
    mime: Mapped[str | None] = mapped_column(String(100))
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    bytes: Mapped[int | None] = mapped_column(BigInteger)
    storage_key: Mapped[str | None] = mapped_column(String(512), unique=True)
    #: The PIXEL DIGEST of this capture (``mask_seed.pixel_digest``), recorded
    #: by every capture route (the seed, the gallery ingest) through
    #: ``mask_seed.link_capture``: the key a clean copy minted LATER finds
    #: this capture by, so it is linked behind that copy whichever came
    #: first. NULL for an image no capture route has recorded (an upload).
    pixel_sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    deleted_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    versions: Mapped[list[ImageVersion]] = relationship(
        back_populates="image", cascade="all, delete-orphan"
    )


class ImageVersion(Base):
    __tablename__ = "image_versions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), nullable=False
    )
    version_no: Mapped[int] = mapped_column(Integer, nullable=False)
    derived_from_version: Mapped[int | None] = mapped_column(Integer)
    transform_spec: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    mime: Mapped[str | None] = mapped_column(String(100))
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    bytes: Mapped[int | None] = mapped_column(BigInteger)
    storage_key: Mapped[str] = mapped_column(String(512), unique=True)
    visibility: Mapped[str] = mapped_column(String(16), default="private", nullable=False)
    age_rating: Mapped[int] = mapped_column(SmallInteger, default=0, nullable=False)
    alt_for_version_id: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    deleted_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    matted: Mapped[bool] = mapped_column(Boolean, server_default=false(), nullable=False)
    bottom_margin_frac: Mapped[float | None] = mapped_column(Float)
    contact_band_center_x_frac: Mapped[float | None] = mapped_column(Float)
    contact_band_width_frac: Mapped[float | None] = mapped_column(Float)
    thumbhash: Mapped[str | None] = mapped_column(String(64))
    dominant_color: Mapped[str | None] = mapped_column(String(32))

    __table_args__ = (
        UniqueConstraint("image_id", "version_no", name="uq_image_version_no"),
        CheckConstraint(
            "visibility in ('private','tenant','public','catalog')", name="ck_visibility"
        ),
    )

    image: Mapped[Image] = relationship(back_populates="versions")


class UserImageLink(Base):
    __tablename__ = "user_image_links"

    user_id: Mapped[str] = mapped_column(UUID(as_uuid=False), primary_key=True)
    tenant_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), primary_key=True
    )
    current_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("image_versions.id", ondelete="SET NULL")
    )
    role: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    actor_user_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))
    actor_service: Mapped[str | None] = mapped_column(String(100))
    tenant_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))
    image_id: Mapped[int | None] = mapped_column(Integer)
    version_id: Mapped[int | None] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(100), nullable=False)
    details: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)
    ts: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )


class Album(Base):
    __tablename__ = "albums"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    tenant_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))
    owner_user_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    default_visibility: Mapped[str] = mapped_column(String(16), default="private", nullable=False)
    is_shareable: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    allow_item_override: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    share_token_hash: Mapped[str | None] = mapped_column(String(128))
    share_age_threshold: Mapped[int] = mapped_column(SmallInteger, default=0, nullable=False)
    deleted_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        CheckConstraint(
            "default_visibility in ('private','tenant','public')", name="ck_album_visibility"
        ),
    )


class AlbumItem(Base):
    __tablename__ = "album_items"

    album_id: Mapped[int] = mapped_column(
        ForeignKey("albums.id", ondelete="CASCADE"), primary_key=True
    )
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), nullable=False
    )
    version_id: Mapped[int | None] = mapped_column(Integer)
    item_visibility: Mapped[str | None] = mapped_column(String(16))


class Tag(Base):
    __tablename__ = "tags"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(CITEXT, unique=True, nullable=False)
    scope: Mapped[str] = mapped_column(String(16), nullable=False)
    tenant_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))
    owner_user_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))

    __table_args__ = (CheckConstraint("scope in ('global','tenant','user')", name="ck_tag_scope"),)


class ImageTag(Base):
    __tablename__ = "image_tags"

    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), primary_key=True
    )
    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"), primary_key=True)
    tenant_id: Mapped[str | None] = mapped_column(
        UUID(as_uuid=False), primary_key=True, default="00000000-0000-0000-0000-000000000000"
    )
    owner_user_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))


class AlbumTag(Base):
    __tablename__ = "album_tags"

    album_id: Mapped[int] = mapped_column(
        ForeignKey("albums.id", ondelete="CASCADE"), primary_key=True
    )
    tag_id: Mapped[int] = mapped_column(ForeignKey("tags.id", ondelete="CASCADE"), primary_key=True)


class ExternalRef(Base):
    __tablename__ = "external_refs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    ref_type: Mapped[str] = mapped_column(String(50), nullable=False)
    ref_id: Mapped[str] = mapped_column(String(200), nullable=False)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), nullable=False
    )
    version_id: Mapped[int | None] = mapped_column(Integer)
    tenant_id: Mapped[str | None] = mapped_column(UUID(as_uuid=False))

    __table_args__ = (UniqueConstraint("ref_type", "ref_id", name="uq_ref_type_id"),)


class ServiceClient(Base):
    __tablename__ = "service_clients"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    secret_hash: Mapped[str] = mapped_column(String(200), nullable=False)
    scopes: Mapped[str] = mapped_column(Text, nullable=False)


class FigureGallery(Base):
    __tablename__ = "figure_galleries"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    figure_id: Mapped[str] = mapped_column(String(200), nullable=False)
    source_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), nullable=False
    )
    position: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    caption: Mapped[str | None] = mapped_column(Text)
    source: Mapped[str] = mapped_column(String(50), nullable=False, default="mfc")
    #: Who made the image, as the capture lane classified it (the spine's
    #: product_image.source_class, carried by the mask work list); NULL when
    #: it did not. ``manufacturer_press`` on an MFC picture = the official
    #: gallery list (GAL3, app.workers.mask_policy). Set once, never replaced.
    source_class: Mapped[str | None] = mapped_column(String(32))
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    deleted_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (
        #: Per IMAGE (migration 0013): a URL served again with new bytes is a new
        #: image, and keeps its own origin (app.workers.mask_seed.link_state).
        #: Also the index the gallery's figure_id reads take (MEDIADB, migration 0010:
        #: an index on figure_id alone was its prefix, written on every link for nothing).
        UniqueConstraint("figure_id", "source_url", "image_id", name="uq_figure_source_url_image"),
        #: An image's origins are read by image_id for every copy judged
        #: (app.publication.gallery_origins; migration 0009).
        Index("ix_figure_galleries_image_id", "image_id"),
    )


class PublicObject(Base):
    """The content-addressed registry the public origin answers from:
    ``GET /d/<sha256>`` serves a row of this table and nothing else.

    ONLY our own work products are registered here -- a clean (sanitized)
    derivative, a matted fallback, or a MASK-1 mask. An original's bytes are
    never registered (``mask_seed.register_public_object`` refuses an
    ``images.sha256``). The one overlap: an original whose bytes ARE one of
    our objects -- a clean copy captured again, before or after it was
    minted, or a mask or cut-out captured after it was registered (before,
    the registration refuses those bytes) -- is linked behind the object by
    those bytes: a clean copy is judged with it, a mask or cut-out is served
    only while it is live (app.publication).
    """

    __tablename__ = "public_objects"

    sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    mime: Mapped[str] = mapped_column(String(100), nullable=False)
    bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    #: The version whose bytes these are (derivatives); NULL for masks, which
    #: point back at their clean image from image_masks. Indexed: the copy
    #: lookups read by it (migration 0008).
    image_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("image_versions.id", ondelete="CASCADE"), index=True
    )
    #: A clean copy's PIXEL DIGEST (``mask_seed.pixel_digest``) of the
    #: original it was minted from: a capture with those pixels, whatever its
    #: bytes, is linked behind it. Set on ``sanitized`` objects and only on
    #: them; one clean copy minted per digest.
    pixel_sha256: Mapped[str | None] = mapped_column(String(64), unique=True)
    #: The pixel digest of the clean copy's OWN bytes, decoded: the same as
    #: ``pixel_sha256`` for a lossless (PNG) copy, another for a JPEG copy,
    #: whose decoded pixels are not its original's. A capture of the copy
    #: itself -- its bytes, or its pixels under other bytes -- has it, and is
    #: linked behind it. Set on ``sanitized`` objects and only on them.
    own_pixel_sha256: Mapped[str | None] = mapped_column(String(64), index=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )

    __table_args__ = (
        CheckConstraint("kind in ('sanitized','matted','mask')", name="ck_public_object_kind"),
        CheckConstraint(
            "(kind = 'sanitized') = (pixel_sha256 IS NOT NULL)", name="ck_public_object_pixels"
        ),
        CheckConstraint(
            "(kind = 'sanitized') = (own_pixel_sha256 IS NOT NULL)",
            name="ck_public_object_own_pixels",
        ),
    )


class PublicObjectImage(Base):
    """Every image a clean public object is the clean copy of: its own
    image, and every other capture of the same picture. For a mask or a
    cut-out: a capture of its very bytes.

    A capture belongs to a picture by its pixels (the copy's
    ``pixel_sha256``), by the copy's own decoded pixels
    (``own_pixel_sha256``: our JPEG copy captured again, re-saved or with
    metadata added) or by the copy's very bytes. ``mask_seed.link_capture``
    links every capture of a picture behind every clean copy of it, in
    whichever order they arrive and whichever route captured them (the seed,
    the gallery ingest), so each copy, and any mask made from it, is judged
    over all of them (app.publication).
    """

    __tablename__ = "public_object_images"

    sha256: Mapped[str] = mapped_column(
        ForeignKey("public_objects.sha256", ondelete="CASCADE"), primary_key=True
    )
    #: Indexed on its own: the primary key leads on sha256, and the copy
    #: lookups read by image_id (migration 0008).
    image_id: Mapped[int] = mapped_column(
        ForeignKey("images.id", ondelete="CASCADE"), primary_key=True, index=True
    )


class MaskStoreRevocation(Base):
    """A source whose masks are revoked (MASK-G), persisted by
    ``masks revoke-store``. With MASK_STORE_REVOKED it wins over any grant:
    no mask of an image with an origin of that source is made or served
    (app.workers.mask_policy, app.publication)."""

    __tablename__ = "mask_store_revocations"

    #: The source, lower-cased and stripped (``mask_policy.source_key``).
    source: Mapped[str] = mapped_column(String(50), primary_key=True)
    revoked_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )


class MaskBatch(Base):
    """One applied run of the MASK-1 batch job (dry runs are never stored).
    ``cursor_sha256`` is the last clean image settled, so a killed run
    resumes after it; ``counts`` accumulate across resumes; ``source`` is the
    scope a resume keeps."""

    __tablename__ = "mask_batches"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    pipeline_version: Mapped[str] = mapped_column(String(32), nullable=False)
    backend: Mapped[str] = mapped_column(String(32), nullable=False)
    dry_run: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    cursor_sha256: Mapped[str | None] = mapped_column(String(64))
    item_limit: Mapped[int | None] = mapped_column(Integer)
    #: The one source the batch is limited to (``run --source``, as
    #: ``mask_policy.source_key``); NULL for every source.
    source: Mapped[str | None] = mapped_column(String(50))
    counts: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    started_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))

    __table_args__ = (CheckConstraint("status in ('running','done')", name="ck_mask_batch_status"),)


class ImageMask(Base):
    """MASK-1's answer for one clean image at one mask pipeline version --
    the idempotency key of the batch job. ``ok`` rows carry a mask that is
    registered in public_objects; ``held`` rows keep their mask privately
    for review; ``empty``/``ineligible``/``failed`` rows carry no mask; a
    ``withdrawn`` row's mask stays registered but is not served (its image
    was deleted or is no longer eligible; ``reevaluate_masks``).

    Grounding is measured on the mask's alpha (contract ProductImage:
    bottom_margin_frac, contact_band) plus the CONTRACT-1 follow-up fields
    (top margin, opaque box as half-open fractions). The appearance is kept
    twice: ``masked_*`` with the mask applied, ``plain_*`` without it, so a
    caller denied the mask (``no_mask``) is described without it.
    """

    __tablename__ = "image_masks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    source_sha256: Mapped[str] = mapped_column(
        ForeignKey("public_objects.sha256", ondelete="CASCADE"), nullable=False
    )
    pipeline_version: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(64))
    origin_class: Mapped[str | None] = mapped_column(String(32))
    backend: Mapped[str | None] = mapped_column(String(32))
    batch_id: Mapped[int | None] = mapped_column(ForeignKey("mask_batches.id", ondelete="SET NULL"))
    width: Mapped[int | None] = mapped_column(Integer)
    height: Mapped[int | None] = mapped_column(Integer)
    mask_sha256: Mapped[str | None] = mapped_column(String(64))
    mask_storage_key: Mapped[str | None] = mapped_column(String(512))
    bottom_margin_frac: Mapped[float | None] = mapped_column(Float)
    top_margin_frac: Mapped[float | None] = mapped_column(Float)
    box_top_frac: Mapped[float | None] = mapped_column(Float)
    box_bottom_frac: Mapped[float | None] = mapped_column(Float)
    box_left_frac: Mapped[float | None] = mapped_column(Float)
    box_right_frac: Mapped[float | None] = mapped_column(Float)
    contact_band_center_x_frac: Mapped[float | None] = mapped_column(Float)
    contact_band_width_frac: Mapped[float | None] = mapped_column(Float)
    masked_thumbhash: Mapped[str | None] = mapped_column(String(64))
    masked_dominant_color: Mapped[str | None] = mapped_column(String(7))
    plain_thumbhash: Mapped[str | None] = mapped_column(String(64))
    plain_dominant_color: Mapped[str | None] = mapped_column(String(7))
    #: Grounding on the clean copy's OWN alpha, when it has one (rare: a
    #: transparent PNG source); the AlphaGrounding fields by name.
    own_alpha_grounding: Mapped[dict[str, float] | None] = mapped_column(JSON)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("source_sha256", "pipeline_version", name="uq_image_mask_source_version"),
        CheckConstraint(
            "status in ('ok','held','empty','ineligible','failed','withdrawn')",
            name="ck_image_mask_status",
        ),
        Index("ix_image_masks_mask_sha256", "mask_sha256"),
    )


class PublicTier(Base):
    """IMGREND: a display-sized rendition (a "tier") of a clean copy or of a
    mask, served at ``/d/<its own sha256>`` exactly while its parent is
    (app.publication.tier_servable). Its identity is the contract's
    (media.v1 ReportTiers): the parent's bytes, the minting pipeline's
    version and the long edge -- the FIRST tier registered for one is kept.

    A table of its own, never a kind of ``public_objects``: the WSL mask
    batch runs pinned code against that table, and the origin reads it on
    every request. ``sha256`` is NOT unique: two parents whose pictures
    scale down to the same bytes each own a row naming them (one address,
    one stored object), and the tier is served while either parent is.
    """

    __tablename__ = "public_tiers"

    parent_sha256: Mapped[str] = mapped_column(
        ForeignKey("public_objects.sha256", ondelete="CASCADE"), primary_key=True
    )
    pipeline_version: Mapped[str] = mapped_column(String(32), primary_key=True)
    long_edge_px: Mapped[int] = mapped_column(Integer, primary_key=True)
    #: The tier's own bytes: its address. Indexed: the origin finds it by this.
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    #: The parent's kind when the tier was registered: a mask's tiers are masks.
    parent_kind: Mapped[str] = mapped_column(String(16), nullable=False)
    mime: Mapped[str] = mapped_column(String(100), nullable=False)
    bytes: Mapped[int] = mapped_column(BigInteger, nullable=False)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )

    __table_args__ = (
        CheckConstraint("parent_kind in ('sanitized','mask')", name="ck_public_tier_parent_kind"),
        CheckConstraint("mime = 'image/webp'", name="ck_public_tier_mime"),
        CheckConstraint("bytes > 0", name="ck_public_tier_bytes"),
        #: The contract's shape: the long edge is 1 to 4,096 px and IS the
        #: longer side (the other at least one pixel).
        CheckConstraint(
            "long_edge_px between 1 and 4096"
            " and width between 1 and long_edge_px and height between 1 and long_edge_px"
            " and (width = long_edge_px or height = long_edge_px)",
            name="ck_public_tier_edge",
        ),
        Index("ix_public_tiers_sha256", "sha256"),
    )


class TierParent(Base):
    """IMGREND: the minting ledger, one row per parent and pipeline version.
    ``done`` rows have every rung up to ``max_edge_px`` registered (a phase
    that minted only the small rungs says so, and a later phase goes on from
    there); a ``refused`` parent (its own fault: ``reason`` is the stable
    code) is not read again every sweep and is listed
    (app.workers.tiers.refused_parents); a ``failed`` one is tried again."""

    __tablename__ = "tier_parents"

    parent_sha256: Mapped[str] = mapped_column(
        ForeignKey("public_objects.sha256", ondelete="CASCADE"), primary_key=True
    )
    pipeline_version: Mapped[str] = mapped_column(String(32), primary_key=True)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(64))
    #: Every rung of the parent's ladder up to this edge is registered (0: none).
    max_edge_px: Mapped[int] = mapped_column(Integer, nullable=False)
    attempts: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )

    __table_args__ = (
        CheckConstraint("state in ('done','refused','failed')", name="ck_tier_parent_state"),
        #: The refused (and failed) parents of a version, paged by sha.
        Index("ix_tier_parents_state", "pipeline_version", "state", "parent_sha256"),
    )


class SpineReportRun(Base):
    """One run of the media.v1 replay (``python -m app.cli.mask_report``),
    the ledger that makes it resumable. ``cursor_sha256`` is the last
    original of the last batch that finished; a rerun resumes after it.
    ``resume_not_before`` is set before every lease and cleared when its
    batch finishes: a run that stopped mid-batch may still hold that batch's
    depictions on the spine, so its rerun waits for the hold to lapse rather
    than lease nothing and move on. Dry runs are never stored."""

    __tablename__ = "spine_report_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    cursor_sha256: Mapped[str | None] = mapped_column(String(64))
    resume_not_before: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    batch_size: Mapped[int] = mapped_column(Integer, nullable=False)
    counts: Mapped[dict[str, int]] = mapped_column(JSON, nullable=False, default=dict)
    started_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    finished_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    #: MMREPORT-DELTA: the rolling 1/14 shard whose acked masks this run sends
    #: again (0-13); NULL = a ``--full`` run, or a row an older image wrote
    full_shard: Mapped[int | None] = mapped_column(SmallInteger)

    __table_args__ = (
        CheckConstraint(
            "status in ('running','done','abandoned')", name="ck_spine_report_run_status"
        ),
    )


class SpineMaskWithdrawal(Base):
    """A mask withdrawal the replay has sent to the spine (recorded BEFORE
    the call, so a crash can only over-record). When the mask's bytes are
    published again in media-manager, the replay sends the spine a restore
    and deletes the row: WithdrawMask carries a state, and this is how a
    replay knows the spine may hold the old one."""

    __tablename__ = "spine_mask_withdrawals"

    mask_sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    reason: Mapped[str] = mapped_column(String(64), nullable=False)
    withdrawn_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    sent_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )


class SpineMaskAck(Base):
    """MMREPORT-DELTA: a mask the spine ACKED (an OK ReportMask), keyed as the
    spine keys its mask rows: (clean copy, pipeline_version). Written only
    AFTER the ack, so a failed, refused, orphaned or killed send leaves no
    row and the next run sends it again. The replay skips a mask whose row
    holds the same bytes, outside its rolling shard."""

    __tablename__ = "spine_mask_acks"

    source_sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    pipeline_version: Mapped[str] = mapped_column(String(32), primary_key=True)
    mask_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    acked_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    run_id: Mapped[int | None] = mapped_column(Integer)


class DisplayOriginal(Base):
    """SHOW1: one captured original the display-copy lane owes a clean copy
    (app.workers.display_copy), queued from the spine's lease
    (app.spine.display_feed) by the sha its raw-store object hashes to.

    ``pending`` -> the seeder claims it (``claimed_until``, ``attempts``
    counted and committed BEFORE its bytes are decoded, so a pod killed in
    the decode leaves a trace) and settles it ``seeded`` (the copy and its
    appearance recorded here for the reporter), ``failed`` (the image's own
    fault: ``reason``), ``held`` (seeding would take a published mask
    offline: ``reason``) or ``stuck`` (the lane gave up for a reason that is
    not the image's: ``reason``). Only ``seeded`` and ``failed`` are ever
    reported to the spine. A new depiction of a ``seeded`` original puts it
    back to ``pending``, so its gallery link is written too."""

    __tablename__ = "display_originals"

    origin_sha256: Mapped[str] = mapped_column(String(64), primary_key=True)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False)
    codec: Mapped[str] = mapped_column(String(32), nullable=False)
    #: The newest first_seen_at among its depictions: the seeder's order.
    first_seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    #: Claims that have not settled (an outage gives its attempt back).
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    claimed_until: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    claimed_by: Mapped[str | None] = mapped_column(String(128))
    reason: Mapped[str | None] = mapped_column(String(256))
    #: Seed even when that would take a published mask offline (an operator's
    #: ``display_copy requeue --force``).
    force_seed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=false()
    )
    copy_sha256: Mapped[str | None] = mapped_column(String(64))
    copy_mime: Mapped[str | None] = mapped_column(String(100))
    copy_width: Mapped[int | None] = mapped_column(Integer)
    copy_height: Mapped[int | None] = mapped_column(Integer)
    copy_generated_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    thumbhash: Mapped[str | None] = mapped_column(String(64))
    dominant_color: Mapped[str | None] = mapped_column(String(7))
    own_grounding: Mapped[dict[str, float] | None] = mapped_column(JSON)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )
    updated_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )

    __table_args__ = (
        CheckConstraint(
            "state in ('pending','seeded','failed','held','stuck')",
            name="ck_display_original_state",
        ),
        Index("ix_display_originals_state_seen", "state", "first_seen_at"),
    )


class DisplayDepiction(Base):
    """SHOW1: one spine depiction (product_image) of a queued original, as
    the lease handed it out: what its gallery link records (product, URL,
    site, class) and whether the reporter has told the spine
    (``reported_at``, ``outcome``: derived | failed | refused | no_copy)."""

    __tablename__ = "display_depictions"

    product_image_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    origin_sha256: Mapped[str] = mapped_column(
        ForeignKey("display_originals.origin_sha256", ondelete="CASCADE"), nullable=False
    )
    product_id: Mapped[str] = mapped_column(String(36), nullable=False)
    origin_url: Mapped[str] = mapped_column(String(2048), nullable=False)
    source_site: Mapped[str] = mapped_column(String(50), nullable=False)
    source_class: Mapped[str | None] = mapped_column(String(32))
    first_seen_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    #: When the seed wrote its gallery link; NULL until then.
    linked_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    reported_at: Mapped[dt.datetime | None] = mapped_column(DateTime(timezone=True))
    outcome: Mapped[str | None] = mapped_column(String(16))
    note: Mapped[str | None] = mapped_column(String(256))
    enqueued_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC), nullable=False
    )

    __table_args__ = (
        Index("ix_display_depictions_origin", "origin_sha256"),
        Index("ix_display_depictions_reported_at", "reported_at"),
    )


class DisplayFeedWalk(Base):
    """SHOW1: where the feed's WALK of the spine's queue goes on (media.v1
    0.12.0 LeaseCursor), one row per lease order (``newest`` | ``oldest``).

    The place is the last row a lease handed the walk, its first_seen_at and
    product_image_id kept VERBATIM as the spine sent them (the contract
    refuses any other spelling of the instant). A run looks at the newest end
    first, the place moving with it through new rows, then goes on from where
    the place stood when the run began (app.spine.display_feed), so rows it
    will never report no longer stand between it and older ones. The row goes
    when a walk reaches the end of the queue: the next run starts a new walk
    at the order's end. Deleting it by hand does the same."""

    __tablename__ = "display_feed_walks"

    lease_order: Mapped[str] = mapped_column(String(16), primary_key=True)
    after_first_seen_at: Mapped[str] = mapped_column(String(27), nullable=False)
    after_product_image_id: Mapped[str] = mapped_column(String(36), nullable=False)
    #: When this walk began at the order's end: its age is the feed's lag over the whole queue.
    started_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[dt.datetime] = mapped_column(DateTime(timezone=True), nullable=False)


# Useful indexes. image_versions is read by image_id through uq_image_version_no
# (image_id, version_no): no statement filters visibility with image_id, so an
# (image_id, visibility) index was its prefix (MEDIADB, migration 0010).
Index("ix_album_title_trgm", Album.title)
Index("ix_album_desc_trgm", Album.description)
