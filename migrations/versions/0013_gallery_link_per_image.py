"""A gallery link is unique per product, URL and IMAGE: every image keeps its
own link, also when several were captured at one URL
(app.workers.mask_seed.link_state).

Two steps. The new key's index is built CONCURRENTLY, as 0008 builds (no lock
timeout: it waits for open transactions, and queues no read or write while it
does; one a cut-short build left INVALID is dropped and built again). Then
ONE ALTER takes the index as the new constraint and drops the old one: an
ACCESS EXCLUSIVE lock for a catalog change, no scan, under a lock timeout of
its own (SWAP_LOCK_TIMEOUT). Behind a longer transaction it fails: the old
key and the old version stand, the new index is left built and valid, and a
re-run goes on from it. The new key leads on (figure_id, source_url), so
every reader of the old one keeps its index.

ORDER. This migration first: the code before it runs on either key. Then the
new code in EVERY seeder before any writes a second image's link for one URL:
the old seed reads that link as at most one row.

THE DOWNGRADE REFUSES while two links share a product and a URL: the old key
cannot hold them, and dropping one would lose an origin. It says how many.

Revision ID: 0013_gallery_link_per_image
Revises: 0012_add_spine_mask_acks
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0013_gallery_link_per_image"
down_revision = "0012_add_spine_mask_acks"
branch_labels = None
depends_on = None

TABLE = "figure_galleries"
OLD, OLD_COLUMNS = "uq_figure_source_url", ["figure_id", "source_url"]
NEW, NEW_COLUMNS = "uq_figure_source_url_image", ["figure_id", "source_url", "image_id"]
#: While the swap waits for its lock, every read and write of the table queues behind it.
SWAP_LOCK_TIMEOUT = "3s"


def _asked(query: str, **values: str) -> bool:
    if op.get_context().as_sql:  # `alembic upgrade --sql`: no database to ask
        return False
    return bool(op.get_bind().execute(sa.text(query), values).scalar())


def _swap(new: str, columns: list[str], old: str) -> None:
    """``new`` on ``columns`` in place of ``old``; outside a transaction."""
    if _asked(
        "SELECT count(*) FROM pg_constraint"
        " WHERE conname = :name AND conrelid = to_regclass(:table)",
        name=new,
        table=TABLE,
    ):
        return  # swapped by a run that ended before its version was written
    op.execute("SET lock_timeout = 0")
    op.execute("SET statement_timeout = 0")
    if _asked(
        "SELECT NOT indisvalid FROM pg_index WHERE indexrelid = to_regclass(:name)", name=new
    ):
        op.drop_index(new, table_name=TABLE, postgresql_concurrently=True)
    op.create_index(
        new, TABLE, columns, unique=True, postgresql_concurrently=True, if_not_exists=True
    )
    op.execute("RESET statement_timeout")
    op.execute(f"SET lock_timeout = '{SWAP_LOCK_TIMEOUT}'")
    op.execute(
        f"ALTER TABLE {TABLE} ADD CONSTRAINT {new} UNIQUE USING INDEX {new}, DROP CONSTRAINT {old}"
    )
    op.execute("RESET lock_timeout")


def upgrade() -> None:
    with op.get_context().autocommit_block():
        _swap(NEW, NEW_COLUMNS, OLD)


def downgrade() -> None:
    with op.get_context().autocommit_block():
        if _asked(f"SELECT EXISTS (SELECT 1 FROM {TABLE} GROUP BY {', '.join(OLD_COLUMNS)}"
                  " HAVING count(*) > 1)"):  # fmt: skip
            extra = op.get_bind().execute(
                sa.text(
                    f"SELECT coalesce(sum(n - 1), 0) FROM (SELECT count(*) AS n FROM {TABLE}"
                    f" GROUP BY {', '.join(OLD_COLUMNS)} HAVING count(*) > 1) d"
                )
            )
            raise RuntimeError(
                f"{extra.scalar()} gallery links share a figure_id and source_url with another"
                " image's: the old key cannot hold them. Nothing was changed."
            )
        _swap(OLD, OLD_COLUMNS, NEW)
