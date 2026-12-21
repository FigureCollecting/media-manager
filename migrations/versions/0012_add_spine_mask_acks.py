"""MMREPORT-DELTA: the masks the spine acked (spine_mask_acks), so the replay
sends only what it has no ack for, plus each run's rolling shard
(spine_report_runs.full_shard).

A NEW TABLE AND A NULLABLE COLUMN, NOTHING ELSE. No row is written and no
existing column changes, so the image before this one runs unchanged on the
migrated schema (it never names either); rolling the image back needs no
downgrade. ADD COLUMN with no default is a catalog-only change in Postgres:
it takes ACCESS EXCLUSIVE on spine_report_runs for an instant and waits for
an open transaction on it (a running mm-report Job commits per batch), under
the migrate Job's lock_timeout. Apply it between runs.

Revision ID: 0012_add_spine_mask_acks
Revises: 0011_add_public_tiers
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0012_add_spine_mask_acks"
down_revision = "0011_add_public_tiers"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "spine_mask_acks",
        sa.Column("source_sha256", sa.String(64), primary_key=True),
        sa.Column("pipeline_version", sa.String(32), primary_key=True),
        sa.Column("mask_sha256", sa.String(64), nullable=False),
        sa.Column("acked_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("run_id", sa.Integer, nullable=True),
    )
    op.add_column("spine_report_runs", sa.Column("full_shard", sa.SmallInteger, nullable=True))


def downgrade() -> None:
    op.drop_column("spine_report_runs", "full_shard")
    op.drop_table("spine_mask_acks")
