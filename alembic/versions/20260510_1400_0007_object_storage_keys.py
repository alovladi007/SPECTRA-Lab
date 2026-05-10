"""Object storage pointers — Session 6.1

Revision ID: 20260510_1400_0007
Revises: 20260509_2200_0006
Create Date: 2026-05-10 14:00:00.000000

Adds ``report_s3_key`` and ``telemetry_s3_key`` columns to the three run
tables — cvd_runs, diffusion_runs, oxidation_runs — so callers can move
bulk telemetry blobs and exported reports out of Postgres and into the
object store, while retaining a stable DB-side reference for them.

Both columns are nullable because:
  1. existing rows have no associated S3 object,
  2. runs that never trigger an export simply never get the column set.

VARCHAR(512) is chosen to comfortably hold S3-style keys with run UUID
+ filename: e.g. ``exports/cvd/0000-...-aaaa/telemetry.csv``. Postgres
treats this no differently from TEXT but it caps at the model layer.
"""

from alembic import op
import sqlalchemy as sa


revision = "20260510_1400_0007"
down_revision = "20260509_2200_0006"
branch_labels = None
depends_on = None


_RUN_TABLES = ("cvd_runs", "diffusion_runs", "oxidation_runs")
_NEW_COLUMNS = ("report_s3_key", "telemetry_s3_key")


def upgrade() -> None:
    for table in _RUN_TABLES:
        for column in _NEW_COLUMNS:
            op.add_column(
                table,
                sa.Column(column, sa.String(length=512), nullable=True),
            )


def downgrade() -> None:
    # Drop in reverse order for symmetry. No data to preserve — these
    # are pure pointers and the underlying objects are still in the
    # store.
    for table in reversed(_RUN_TABLES):
        for column in reversed(_NEW_COLUMNS):
            op.drop_column(table, column)
