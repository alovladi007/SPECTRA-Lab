"""CVD advanced metrics — stress + adhesion enums

Revision ID: 20251114_1800_0003
Revises: 20251109_1500_0002
Create Date: 2025-11-14 18:00:00.000000

Drift fix (Session 3.1, 2026-05-02):
    The original 0003 tried to add ~30 columns to cvd_process_modes,
    cvd_recipes, and cvd_results — but none of those tables exist
    yet at this point in the chain. They are created by 0004
    (cvd_diffusion_oxidation_tables). Same root cause as the
    spc_series drift in 0002: the migration was authored against a
    DB whose schema was already out ahead of the migration history,
    courtesy of the now-removed Base.metadata.create_all() startup
    hook.

    0004 already includes every column 0003 was trying to add inside
    its create_table for cvd_process_modes / cvd_recipes / cvd_results,
    so the fix is straightforward: 0003's role narrows to just
    creating the two ENUMs that 0004 uses inline (stress_type_enum
    and adhesion_class_enum). 0004 creates all its other enums itself
    with `create_type=True`, but it expects these two to already
    exist when its create_table runs.

    Verified by inspection: see SCHEMA_AUDIT.md (Session 3.3) for the
    full per-column reconciliation of 0003-vs-0004; every column the
    old 0003 add_column'd is in 0004's create_table at the same type.

    No data loss: the columns themselves still arrive on the same DB
    in the same chain — they're just declared by 0004's create_table
    instead of by add_column on a non-existent table.
"""
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '20251114_1800_0003'
down_revision = '20251109_1500_0002'
branch_labels = None
depends_on = None


def upgrade():
    """Create the two ENUM types that 0004's cvd_recipes / cvd_results
    create_table calls reference inline (sa.Enum(..., name='X'))."""

    adhesion_class_enum = postgresql.ENUM(
        'POOR', 'MARGINAL', 'GOOD', 'EXCELLENT',
        name='adhesion_class_enum',
        create_type=True,
    )
    adhesion_class_enum.create(op.get_bind(), checkfirst=True)

    stress_type_enum = postgresql.ENUM(
        'TENSILE', 'COMPRESSIVE', 'MIXED', 'NEUTRAL',
        name='stress_type_enum',
        create_type=True,
    )
    stress_type_enum.create(op.get_bind(), checkfirst=True)


def downgrade():
    """Drop the two ENUM types. CASCADE is required because 0004's
    cvd_recipes / cvd_results columns depend on them; in practice
    this downgrade only runs after 0004 has already been downgraded
    (which drops the tables), so the CASCADE is defensive."""

    op.execute('DROP TYPE IF EXISTS stress_type_enum CASCADE')
    op.execute('DROP TYPE IF EXISTS adhesion_class_enum CASCADE')
