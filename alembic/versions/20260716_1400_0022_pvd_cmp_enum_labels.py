"""union the pvd/cmp enum labels their shared PG types are missing (Phase 6.3)

The PVD and CMP modules each declare Python enums named ToolType and
RunStatus; on Postgres both map to the SAME type names (tooltype,
runstatus), and whichever module's migration ran first won the labels:

- tooltype carries only CMP's labels (POLISHER, CLEANER,
  POLISHER_CLEANER_CLUSTER) — inserting ANY PVD tool raised
  InvalidTextRepresentation, so PVD tool registration never worked.
- runstatus carries PVD's labels (COMPLETED, ABORTED, HOLD, RUNNING) —
  CMP's IN_PROGRESS status was uninsertable.

Additive label union fixes both without touching stored data. Labels are
the enum member NAMES (uppercase) matching how SQLAlchemy persists these
columns platform-wide for the module tables.

Revision ID: 20260716_1400_0022
Revises: 20260716_1200_0021
Create Date: 2026-07-16
"""

from typing import Sequence, Union

from alembic import op

revision: str = "20260716_1400_0022"
down_revision: Union[str, Sequence[str], None] = "20260716_1200_0021"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

PVD_TOOL_TYPES = (
    "SPUTTER_CLUSTER",
    "EBEAM_EVAPORATION",
    "ION_BEAM",
    "MAGNETRON_SPUTTER",
    "REACTIVE_SPUTTER",
)
CMP_RUN_STATUSES = ("IN_PROGRESS",)


def _is_postgres() -> bool:
    return op.get_bind().dialect.name == "postgresql"


def upgrade() -> None:
    if not _is_postgres():
        return  # SQLite stores enums as VARCHAR — nothing to union
    for label in PVD_TOOL_TYPES:
        op.execute(f"ALTER TYPE tooltype ADD VALUE IF NOT EXISTS '{label}'")
    for label in CMP_RUN_STATUSES:
        op.execute(f"ALTER TYPE runstatus ADD VALUE IF NOT EXISTS '{label}'")


def downgrade() -> None:
    # Postgres cannot drop enum labels; the extra labels are harmless.
    pass
