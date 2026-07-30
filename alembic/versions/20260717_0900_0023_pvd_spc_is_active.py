"""pvd_spc_configs.is_active — the column the services layer always used

Audit finding: services/analysis/app/modules/pvd/services.py reads/writes
PVDSPCConfig.is_active in eight places (create, dedupe-reactivate, list
filtering, deactivate) but the column never existed on the model or in the
schema — every PVD SPC-config endpoint 500'd on first touch.

Revision ID: 20260717_0900_0023
Revises: 20260716_1400_0022
Create Date: 2026-07-17
"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "20260717_0900_0023"
down_revision: Union[str, Sequence[str], None] = "20260716_1400_0022"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "pvd_spc_configs",
        sa.Column("is_active", sa.Boolean(), nullable=False, server_default=sa.true()),
    )


def downgrade() -> None:
    op.drop_column("pvd_spc_configs", "is_active")
