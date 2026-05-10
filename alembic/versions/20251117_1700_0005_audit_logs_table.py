"""Add audit_logs table for request logging and user action tracking

Revision ID: 20251117_1700_0005
Revises: 20251117_1600_0004
Create Date: 2025-11-17 17:00:00.000000

"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = '20251117_1700_0005'
down_revision = '20251117_1600_0004'
branch_labels = None
depends_on = None


def upgrade():
    """Add audit_logs table"""

    op.create_table(
        'audit_logs',
        sa.Column('id', postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column('organization_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('organizations.id', ondelete='CASCADE'), nullable=True, index=True),
        sa.Column('user_id', postgresql.UUID(as_uuid=True), sa.ForeignKey('users.id', ondelete='SET NULL'), nullable=True, index=True),

        # Action details
        sa.Column('action', sa.String(255), nullable=False, index=True),
        sa.Column('resource_type', sa.String(100), nullable=True, index=True),
        sa.Column('resource_id', postgresql.UUID(as_uuid=True), nullable=True, index=True),

        # HTTP request details
        sa.Column('method', sa.String(10), nullable=True),
        sa.Column('path', sa.String(500), nullable=True),
        sa.Column('query_params', postgresql.JSONB, nullable=True),
        sa.Column('request_body', sa.Text, nullable=True),
        sa.Column('response_body', sa.Text, nullable=True),

        # Response details
        sa.Column('status_code', sa.Integer, nullable=True, index=True),
        sa.Column('duration_ms', sa.Float, nullable=True),
        sa.Column('error_message', sa.Text, nullable=True),

        # User context
        sa.Column('ip_address', sa.String(50), nullable=True),
        sa.Column('user_agent', sa.String(500), nullable=True),
        sa.Column('headers', postgresql.JSONB, nullable=True),

        # Additional metadata
        sa.Column('details', postgresql.JSONB, nullable=True),
        sa.Column('timestamp', sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now(), index=True),

        # Standard timestamps
        sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column('updated_at', sa.DateTime(timezone=True), onupdate=sa.func.now()),
    )

    # Composite indexes for common query patterns. Single-column indexes
    # on action / organization_id / user_id / resource_type / resource_id /
    # status_code / timestamp are already auto-created by `index=True` on
    # each column declaration above; declaring `ix_audit_logs_action` a
    # second time here causes `relation already exists` (Session 3.1 fix).
    op.create_index('ix_audit_logs_org_timestamp', 'audit_logs', ['organization_id', 'timestamp'])
    op.create_index('ix_audit_logs_user_timestamp', 'audit_logs', ['user_id', 'timestamp'])
    op.create_index('ix_audit_logs_resource', 'audit_logs', ['resource_type', 'resource_id'])
    op.create_index('ix_audit_logs_status_timestamp', 'audit_logs', ['status_code', 'timestamp'])

    # Create partial index for errors only (saves space)
    op.execute(
        "CREATE INDEX ix_audit_logs_errors ON audit_logs (status_code, timestamp) "
        "WHERE status_code >= 400"
    )


def downgrade():
    """Remove audit_logs table"""

    op.drop_index('ix_audit_logs_errors', 'audit_logs')
    op.drop_index('ix_audit_logs_status_timestamp', 'audit_logs')
    op.drop_index('ix_audit_logs_resource', 'audit_logs')
    op.drop_index('ix_audit_logs_user_timestamp', 'audit_logs')
    op.drop_index('ix_audit_logs_org_timestamp', 'audit_logs')
    op.drop_table('audit_logs')
