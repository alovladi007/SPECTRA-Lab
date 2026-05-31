"""Phase 1a: reconcile shared-model tables with the ORM models

Revision ID: 20260531_1200_0014
Revises: 20260516_0900_0013
Create Date: 2026-05-31 12:00:00.000000

The shared ORM models in services/shared/db/models.py were redesigned
(columns renamed/added/removed) but the migration chain never followed,
so a fresh `alembic upgrade head` produced a schema missing 73 model
columns and carrying 78 orphaned ones across 22 tables. Every ORM query
on these tables (get_current_user's users SELECT, the LIMS routers, the
demo seed) therefore failed. This migration makes the schema match the
models exactly for those tables.

Scope is EXPLICIT and table-named — only the drifted shared tables are
touched. Per-service tables (cvd_*, equipment*, iv_sweeps, stdf_*) are
never referenced. Pre-production: the redesigned columns carry no data
worth preserving (drop/add renames), so orphaned columns are dropped
CASCADE and new columns added fresh. NOT NULL columns get a temporary
server_default so the ADD succeeds, then the default is dropped to match
the model; NOT NULL FK columns are added directly (their tables are
empty at migration time).
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20260531_1200_0014"
down_revision = "20260516_0900_0013"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        # SQLite test fixtures build the schema via Base.metadata.create_all,
        # which already matches the models — nothing to reconcile.
        return

    # ---- api_keys ----
    op.execute('ALTER TABLE api_keys DROP COLUMN IF EXISTS "is_active" CASCADE')
    op.execute('ALTER TABLE api_keys DROP COLUMN IF EXISTS "last_used" CASCADE')
    op.execute('ALTER TABLE api_keys DROP COLUMN IF EXISTS "name" CASCADE')
    op.add_column("api_keys", sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True))

    # ---- attachments ----
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "filename" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "mime_type" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "sha256_hash" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "storage_path" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "uploaded_by" CASCADE')
    op.add_column(
        "attachments",
        sa.Column("checksum", sa.String(length=255), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("attachments", "checksum", server_default=None)
    op.add_column(
        "attachments",
        sa.Column(
            "content_type", sa.String(length=255), nullable=False, server_default=sa.text("''")
        ),
    )
    op.alter_column("attachments", "content_type", server_default=None)
    op.add_column(
        "attachments", sa.Column("entity_id", postgresql.UUID(as_uuid=True), nullable=False)
    )
    op.add_column(
        "attachments",
        sa.Column(
            "entity_type", sa.String(length=100), nullable=False, server_default=sa.text("''")
        ),
    )
    op.alter_column("attachments", "entity_type", server_default=None)
    op.add_column(
        "attachments", sa.Column("uri", sa.Text(), nullable=False, server_default=sa.text("''"))
    )
    op.alter_column("attachments", "uri", server_default=None)

    # ---- calibrations ----
    op.execute('ALTER TABLE calibrations DROP COLUMN IF EXISTS "attachment_id" CASCADE')
    op.execute('ALTER TABLE calibrations DROP COLUMN IF EXISTS "standards_used" CASCADE')
    op.execute('ALTER TABLE calibrations DROP COLUMN IF EXISTS "uncertainty" CASCADE')
    op.add_column("calibrations", sa.Column("file_uri", sa.Text(), nullable=True))
    op.add_column(
        "calibrations",
        sa.Column(
            "results",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )

    # ---- custody_events ----
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "event_type" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "from_location" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "from_user_id" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "notes" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "to_location" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "to_user_id" CASCADE')
    op.add_column("custody_events", sa.Column("from_user", sa.String(length=255), nullable=True))
    op.add_column("custody_events", sa.Column("location", sa.String(length=255), nullable=True))
    op.add_column("custody_events", sa.Column("note", sa.Text(), nullable=True))
    op.add_column(
        "custody_events",
        sa.Column("to_user", sa.String(length=255), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("custody_events", "to_user", server_default=None)

    # ---- devices ----
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "design_id" CASCADE')
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "device_type" CASCADE')
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "die_x" CASCADE')
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "die_y" CASCADE')
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "dimensions" CASCADE')
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "properties" CASCADE')
    op.add_column(
        "devices",
        sa.Column(
            "coordinates",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column(
        "devices",
        sa.Column(
            "device_label", sa.String(length=255), nullable=False, server_default=sa.text("''")
        ),
    )
    op.alter_column("devices", "device_label", server_default=None)
    op.add_column(
        "devices",
        sa.Column(
            "extra_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )

    # ---- eln_entries ----
    op.execute('ALTER TABLE eln_entries DROP COLUMN IF EXISTS "is_signed" CASCADE')
    op.execute('ALTER TABLE eln_entries DROP COLUMN IF EXISTS "linked_runs" CASCADE')
    op.execute('ALTER TABLE eln_entries DROP COLUMN IF EXISTS "linked_samples" CASCADE')
    op.execute('ALTER TABLE eln_entries DROP COLUMN IF EXISTS "tags" CASCADE')
    op.add_column(
        "eln_entries",
        sa.Column(
            "linked_entities",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column(
        "eln_entries",
        sa.Column("signed", sa.Boolean(), nullable=False, server_default=sa.text("false")),
    )
    op.alter_column("eln_entries", "signed", server_default=None)
    op.add_column("eln_entries", sa.Column("signed_at", sa.DateTime(timezone=True), nullable=True))

    # ---- feature_sets ----
    op.execute('ALTER TABLE feature_sets DROP COLUMN IF EXISTS "feature_names" CASCADE')
    op.add_column(
        "feature_sets",
        sa.Column(
            "spec",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.alter_column("feature_sets", "spec", server_default=None)

    # ---- instruments ----
    op.execute('ALTER TABLE instruments DROP COLUMN IF EXISTS "capabilities" CASCADE')
    op.execute('ALTER TABLE instruments DROP COLUMN IF EXISTS "category" CASCADE')
    op.execute('ALTER TABLE instruments DROP COLUMN IF EXISTS "config" CASCADE')
    op.execute('ALTER TABLE instruments DROP COLUMN IF EXISTS "serial_number" CASCADE')
    op.add_column(
        "instruments",
        sa.Column(
            "extra_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column(
        "instruments",
        sa.Column("interface", sa.String(length=100), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("instruments", "interface", server_default=None)
    op.add_column("instruments", sa.Column("serial", sa.String(length=255), nullable=True))

    # ---- materials ----
    op.execute('ALTER TABLE materials DROP COLUMN IF EXISTS "composition" CASCADE')
    op.execute('ALTER TABLE materials DROP COLUMN IF EXISTS "material_type" CASCADE')
    op.execute('ALTER TABLE materials DROP COLUMN IF EXISTS "properties" CASCADE')
    op.execute('ALTER TABLE materials DROP COLUMN IF EXISTS "supplier" CASCADE')
    op.add_column(
        "materials",
        sa.Column(
            "extra_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column(
        "materials",
        sa.Column("type", sa.String(length=100), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("materials", "type", server_default=None)

    # ---- ml_models ----
    op.execute('ALTER TABLE ml_models DROP COLUMN IF EXISTS "artifact_path" CASCADE')
    op.execute('ALTER TABLE ml_models DROP COLUMN IF EXISTS "model_type" CASCADE')
    op.add_column(
        "ml_models",
        sa.Column("framework", sa.String(length=100), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("ml_models", "framework", server_default=None)
    op.add_column("ml_models", sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "ml_models", sa.Column("uri", sa.Text(), nullable=False, server_default=sa.text("''"))
    )
    op.alter_column("ml_models", "uri", server_default=None)

    # ---- organizations ----
    op.execute('ALTER TABLE organizations DROP COLUMN IF EXISTS "is_active" CASCADE')

    # ---- recipe_approvals ----
    op.execute('ALTER TABLE recipe_approvals DROP COLUMN IF EXISTS "approved_at" CASCADE')
    op.execute('ALTER TABLE recipe_approvals DROP COLUMN IF EXISTS "approver_role" CASCADE')
    op.execute('ALTER TABLE recipe_approvals DROP COLUMN IF EXISTS "comments" CASCADE')
    op.add_column("recipe_approvals", sa.Column("comment", sa.Text(), nullable=True))
    op.add_column("recipe_approvals", sa.Column("signature_blob_uri", sa.Text(), nullable=True))
    op.add_column(
        "recipe_approvals", sa.Column("signed_at", sa.DateTime(timezone=True), nullable=True)
    )

    # ---- recipes ----
    op.execute('ALTER TABLE recipes DROP COLUMN IF EXISTS "created_by" CASCADE')
    op.execute('ALTER TABLE recipes DROP COLUMN IF EXISTS "description" CASCADE')
    op.execute('ALTER TABLE recipes DROP COLUMN IF EXISTS "method" CASCADE')
    op.execute('ALTER TABLE recipes DROP COLUMN IF EXISTS "parameters" CASCADE')
    op.add_column("recipes", sa.Column("owner_id", postgresql.UUID(as_uuid=True), nullable=False))
    op.create_foreign_key("fk_recipes_owner_id_users", "recipes", "users", ["owner_id"], ["id"])
    op.add_column(
        "recipes",
        sa.Column(
            "params",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column("recipes", sa.Column("sop_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.create_foreign_key("fk_recipes_sop_id_sops", "recipes", "sops", ["sop_id"], ["id"])

    # ---- results ----
    op.execute('ALTER TABLE results DROP COLUMN IF EXISTS "data" CASCADE')
    op.execute('ALTER TABLE results DROP COLUMN IF EXISTS "file_path" CASCADE')
    op.add_column("results", sa.Column("arrays_uri", sa.Text(), nullable=True))
    op.add_column("results", sa.Column("artifacts_uri", sa.Text(), nullable=True))
    op.add_column("results", sa.Column("images_uri", sa.Text(), nullable=True))
    op.add_column("results", sa.Column("report_uri", sa.Text(), nullable=True))

    # ---- runs ----
    op.execute('ALTER TABLE runs DROP COLUMN IF EXISTS "error_message" CASCADE')
    op.execute('ALTER TABLE runs DROP COLUMN IF EXISTS "operator_id" CASCADE')
    op.execute('ALTER TABLE runs DROP COLUMN IF EXISTS "parameters" CASCADE')
    op.add_column("runs", sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=False))
    op.create_foreign_key("fk_runs_created_by_users", "runs", "users", ["created_by"], ["id"])
    op.add_column("runs", sa.Column("device_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.create_foreign_key("fk_runs_device_id_devices", "runs", "devices", ["device_id"], ["id"])
    op.add_column("runs", sa.Column("log_uri", sa.Text(), nullable=True))
    op.add_column("runs", sa.Column("wafer_id", postgresql.UUID(as_uuid=True), nullable=True))
    op.create_foreign_key("fk_runs_wafer_id_wafers", "runs", "wafers", ["wafer_id"], ["id"])

    # ---- samples ----
    op.execute('ALTER TABLE samples DROP COLUMN IF EXISTS "dimensions" CASCADE')
    op.execute('ALTER TABLE samples DROP COLUMN IF EXISTS "properties" CASCADE')
    op.add_column(
        "samples",
        sa.Column(
            "extra_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column("samples", sa.Column("material_type", sa.String(length=255), nullable=True))

    # ---- signatures ----
    op.execute('ALTER TABLE signatures DROP COLUMN IF EXISTS "content_hash" CASCADE')
    op.execute('ALTER TABLE signatures DROP COLUMN IF EXISTS "eln_entry_id" CASCADE')
    op.execute('ALTER TABLE signatures DROP COLUMN IF EXISTS "signature_hash" CASCADE')
    op.add_column(
        "signatures", sa.Column("entry_id", postgresql.UUID(as_uuid=True), nullable=False)
    )
    op.create_foreign_key(
        "fk_signatures_entry_id_eln_entries", "signatures", "eln_entries", ["entry_id"], ["id"]
    )
    op.add_column(
        "signatures",
        sa.Column("method", sa.String(length=100), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("signatures", "method", server_default=None)
    op.add_column("signatures", sa.Column("signature_blob_uri", sa.Text(), nullable=True))

    # ---- sops ----
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "approval_status" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "attachment_id" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "checklist" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "content_markdown" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "effective_date" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "method" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "review_date" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "sop_id" CASCADE')
    op.add_column(
        "sops", sa.Column("body_md_uri", sa.Text(), nullable=False, server_default=sa.text("''"))
    )
    op.alter_column("sops", "body_md_uri", server_default=None)
    op.add_column("sops", sa.Column("hazard_level", sa.String(length=50), nullable=True))
    op.add_column(
        "sops",
        sa.Column("number", sa.String(length=100), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("sops", "number", server_default=None)
    op.add_column("sops", sa.Column("retired_at", sa.DateTime(timezone=True), nullable=True))

    # ---- spc_alerts ----
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "message" CASCADE')
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "resolved_at" CASCADE')
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "triggered_at" CASCADE')
    op.add_column("spc_alerts", sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column(
        "spc_alerts",
        sa.Column(
            "details",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column(
        "spc_alerts",
        sa.Column(
            "opened_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")
        ),
    )
    op.alter_column("spc_alerts", "opened_at", server_default=None)
    op.add_column(
        "spc_alerts",
        sa.Column("rule", sa.String(length=255), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("spc_alerts", "rule", server_default=None)
    op.add_column(
        "spc_alerts", sa.Column("summary", sa.Text(), nullable=False, server_default=sa.text("''"))
    )
    op.alter_column("spc_alerts", "summary", server_default=None)
    op.add_column("spc_alerts", sa.Column("window", sa.String(length=255), nullable=True))

    # ---- spc_points ----
    op.execute('ALTER TABLE spc_points DROP COLUMN IF EXISTS "is_outlier" CASCADE')
    op.execute('ALTER TABLE spc_points DROP COLUMN IF EXISTS "triggered_rules" CASCADE')
    op.add_column(
        "spc_points",
        sa.Column(
            "extra_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column("spc_points", sa.Column("subgroup", sa.String(length=255), nullable=True))

    # ---- spc_series ----
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "instrument_id" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "is_active" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "method" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "metric_name" CASCADE')
    op.add_column("spc_series", sa.Column("ctrl_lcl", sa.Float(), nullable=True))
    op.add_column("spc_series", sa.Column("ctrl_ucl", sa.Float(), nullable=True))
    op.add_column(
        "spc_series", sa.Column("entity_id", postgresql.UUID(as_uuid=True), nullable=True)
    )
    op.add_column(
        "spc_series",
        sa.Column(
            "entity_type", sa.String(length=100), nullable=False, server_default=sa.text("''")
        ),
    )
    op.alter_column("spc_series", "entity_type", server_default=None)
    op.add_column(
        "spc_series",
        sa.Column("metric", sa.String(length=255), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("spc_series", "metric", server_default=None)
    op.add_column(
        "spc_series",
        sa.Column("path", sa.String(length=500), nullable=False, server_default=sa.text("''")),
    )
    op.alter_column("spc_series", "path", server_default=None)
    op.add_column("spc_series", sa.Column("ruleset", sa.String(length=255), nullable=True))
    op.add_column("spc_series", sa.Column("spec_lcl", sa.Float(), nullable=True))
    op.add_column("spc_series", sa.Column("spec_ucl", sa.Float(), nullable=True))
    op.add_column("spc_series", sa.Column("subgroup_size", sa.Integer(), nullable=True))

    # ---- users ----
    op.add_column(
        "users",
        sa.Column(
            "extra_metadata",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )

    # ---- wafers ----
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "diameter" CASCADE')
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "orientation" CASCADE')
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "properties" CASCADE')
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "thickness" CASCADE')
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "wafer_number" CASCADE')
    op.add_column("wafers", sa.Column("diameter_mm", sa.Float(), nullable=True))
    op.add_column(
        "wafers",
        sa.Column(
            "map_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=True,
            server_default=sa.text("'{}'::jsonb"),
        ),
    )
    op.add_column("wafers", sa.Column("notch", sa.String(length=50), nullable=True))
    op.add_column(
        "wafers",
        sa.Column(
            "wafer_id_code", sa.String(length=255), nullable=False, server_default=sa.text("''")
        ),
    )
    op.alter_column("wafers", "wafer_id_code", server_default=None)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        return
    # Best-effort reverse: drop the columns we added. Orphaned columns are
    # NOT restored (their data is gone and the model no longer defines them).
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "diameter_mm" CASCADE')
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "map_json" CASCADE')
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "notch" CASCADE')
    op.execute('ALTER TABLE wafers DROP COLUMN IF EXISTS "wafer_id_code" CASCADE')
    op.execute('ALTER TABLE users DROP COLUMN IF EXISTS "extra_metadata" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "ctrl_lcl" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "ctrl_ucl" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "entity_id" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "entity_type" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "metric" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "path" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "ruleset" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "spec_lcl" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "spec_ucl" CASCADE')
    op.execute('ALTER TABLE spc_series DROP COLUMN IF EXISTS "subgroup_size" CASCADE')
    op.execute('ALTER TABLE spc_points DROP COLUMN IF EXISTS "extra_metadata" CASCADE')
    op.execute('ALTER TABLE spc_points DROP COLUMN IF EXISTS "subgroup" CASCADE')
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "closed_at" CASCADE')
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "details" CASCADE')
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "opened_at" CASCADE')
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "rule" CASCADE')
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "summary" CASCADE')
    op.execute('ALTER TABLE spc_alerts DROP COLUMN IF EXISTS "window" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "body_md_uri" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "hazard_level" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "number" CASCADE')
    op.execute('ALTER TABLE sops DROP COLUMN IF EXISTS "retired_at" CASCADE')
    op.execute('ALTER TABLE signatures DROP COLUMN IF EXISTS "entry_id" CASCADE')
    op.execute('ALTER TABLE signatures DROP COLUMN IF EXISTS "method" CASCADE')
    op.execute('ALTER TABLE signatures DROP COLUMN IF EXISTS "signature_blob_uri" CASCADE')
    op.execute('ALTER TABLE samples DROP COLUMN IF EXISTS "extra_metadata" CASCADE')
    op.execute('ALTER TABLE samples DROP COLUMN IF EXISTS "material_type" CASCADE')
    op.execute('ALTER TABLE runs DROP COLUMN IF EXISTS "created_by" CASCADE')
    op.execute('ALTER TABLE runs DROP COLUMN IF EXISTS "device_id" CASCADE')
    op.execute('ALTER TABLE runs DROP COLUMN IF EXISTS "log_uri" CASCADE')
    op.execute('ALTER TABLE runs DROP COLUMN IF EXISTS "wafer_id" CASCADE')
    op.execute('ALTER TABLE results DROP COLUMN IF EXISTS "arrays_uri" CASCADE')
    op.execute('ALTER TABLE results DROP COLUMN IF EXISTS "artifacts_uri" CASCADE')
    op.execute('ALTER TABLE results DROP COLUMN IF EXISTS "images_uri" CASCADE')
    op.execute('ALTER TABLE results DROP COLUMN IF EXISTS "report_uri" CASCADE')
    op.execute('ALTER TABLE recipes DROP COLUMN IF EXISTS "owner_id" CASCADE')
    op.execute('ALTER TABLE recipes DROP COLUMN IF EXISTS "params" CASCADE')
    op.execute('ALTER TABLE recipes DROP COLUMN IF EXISTS "sop_id" CASCADE')
    op.execute('ALTER TABLE recipe_approvals DROP COLUMN IF EXISTS "comment" CASCADE')
    op.execute('ALTER TABLE recipe_approvals DROP COLUMN IF EXISTS "signature_blob_uri" CASCADE')
    op.execute('ALTER TABLE recipe_approvals DROP COLUMN IF EXISTS "signed_at" CASCADE')
    op.execute('ALTER TABLE ml_models DROP COLUMN IF EXISTS "framework" CASCADE')
    op.execute('ALTER TABLE ml_models DROP COLUMN IF EXISTS "retired_at" CASCADE')
    op.execute('ALTER TABLE ml_models DROP COLUMN IF EXISTS "uri" CASCADE')
    op.execute('ALTER TABLE materials DROP COLUMN IF EXISTS "extra_metadata" CASCADE')
    op.execute('ALTER TABLE materials DROP COLUMN IF EXISTS "type" CASCADE')
    op.execute('ALTER TABLE instruments DROP COLUMN IF EXISTS "extra_metadata" CASCADE')
    op.execute('ALTER TABLE instruments DROP COLUMN IF EXISTS "interface" CASCADE')
    op.execute('ALTER TABLE instruments DROP COLUMN IF EXISTS "serial" CASCADE')
    op.execute('ALTER TABLE feature_sets DROP COLUMN IF EXISTS "spec" CASCADE')
    op.execute('ALTER TABLE eln_entries DROP COLUMN IF EXISTS "linked_entities" CASCADE')
    op.execute('ALTER TABLE eln_entries DROP COLUMN IF EXISTS "signed" CASCADE')
    op.execute('ALTER TABLE eln_entries DROP COLUMN IF EXISTS "signed_at" CASCADE')
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "coordinates" CASCADE')
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "device_label" CASCADE')
    op.execute('ALTER TABLE devices DROP COLUMN IF EXISTS "extra_metadata" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "from_user" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "location" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "note" CASCADE')
    op.execute('ALTER TABLE custody_events DROP COLUMN IF EXISTS "to_user" CASCADE')
    op.execute('ALTER TABLE calibrations DROP COLUMN IF EXISTS "file_uri" CASCADE')
    op.execute('ALTER TABLE calibrations DROP COLUMN IF EXISTS "results" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "checksum" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "content_type" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "entity_id" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "entity_type" CASCADE')
    op.execute('ALTER TABLE attachments DROP COLUMN IF EXISTS "uri" CASCADE')
    op.execute('ALTER TABLE api_keys DROP COLUMN IF EXISTS "last_used_at" CASCADE')
