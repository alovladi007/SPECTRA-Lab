"""
Alembic migration environment for SPECTRA-Lab Platform.
"""

from logging.config import fileConfig
from sqlalchemy import engine_from_config, pool
from alembic import context
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# Import models
from services.shared.db.base import Base
from services.shared.db.models import *  # noqa: F401, F403

# Phase 2.1: autogenerate was blind to every table not defined in
# services/shared/db/models.py (~55 of them). Import EVERY module that maps
# tables onto the shared Base so target_metadata is the whole platform.
# Only the analysis root goes on sys.path for the plain `app.*` imports —
# process_control ALSO ships an `app` package (loaded below via spec loader)
# and must not shadow analysis' package resolution.
_p = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "services/analysis")
if _p not in sys.path:
    sys.path.insert(0, _p)

# Plain `upgrade head` never touches target_metadata, and the CI migration
# job intentionally installs a minimal dependency set (no pydantic/numpy),
# so each model-module import is best-effort. Environments that RELY on the
# complete metadata (autogenerate, the schema-parity test) set
# ALEMBIC_STRICT_METADATA=1 to turn any import failure into a hard error.
_import_failures = []


def _try_import(modname: str) -> None:
    try:
        __import__(modname)
    except Exception as exc:  # noqa: BLE001 — recorded, optionally fatal below
        _import_failures.append(f"{modname}: {exc}")


import importlib.util as _ilu


def _load_pc(module: str, rel: str) -> None:
    base = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "services/process_control",
    )
    try:
        spec = _ilu.spec_from_file_location(module, os.path.join(base, rel))
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as exc:  # noqa: BLE001
        _import_failures.append(f"{module}: {exc}")


_try_import("app.models.cvd")  # analysis: cvd_*
_try_import("app.models.diffusion")  # diffusion_*
_try_import("app.models.oxidation")  # oxidation_*
_try_import("app.modules.cmp.models")  # cmp_*
_try_import("app.modules.pvd.models")  # pvd_*
_try_import("app.simulation.models")  # simulation island (0017)
_try_import("app.models.stdf")  # stdf_imports, stdf_parametric_summaries
_try_import("app.models.predictive_maintenance")  # equipment_health, maintenance_events
_try_import("app.models.calibration")  # equipment_calibrations
# process_control shares the "app" package name with analysis — spec-load.
_load_pc("_pc_equipment_models", "app/models/equipment.py")
_load_pc("_pc_job_models", "app/models/job.py")
_load_pc("_pc_iv_sweep_models", "app/models/iv_sweep.py")

if _import_failures:
    _msg = "alembic env: model modules not importable: " + "; ".join(_import_failures)
    if os.getenv("ALEMBIC_STRICT_METADATA") == "1":
        raise RuntimeError(_msg)
    print(f"WARNING: {_msg} — target_metadata is PARTIAL (fine for upgrade)")

# Alembic Config object
config = context.config

# Override sqlalchemy.url with DATABASE_URL environment variable.
# Fail fast if missing — running migrations without an explicit DB target is
# operator error (could be staging, prod, or a colleague's local DB).
# Migrations need DDL rights; the runtime app role (spectra_app,
# NOBYPASSRLS) deliberately does not have them. When both are set,
# ALEMBIC_DATABASE_URL (privileged) wins here while services use
# DATABASE_URL (app role).
database_url = os.getenv("ALEMBIC_DATABASE_URL") or os.getenv("DATABASE_URL")
if not database_url:
    raise RuntimeError(
        "DATABASE_URL is required for Alembic migrations. "
        "Local dev: postgresql+psycopg://spectra:spectra@localhost:5435/spectra"
    )
config.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))

# Interpret the config file for Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Target metadata for 'autogenerate' support
target_metadata = Base.metadata


def _compare_type(context, inspected_column, metadata_column, inspected_type, metadata_type):
    """Type comparator that understands our cross-dialect TypeDecorators.

    services/shared/db/types.py wraps native PG types (UUIDCompat -> UUID,
    ArrayCompat -> ARRAY, JSONBCompat -> JSONB) so SQLite tests work. Alembic's
    default comparison sees decorator != native and emits an alter_column for
    EVERY such column (150+ spurious ops). Compare the decorator's dialect
    impl instead; fall back to alembic's default (None) otherwise.
    """
    from sqlalchemy import types as satypes

    if isinstance(metadata_type, satypes.TypeDecorator):
        try:
            impl = metadata_type.load_dialect_impl(context.dialect)

            # Compare compiled DDL, not Python classes: reflection returns
            # generic types (sa.UUID) where the impl is dialect-specific
            # (postgresql.UUID) — same DDL, different class. Normalize PG
            # spelling aliases (FLOAT is an alias of DOUBLE PRECISION).
            def _norm(t):
                return t.compile(context.dialect).replace("FLOAT", "DOUBLE PRECISION")

            return _norm(impl) != _norm(inspected_type)
        except Exception:  # noqa: BLE001 — fall back to default comparison
            return None
    return None


def run_migrations_offline() -> None:
    """
    Run migrations in 'offline' mode.

    This configures the context with just a URL
    and not an Engine, though an Engine is acceptable
    here as well. By skipping the Engine creation
    we don't even need a DBAPI to be available.

    Calls to context.execute() here emit the given string to the
    script output.
    """
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=_compare_type,
        compare_server_default=False,
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """
    Run migrations in 'online' mode.

    In this scenario we need to create an Engine
    and associate a connection with the context.
    """
    connectable = engine_from_config(
        config.get_section(config.config_ini_section),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
            compare_type=_compare_type,
            compare_server_default=False,
            # Enable version table tracking
            version_table="alembic_version",
        )

        with context.begin_transaction():
            # Serialize replicas before Alembic reads or creates its version
            # table. PostgreSQL releases the lock on commit or rollback.
            if connection.dialect.name == "postgresql":
                connection.exec_driver_sql("SELECT pg_advisory_xact_lock(1397769556, 1)")
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
