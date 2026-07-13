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

import app.models.cvd  # noqa: F401, E402  (analysis: cvd_*)
import app.models.diffusion  # noqa: F401, E402  (diffusion_*)
import app.models.oxidation  # noqa: F401, E402  (oxidation_*)
import app.modules.cmp.models  # noqa: F401, E402  (cmp_*)
import app.modules.pvd.models  # noqa: F401, E402  (pvd_*)
import app.simulation.models  # noqa: F401, E402  (simulation island, 0017)

# process_control shares the "app" package name with analysis — import its
# modules under an isolated sys.path so both register on the shared Base.
import importlib.util as _ilu


def _load_pc(module: str, rel: str) -> None:
    base = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "services/process_control"
    )
    spec = _ilu.spec_from_file_location(module, os.path.join(base, rel))
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)


_load_pc("_pc_equipment_models", "app/models/equipment.py")
_load_pc("_pc_job_models", "app/models/job.py")

# Alembic Config object
config = context.config

# Override sqlalchemy.url with DATABASE_URL environment variable.
# Fail fast if missing — running migrations without an explicit DB target is
# operator error (could be staging, prod, or a colleague's local DB).
database_url = os.getenv("DATABASE_URL")
if not database_url:
    raise RuntimeError(
        "DATABASE_URL is required for Alembic migrations. "
        "Local dev: postgresql+psycopg://spectra:spectra@localhost:5435/spectra"
    )
config.set_main_option("sqlalchemy.url", database_url)

# Interpret the config file for Python logging
if config.config_file_name is not None:
    fileConfig(config.config_file_name)

# Target metadata for 'autogenerate' support
target_metadata = Base.metadata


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
        compare_type=True,
        compare_server_default=True,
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
            compare_type=True,
            compare_server_default=True,
            # Enable version table tracking
            version_table="alembic_version",
        )

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
