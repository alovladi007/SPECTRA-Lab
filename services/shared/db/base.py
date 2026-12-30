"""
services/shared/db/base.py

Database connection and session management for SPECTRA-Lab Platform.
Provides SQLAlchemy engine, session factory, and base declarative class.
"""

from sqlalchemy import create_engine, event, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import NullPool, QueuePool
from contextlib import contextmanager
import os
import logging

logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

# DATABASE_URL is required at runtime but resolved lazily so that importing
# this module (e.g. for `Base` access in tests or migrations) does not require
# a live database connection.
#
# Local dev: postgresql+psycopg://spectra:spectra@localhost:5435/spectra

# ============================================================================
# Declarative Base (always available)
# ============================================================================

Base = declarative_base()


# ============================================================================
# Engine & Session Factory (lazy)
# ============================================================================

_engine = None
_session_factory = None


def _build_engine_config() -> dict:
    config = {
        "echo": os.getenv("SQL_ECHO", "false").lower() == "true",
        "pool_pre_ping": True,
        "pool_recycle": 3600,
    }
    if os.getenv("TESTING", "false").lower() == "true":
        config["poolclass"] = NullPool
    else:
        config["pool_size"] = int(os.getenv("DB_POOL_SIZE", "20"))
        config["max_overflow"] = int(os.getenv("DB_MAX_OVERFLOW", "40"))
        config["poolclass"] = QueuePool
    return config


def get_engine():
    """Return the lazily-constructed SQLAlchemy engine.

    Raises:
        RuntimeError: if DATABASE_URL is not set when first called.
    """
    global _engine
    if _engine is None:
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError(
                "DATABASE_URL is required. "
                "Local dev: postgresql+psycopg://spectra:spectra@localhost:5435/spectra"
            )
        _engine = create_engine(database_url, **_build_engine_config())

        # Configure 30-second statement timeout for PostgreSQL connections only
        if database_url.startswith("postgresql"):

            @event.listens_for(_engine, "connect")
            def _set_postgres_pragmas(dbapi_connection, connection_record):
                cursor = dbapi_connection.cursor()
                cursor.execute("SET statement_timeout = 30000")
                cursor.close()

    return _engine


def _get_session_factory():
    """Return the lazily-constructed session factory."""
    global _session_factory
    if _session_factory is None:
        _session_factory = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=get_engine(),
            expire_on_commit=False,
        )
        # Wire audit-log writers onto the Session class produced by
        # this factory. Imported lazily to avoid a circular import at
        # module-load time (audit/listener.py imports from db/models
        # inside its before_commit handler).
        from services.shared.audit import install_audit_listeners

        install_audit_listeners(_session_factory)
    return _session_factory


class _SessionLocalProxy:
    """Backward-compatible callable that defers to the lazy session factory.

    Existing code does `db = SessionLocal()` — this proxy preserves that
    pattern while letting the engine be created lazily on first use.
    """

    def __call__(self, *args, **kwargs):
        return _get_session_factory()(*args, **kwargs)


SessionLocal = _SessionLocalProxy()

# ============================================================================
# Session Management
# ============================================================================


def get_db() -> Session:
    """
    FastAPI dependency for database sessions.

    Usage:
        @app.get("/items")
        async def list_items(db: Session = Depends(get_db)):
            return db.query(Item).all()

    Yields:
        Session: SQLAlchemy session
    """
    db = SessionLocal()
    try:
        yield db
    except Exception as e:
        logger.error(f"Database session error: {e}")
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def session_scope():
    """
    Context manager for standalone session usage.

    Usage:
        with session_scope() as session:
            user = session.query(User).first()
            user.name = "Updated"
            session.commit()

    Yields:
        Session: SQLAlchemy session with automatic commit/rollback
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception as e:
        logger.error(f"Transaction error: {e}")
        session.rollback()
        raise
    finally:
        session.close()


# ============================================================================
# Health Check
# ============================================================================


def check_database_health() -> dict:
    """
    Verify database connectivity and basic operations.

    Returns:
        dict: Health status with connection info
    """
    try:
        with session_scope() as session:
            result = session.execute(text("SELECT 1")).scalar()
            if result != 1:
                raise Exception("Unexpected query result")

        return {"status": "healthy", "database": "postgresql", "connection": "active"}
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        return {"status": "unhealthy", "database": "postgresql", "error": str(e)}


# ============================================================================
# Testing Helpers
# ============================================================================


def create_all_tables():
    """Create all tables (for testing only)."""
    Base.metadata.create_all(bind=get_engine())


def drop_all_tables():
    """Drop all tables (for testing only)."""
    Base.metadata.drop_all(bind=get_engine())


# ============================================================================
# Cleanup
# ============================================================================


def dispose_engine():
    """Dispose of the engine connection pool (no-op if never built)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("Database engine disposed")
