"""Worker-scoped database sessions (admin tenancy).

Celery tasks execute server-controlled work across orgs (a run's org is
whatever the API stamped on the row), so worker connections opt out of RLS
via the admin GUC — set at CONNECT time (plain SET, not SET LOCAL) so it
survives the many commits inside a task. Request-scoped sessions must NOT
use this module; they carry the caller's org via get_tenant_db.
"""

import os

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

_DATABASE_URL = os.getenv(
    "DATABASE_URL", "postgresql+psycopg://spectra:spectra@localhost:5435/spectra"
)

engine = create_engine(_DATABASE_URL, pool_pre_ping=True)


@event.listens_for(engine, "connect")
def _set_admin_tenancy(dbapi_conn, _record):
    if engine.dialect.name != "postgresql":
        return
    cur = dbapi_conn.cursor()
    cur.execute("SET spectra.current_org_id = 'admin'")
    cur.close()


WorkerSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def worker_session():
    """Factory mirroring SessionLocal() call sites."""
    return WorkerSessionLocal()


__all__ = ["WorkerSessionLocal", "worker_session", "engine", "event", "text"]
