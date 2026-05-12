"""Postgres-RLS-backed multi-tenancy.

Before this module, tenant isolation was opt-in: every endpoint had to
remember to do `.filter(Model.organization_id == current_user.organization_id)`.
A single missed filter = a cross-tenant data leak.

This module flips that to opt-OUT enforced by the database itself:

  - `services/shared/db/migrations/0009_*` enables Postgres row-level
    security on every tenant-scoped table and installs a uniform
    `tenant_isolation` policy.
  - The policy reads a session-level GUC (`spectra.current_org_id`) and
    only allows rows whose `organization_id` matches.
  - `get_current_user` (services/shared/db/deps.py) sets that GUC
    immediately after JWT validation, so every query made via the
    same Session sees only the authenticated user's org's rows.
  - `with_admin_tenancy()` is the explicit, auditable escape hatch for
    the rare endpoints that genuinely need cross-org reach (login,
    operator dashboards, system administration).
  - Outside any context (background scripts, Celery tasks that didn't
    propagate context), the GUC is empty and every query against an
    RLS-protected table returns zero rows — fail-closed.

Public API
----------
- `TENANT_GUC` — the Postgres GUC name used by the policies.
- `ADMIN_TENANT_VALUE` — the GUC value that opts an admin session out
  of RLS (use with care; only set from server-controlled code paths).
- `set_session_tenant(session, value)` — issue `SET LOCAL` on the
  active connection.
- `clear_session_tenant(session)` — fail-closed reset.
- `with_admin_tenancy(session)` — context manager for the rare admin
  code paths.
"""

from .session import (
    ADMIN_TENANT_VALUE,
    TENANT_GUC,
    clear_session_tenant,
    set_session_tenant,
    with_admin_tenancy,
)

__all__ = [
    "ADMIN_TENANT_VALUE",
    "TENANT_GUC",
    "clear_session_tenant",
    "set_session_tenant",
    "with_admin_tenancy",
]
