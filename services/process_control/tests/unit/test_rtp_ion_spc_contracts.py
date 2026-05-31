"""Regression guards for the RTP/ion list + SPC-alert endpoints.

These endpoints (services/process_control/app/routers/{rtp,ion}.py) used to
500 on every call for three reasons, all of which are model-contract bugs
that a plain attribute check catches without standing up a DB:

  1. `from app.models.job import get_db` — get_db does not live there;
     it's in services.shared.db.deps. (ImportError at call time → 500.)
  2. `SPCAlert.timestamp` — no such column; the time column is `opened_at`.
  3. `SPCSeries.has(process_type=...)` — no `process_type` column; series
     are discriminated by `entity_type`.

A full behavioral test needs the handlers to use FastAPI DI for the session
(they currently call `next(get_db())` directly, bypassing test overrides) —
tracked for the Phase 5 test-hardening pass. Until then these contract
assertions fail loudly the moment any of the three regressions returns.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PC_ROOT = Path(__file__).resolve().parents[2]
if str(_PC_ROOT) not in sys.path:
    sys.path.insert(0, str(_PC_ROOT))

from services.shared.db.deps import get_db  # noqa: E402
from services.shared.db.models import SPCAlert, SPCSeries  # noqa: E402


def test_get_db_is_importable_from_shared_deps():
    """The RTP/ion handlers import get_db from services.shared.db.deps."""
    assert callable(get_db)


def test_spcalert_uses_opened_at_not_timestamp():
    cols = {c.name for c in SPCAlert.__table__.columns}
    assert "opened_at" in cols
    assert "timestamp" not in cols, "SPCAlert has no `timestamp` column — use opened_at"


def test_spcseries_discriminator_is_entity_type_not_process_type():
    cols = {c.name for c in SPCSeries.__table__.columns}
    assert "entity_type" in cols
    assert "process_type" not in cols, "SPCSeries has no `process_type` column — use entity_type"


def test_rtp_ion_routers_reference_only_valid_alert_columns():
    """Static guard: neither router source references the dropped column names."""
    for name in ("rtp.py", "ion.py"):
        src = (_PC_ROOT / "app" / "routers" / name).read_text(encoding="utf-8")
        assert "SPCAlert.timestamp" not in src, f"{name} still references SPCAlert.timestamp"
        assert "process_type=" not in src, f"{name} still uses a process_type filter"
        assert (
            "from app.models.job import get_db" not in src
        ), f"{name} still imports get_db from app.models.job"
