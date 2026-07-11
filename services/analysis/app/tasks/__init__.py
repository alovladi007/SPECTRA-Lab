"""
Celery tasks package for the analysis service.

Provides asynchronous task execution for CVD, Diffusion, and Oxidation
runs (Phase 2 sessions 2.3 and 2.4) plus monitoring/analytics jobs.

The Celery worker is launched with `-A app.tasks`, which loads this
package; the explicit imports below ensure every task module is
imported (and therefore its @app.task-decorated functions register
with the celery_app) before the worker begins consuming.

`celery_app.autodiscover_tasks([...])` in celery_app.py is also
configured to find them, but the explicit imports here are the
authoritative source: autodiscover only runs once at startup and
silently skips modules that fail to import, so a stale or partial
autodiscover list can leave tasks unregistered without warning.

If you add a new task module:
  1. Import it here (`from . import new_module_tasks`).
  2. Add its dotted name to celery_app.autodiscover_tasks([...]).
  3. Add a routing entry in celery_app.conf.task_routes.
"""

from .celery_app import celery_app, app, get_celery_app

# Phase 5.1: route Celery worker logs through the shared structlog
# config so task lines carry the same `service`, `request_id`, and
# JSON-vs-human formatting choice as the FastAPI services.
# Phase 5.2: register celery signal handlers so per-task duration
# lands in CELERY_TASK_DURATION_SECONDS automatically — no
# instrumentation inside individual @app.task functions required.
try:
    from services.shared.middleware import configure_logging
    from services.shared.observability.celery_metrics import register_celery_signals

    configure_logging(service_name="celery-worker")
    register_celery_signals()
except Exception:  # pragma: no cover — defensive on dev imports
    # If services.shared isn't on sys.path (rare; only happens when
    # this module is imported by a test harness that bypassed the
    # service Dockerfile's PYTHONPATH wiring), fall back silently.
    # Worker still starts; logs just lose the structlog formatting.
    pass

# Force-import every task module so its @app.task functions register
# with the celery_app on worker startup. Order doesn't matter as long
# as celery_app is imported first (above).
#
# `monitoring` is intentionally left to the autodiscover_tasks list rather
# than force-imported here (its tasks are registered by dotted name).
# `cvd_orchestration` was DELETED in Phase 1.1: it was written against a
# long-gone HILCVDSimulator API (nonexistent SimulationParameters import),
# never imported successfully, and its tasks never registered on any worker
# — dead capability masquerading as orchestration. The real CVD execution
# path is cvd_tasks.execute_cvd_run.
from . import cvd_tasks  # noqa: F401
from . import diffusion_tasks  # noqa: F401
from . import oxidation_tasks  # noqa: F401
from . import retention  # noqa: F401  # Session 6.2 — nightly retention sweep

__all__ = [
    "celery_app",
    "app",
    "get_celery_app",
]
