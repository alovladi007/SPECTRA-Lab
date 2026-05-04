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

# Force-import every task module so its @app.task functions register
# with the celery_app on worker startup. Order doesn't matter as long
# as celery_app is imported first (above).
#
# `cvd_orchestration` and `monitoring` are intentionally left to the
# autodiscover_tasks list rather than being force-imported here:
# cvd_orchestration has a pre-existing stale import (HILCVDSimulator's
# SimulationParameters was renamed/removed) that's outside 2.4's scope,
# and a hard import here would crash worker startup. The celery
# autodiscover mechanism is more forgiving — it logs the failure and
# moves on. Tracked for a follow-up sweep.
from . import cvd_tasks  # noqa: F401
from . import diffusion_tasks  # noqa: F401
from . import oxidation_tasks  # noqa: F401

__all__ = [
    "celery_app",
    "app",
    "get_celery_app",
]
