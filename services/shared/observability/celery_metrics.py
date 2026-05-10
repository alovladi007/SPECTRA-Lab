"""Celery task instrumentation — Phase 5.2.

Wires Celery signal handlers to populate
`CELERY_TASK_DURATION_SECONDS` per task without requiring code
changes inside individual @app.task functions.

Usage (called once during Celery worker startup, e.g. from
services/analysis/app/tasks/__init__.py):

    from services.shared.observability.celery_metrics import (
        register_celery_signals,
    )
    register_celery_signals()
"""

from __future__ import annotations

import time
import logging

from celery.signals import task_prerun, task_postrun, task_failure

from .metrics import CELERY_TASK_DURATION_SECONDS

logger = logging.getLogger(__name__)

# Per-task-id start times. Keyed by Celery's task_id so concurrent
# tasks don't clobber each other's start time.
_task_start_times: dict[str, float] = {}


@task_prerun.connect
def _on_task_prerun(task_id, task, *args, **kwargs):
    """Record the wall-clock start time for the task."""
    _task_start_times[task_id] = time.time()


@task_postrun.connect
def _on_task_postrun(task_id, task, retval=None, state=None, *args, **kwargs):
    """Observe the task duration into the Prometheus histogram."""
    start = _task_start_times.pop(task_id, None)
    if start is None:
        return
    duration = time.time() - start

    # Pull the routing queue from the task's apply_async kwargs; falls
    # back to "default" when the task didn't explicitly route.
    queue = "default"
    try:
        delivery_info = getattr(task.request, "delivery_info", None) or {}
        queue = delivery_info.get("routing_key", queue)
    except Exception:  # pragma: no cover — defensive
        pass

    CELERY_TASK_DURATION_SECONDS.labels(
        task_name=task.name,
        queue=queue,
        status=state or "SUCCESS",
    ).observe(duration)


@task_failure.connect
def _on_task_failure(task_id, exception=None, *args, **kwargs):
    """Tasks that fail before postrun (worker crash, OOM, etc.) still
    leave entries in _task_start_times. This handler clears them so
    the dict doesn't leak memory over the worker's lifetime."""
    _task_start_times.pop(task_id, None)


def register_celery_signals() -> None:
    """No-op marker — importing this module is sufficient because the
    @signal.connect decorators register on import. The function exists
    so callers can express their intent and so a future refactor (e.g.
    optional registration) has a clean hook."""
    return
