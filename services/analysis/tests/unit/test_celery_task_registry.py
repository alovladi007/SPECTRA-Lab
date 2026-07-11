"""Unit tests: every task in app/tasks/* must register on the SHARED Celery app.

Phase 1.1 regression guard. cvd_tasks.py historically created a SECOND
Celery("cvd_platform") instance with a hardcoded localhost broker; its
@app.task functions registered there instead of on the app the worker runs
(`celery -A app.tasks`), so the API's .delay() calls published to a broker
nobody consumed — CVD runs sat QUEUED forever while everything looked wired.

These tests make that class of bug impossible to reintroduce silently:
  1. every task callable exported by the task modules is bound to the shared
     celery_app (identity check, not just name matching);
  2. execute-run tasks the routers actually .delay() are present by dotted
     name in the shared registry;
  3. no task module defines its own Celery instance.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("DATABASE_URL", "sqlite://")  # engines are lazy; never connected

_ANALYSIS_ROOT = Path(__file__).resolve().parents[2]
_REPO_ROOT = _ANALYSIS_ROOT.parents[1]
for p in (str(_ANALYSIS_ROOT), str(_REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import pytest  # noqa: E402
from celery import Celery  # noqa: E402
from celery.app.task import Task  # noqa: E402

# NB: the package's __init__ re-exports the Celery INSTANCE as
# `app.tasks.celery_app`, shadowing the submodule — import from the module
# path directly.
from app.tasks.celery_app import celery_app as SHARED  # noqa: E402
from app.tasks import cvd_tasks, diffusion_tasks, oxidation_tasks, retention  # noqa: E402

pytestmark = pytest.mark.unit
TASK_MODULES = [cvd_tasks, diffusion_tasks, oxidation_tasks, retention]

# Tasks the API routers actually enqueue — the load-bearing ones.
ROUTER_ENQUEUED = [
    "app.tasks.cvd_tasks.execute_cvd_run",
    "app.tasks.diffusion_tasks.execute_diffusion_run",
    "app.tasks.oxidation_tasks.execute_oxidation_run",
]


def _module_tasks(module):
    return [
        (name, obj)
        for name, obj in vars(module).items()
        if isinstance(obj, Task) and not name.startswith("_")
    ]


def test_every_task_binds_to_the_shared_app():
    checked = 0
    for module in TASK_MODULES:
        for name, task in _module_tasks(module):
            assert task.app is SHARED, (
                f"{module.__name__}.{name} is bound to Celery app "
                f"{task.app.main!r}, not the shared app — the worker "
                f"(`celery -A app.tasks`) will never see it."
            )
            assert task.name in SHARED.tasks, f"{task.name} missing from shared registry"
            checked += 1
    assert checked >= 8, f"expected a meaningful sweep, only found {checked} tasks"


def test_router_enqueued_tasks_are_registered():
    for dotted in ROUTER_ENQUEUED:
        assert dotted in SHARED.tasks, (
            f"{dotted} is not registered on the shared app — the router's "
            f".delay() would publish a task nobody executes."
        )


def test_no_task_module_defines_its_own_celery_instance():
    for module in TASK_MODULES:
        rogue = [
            name
            for name, obj in vars(module).items()
            if isinstance(obj, Celery) and obj is not SHARED
        ]
        assert not rogue, (
            f"{module.__name__} defines its own Celery instance(s) {rogue} — "
            f"tasks decorated with it are invisible to the real worker."
        )


def test_shared_beat_schedule_not_clobbered():
    """cvd_tasks used to REASSIGN app.conf.beat_schedule wholesale; on the
    shared app that would silently delete the real periodic jobs."""
    beat = SHARED.conf.beat_schedule
    for entry in ("monitor-running-cvd-runs", "cleanup-old-tasks", "nightly-retention-sweep"):
        assert entry in beat, f"shared beat entry {entry!r} missing — schedule was clobbered"
