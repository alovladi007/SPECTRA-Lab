"""
Celery Application Configuration

Configures Celery for asynchronous CVD run orchestration and task processing.
"""

from celery import Celery
from celery.schedules import crontab
from celery.signals import worker_process_init
from kombu import Queue
import os

# Celery configuration
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6381/0")
CELERY_RESULT_BACKEND = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6381/0")

# Create Celery app
celery_app = Celery(
    "spectra_analysis",
    broker=CELERY_BROKER_URL,
    backend=CELERY_RESULT_BACKEND,
)

# Celery configuration
celery_app.conf.update(
    # Task routing — each module gets its own queue so production can
    # run a dedicated worker per queue if isolation is required (the
    # build plan recommends three workers in prod, one in dev).
    task_routes={
        "app.tasks.cvd_tasks.*": {"queue": "cvd_runs"},
        "app.tasks.diffusion_tasks.*": {"queue": "diffusion_runs"},
        "app.tasks.oxidation_tasks.*": {"queue": "oxidation_runs"},
        "app.tasks.monitoring.*": {"queue": "monitoring"},
    },
    # Task queues
    task_queues=(
        Queue("cvd_runs", routing_key="cvd_runs"),
        Queue("diffusion_runs", routing_key="diffusion_runs"),
        Queue("oxidation_runs", routing_key="oxidation_runs"),
        Queue("monitoring", routing_key="monitoring"),
        Queue("default", routing_key="default"),
    ),
    # Task execution
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Task results
    result_expires=3600,  # 1 hour
    result_extended=True,
    # Task tracking
    task_track_started=True,
    task_send_sent_event=True,
    # Worker configuration
    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=100,
    # Task retry
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    # Beat schedule (for periodic tasks)
    beat_schedule={
        "monitor-running-cvd-runs": {
            "task": "app.tasks.monitoring.monitor_all_running_runs",
            "schedule": 5.0,  # Every 5 seconds
        },
        "cleanup-old-tasks": {
            "task": "app.tasks.maintenance.cleanup_old_task_results",
            "schedule": 3600.0,  # Every hour
        },
        # Session 6.2: nightly retention/archival sweep. Crontab fires
        # at 02:30 UTC daily — policies, dry-run flag, and kill switch
        # all live in app.tasks.retention. RETENTION_DRY_RUN=true is
        # the default so a misconfigured deploy can't silently delete.
        "nightly-retention-sweep": {
            "task": "app.tasks.retention.nightly_retention_sweep",
            "schedule": crontab(hour=2, minute=30),
        },
        # Phase 6.2: one actionable calibration-due notification per
        # expiring certificate (30-day window, deduped in the task).
        "daily-calibration-due-sweep": {
            "task": "app.tasks.maintenance.calibration_due_sweep",
            "schedule": crontab(hour=6, minute=0),
        },
    },
)

# Auto-discover tasks. Includes cvd_tasks / diffusion_tasks /
# oxidation_tasks added in Sessions 2.3 and 2.4 — without these here,
# the worker can be started with `-A app.tasks` but the per-module
# tasks will not be loaded and `.delay()` calls from the API will
# silently produce orphan jobs that nobody consumes.
celery_app.autodiscover_tasks(
    [
        "app.tasks.cvd_tasks",
        "app.tasks.diffusion_tasks",
        "app.tasks.oxidation_tasks",
        "app.tasks.monitoring",
        "app.tasks.retention",
    ]
)


# Export as 'app' for compatibility with different import patterns
app = celery_app


def get_celery_app():
    """Get configured Celery app instance"""
    return celery_app


# Phase A6 — OpenTelemetry tracing for Celery workers.
#
# Celery's auto-instrumentor reads the W3C TraceContext headers off the
# task envelope, so a task spawned by an HTTP request on the analysis
# service ends up under the same trace as the request that scheduled
# it. The setup must happen per *worker process* (not per task and not
# at module import time, because forks would otherwise share the same
# tracer provider state). `worker_process_init` is the right signal.
@worker_process_init.connect
def _init_tracing_for_worker(**_kwargs) -> None:
    # Imported inside the handler so module import doesn't pull in
    # the OTel SDK in test contexts that don't want it.
    from services.shared.observability import setup_tracing

    setup_tracing(service_name="analysis-celery", fastapi_app=None)
