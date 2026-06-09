"""Best-effort Celery broker calls.

A run's authoritative state lives in the in-memory ``JobStore`` (created /
cancelled before any Celery signal is sent). The Celery call — ``apply_async``
to enqueue, or ``control.revoke`` to cancel — is a side effect that targets a
worker via the broker. When the broker or its transport is unreachable (Redis
down, kombu's redis transport can't import, etc.), the state change has already
been committed, so letting the broker error bubble up would 500 a request that
actually succeeded.

``best_effort`` runs such a call and swallows broker failures (logging them for
operators) so the API stays honest: the run really is queued / cancelled, only
the worker wasn't notified. Shared by the jobs, ion, and rtp routers.
"""

import logging

logger = logging.getLogger(__name__)


def best_effort(fn, description: str) -> None:
    """Invoke ``fn`` (a Celery enqueue/control call); log and swallow any error."""
    try:
        fn()
    except Exception as exc:  # noqa: BLE001 - intentionally broad: broker is optional
        logger.warning("Celery %s failed (broker unavailable?): %s", description, exc)
