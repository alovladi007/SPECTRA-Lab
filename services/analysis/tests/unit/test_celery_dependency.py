"""Guard: celery must be importable in the unit-test environment.

The CI unit-test job installs ONLY the root requirements.txt. That file declared
`opentelemetry-instrumentation-celery` but not `celery` itself, so any test that
imported an analysis task module (app/tasks/*.py — all `from celery import ...`)
failed in CI with ModuleNotFoundError, forcing tests to route around
celery-importing code. Root requirements.txt now declares celery (in lockstep
with the per-service requirements); this guards against it being dropped again.

Note: this intentionally does NOT import app.tasks.* — those modules pull the
postgres-only CVD/diffusion/oxidation ORM models, which would register
JSONB/UUID tables on the shared metadata and break the SQLite create_all tests
in the same process. Importing the bare `celery` package proves the dependency
is present without that side effect.
"""

from __future__ import annotations


def test_celery_is_importable():
    import celery

    assert celery.__version__, "celery is installed but reports no version"
