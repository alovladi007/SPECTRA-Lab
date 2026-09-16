# SPECTRA-Lab Analysis Service
# Build context: repo root (so we can COPY services/shared alongside the
# service code). Set in docker-compose.yml as `context: .` /
# `dockerfile: services/analysis/Dockerfile`.

FROM python:3.11-slim
WORKDIR /app

# System packages needed by some Python deps (h5py, psycopg, scipy, etc.).
# `apt-get upgrade` matters: the base image's own packages (perl, libpq5,
# linux-libc-dev and friends) are what a Trivy scan actually flags. Six weeks
# after v0.1.0 shipped "zero HIGH/CRITICAL", the same images carried 12
# CRITICAL + 200 HIGH — every one of them FIXABLE, i.e. a patched Debian
# package already existed. The web image has always done this (apk upgrade);
# the backend images never did (audit 2026-09-15, finding H3).
RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY services/analysis/requirements.txt .
# Toolchain first: stale wheel/setuptools (jaraco.context) carried
# fixable HIGH CVEs into every image (v0.1.0 Trivy gate).
RUN pip install --no-cache-dir --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt
# Runtime containers don't need pip — and pip VENDORS msgpack/setuptools
# copies (pip/_vendor) that carry fixable-looking CVEs no pip release has
# patched yet; removing pip both clears the Trivy gate honestly and
# shrinks the attack surface. (Real setuptools stays installed.)
RUN python -m pip uninstall -y pip

# services/shared is a sibling package; the analysis service imports from
# it via `from services.shared...` and the legacy `from db.base...` style
# (which resolves through PYTHONPATH).
COPY services/shared /app/services/shared
COPY services/analysis/app /app/app

# Bake the migration toolchain into the image (Phase 5.1): k8s init
# containers run `alembic upgrade head` FROM THIS IMAGE — with alembic
# only volume-mounted in compose, cluster migrations were impossible.
# seed_demo.py rides along for dev/demo bootstraps (prod-guarded since
# Phase 0.3).
COPY alembic.ini /app/alembic.ini
COPY alembic /app/alembic
COPY seed_demo.py /app/seed_demo.py
# Production first-admin bootstrap (seed_demo refuses production by design):
#   docker compose run --rm analysis python bootstrap_admin.py --org … --email …
COPY bootstrap_admin.py /app/bootstrap_admin.py

# /app/services/shared is on PYTHONPATH for the legacy `from db.base import ...`
# imports used by older analysis modules. /app is on PYTHONPATH for
# `from services.shared...` and `from app...` imports.
ENV PYTHONPATH=/app:/app/services/shared

# Non-root runtime user (Phase 5.1). Directories the app writes at
# runtime (exports, model registry) must exist and be owned first.
RUN useradd --create-home --uid 10001 spectra \
    && mkdir -p /app/exports /app/model_registry \
    && chown -R spectra:spectra /app
USER spectra

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD curl -fsS http://localhost:8001/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
