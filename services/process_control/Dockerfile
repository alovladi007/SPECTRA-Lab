# SPECTRA-Lab Process Control Service
# Build context: repo root (so we can COPY services/shared alongside the
# service code). Set in docker-compose.yml as `context: .` /
# `dockerfile: services/process_control/Dockerfile`. Pattern mirrors
# services/lims/Dockerfile and services/analysis/Dockerfile.

FROM python:3.11-slim
WORKDIR /app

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

COPY services/process_control/requirements.txt .
# Toolchain first: stale wheel/setuptools (jaraco.context) carried
# fixable HIGH CVEs into every image (v0.1.0 Trivy gate).
RUN pip install --no-cache-dir --upgrade pip setuptools wheel
RUN pip install --no-cache-dir -r requirements.txt
# Runtime containers don't need pip — and pip VENDORS msgpack/setuptools
# copies (pip/_vendor) that carry fixable-looking CVEs no pip release has
# patched yet; removing pip both clears the Trivy gate honestly and
# shrinks the attack surface. (Real setuptools stays installed.)
RUN python -m pip uninstall -y pip

COPY services/shared /app/services/shared
COPY services/process_control/app /app/app

ENV PYTHONPATH=/app:/app/services/shared

# Non-root runtime user (Phase 5.1).
RUN useradd --create-home --uid 10001 spectra \
    && chown -R spectra:spectra /app
USER spectra

EXPOSE 8003
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -fsS http://localhost:8003/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
