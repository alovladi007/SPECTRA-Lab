# SPECTRA-Lab LIMS Service
# Build context: repo root (so we can COPY services/shared alongside the
# service code). Set in docker-compose.yml as `context: .` /
# `dockerfile: services/lims/Dockerfile`.

FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY services/lims/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY services/shared /app/services/shared
COPY services/lims/app /app/app

ENV PYTHONPATH=/app:/app/services/shared

# Non-root runtime user (Phase 5.1).
RUN useradd --create-home --uid 10001 spectra \\
    && chown -R spectra:spectra /app
USER spectra

EXPOSE 8002
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \\
    CMD curl -fsS http://localhost:8002/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
