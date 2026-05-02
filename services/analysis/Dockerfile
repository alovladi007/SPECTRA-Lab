# SPECTRA-Lab Analysis Service
# Build context: repo root (so we can COPY services/shared alongside the
# service code). Set in docker-compose.yml as `context: .` /
# `dockerfile: services/analysis/Dockerfile`.

FROM python:3.11-slim
WORKDIR /app

# System packages needed by some Python deps (h5py, psycopg, scipy, etc.).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY services/analysis/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# services/shared is a sibling package; the analysis service imports from
# it via `from services.shared...` and the legacy `from db.base...` style
# (which resolves through PYTHONPATH).
COPY services/shared /app/services/shared
COPY services/analysis/app /app/app

# /app/services/shared is on PYTHONPATH for the legacy `from db.base import ...`
# imports used by older analysis modules. /app is on PYTHONPATH for
# `from services.shared...` and `from app...` imports.
ENV PYTHONPATH=/app:/app/services/shared

EXPOSE 8001
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
