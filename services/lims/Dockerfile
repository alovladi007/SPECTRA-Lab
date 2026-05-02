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

EXPOSE 8002
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8002"]
