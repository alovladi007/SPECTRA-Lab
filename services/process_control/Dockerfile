# SPECTRA-Lab Process Control Service
# Build context: repo root (so we can COPY services/shared alongside the
# service code). Set in docker-compose.yml as `context: .` /
# `dockerfile: services/process_control/Dockerfile`. Pattern mirrors
# services/lims/Dockerfile and services/analysis/Dockerfile.

FROM python:3.11-slim
WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        libpq-dev \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY services/process_control/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY services/shared /app/services/shared
COPY services/process_control/app /app/app

ENV PYTHONPATH=/app:/app/services/shared

EXPOSE 8003
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8003"]
