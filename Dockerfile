# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

LABEL org.opencontainers.image.source="https://github.com/shinaycore/IVF_Trigger_Day" \
      org.opencontainers.image.description="IVF trigger-day decision-support API" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install dependencies first so code changes do not invalidate this layer.
COPY pyproject.toml constraints.txt README.md ./
COPY src ./src
RUN pip install -c constraints.txt .

# Models are DVC outputs: run `dvc pull` (or `dvc repro`) before building.
COPY models ./models

RUN useradd --create-home --uid 10001 app
USER app

# Hosts such as Render pass the port to listen on in $PORT.
ENV IVF_MODELS_DIR=/app/models \
    PORT=5000
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/healthz', timeout=2)"

# One worker with threads: Prometheus counters live in process memory, so
# several worker processes would each report partial counts.
# Shell form so $PORT expands; exec keeps gunicorn as PID 1 for clean shutdown.
# The long timeout covers loading the models on a small (0.1 CPU) instance.
CMD exec gunicorn --bind "0.0.0.0:${PORT}" --workers 1 --threads 4 --timeout 120 \
    --access-logfile - "ivf_trigger.app:create_app()"
