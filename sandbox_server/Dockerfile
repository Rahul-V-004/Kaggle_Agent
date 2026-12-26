FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# OpenMP runtime required by LightGBM / XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# pyproject.toml references these files (license-files, readme), so the build needs them
COPY pyproject.toml LICENSE NOTICE architecture.md ./
COPY sandbox_server/ ./sandbox_server/

RUN pip install --upgrade pip && \
    pip install ".[sandbox]"

RUN mkdir -p /datasets /artifacts

ENV SANDBOX_HOST=0.0.0.0 \
    SANDBOX_PORT=8001 \
    SANDBOX_DATASETS_DIR=/datasets \
    SANDBOX_ARTIFACTS_DIR=/artifacts \
    SANDBOX_ENFORCE_DATASETS_ROOT=true

EXPOSE 8001

HEALTHCHECK --interval=10s --timeout=5s --retries=5 \
    CMD curl -fsS http://localhost:8001/health || exit 1

CMD ["python", "-m", "sandbox_server.server"]
