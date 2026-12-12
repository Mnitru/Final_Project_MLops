#!/usr/bin/env bash
# Start a local MLflow tracking server on http://127.0.0.1:5000 (Linux / macOS).
# Runs, models and artifacts are stored outside the repository, in ~/mlflow-bbc.
# Without a server, the pipeline still runs and logs to ./mlflow.db (fallback).
set -euo pipefail
STORE="${HOME}/mlflow-bbc"
mkdir -p "${STORE}"
exec mlflow server --host 127.0.0.1 --port 5000 \
    --backend-store-uri "sqlite:///${STORE}/mlflow.db" \
    --artifacts-destination "${STORE}/artifacts" --serve-artifacts
