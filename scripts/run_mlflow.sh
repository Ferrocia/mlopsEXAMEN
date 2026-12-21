#!/usr/bin/env bash
set -euo pipefail

PORT="${MLFLOW_PORT:-5001}"
HOST="${MLFLOW_HOST:-127.0.0.1}"

nohup .venv/Scripts/mlflow.exe server \
  --backend-store-uri "sqlite:///mlflow.db" \
  --artifacts-destination "./mlartifacts" \
  --host "$HOST" \
  --port "$PORT" \
  </dev/null >mlflow.log 2>&1 &

echo $! > .mlflow.pid
echo "MLflow PID: $(cat .mlflow.pid)"
echo "URL: http://${HOST}:${PORT}"