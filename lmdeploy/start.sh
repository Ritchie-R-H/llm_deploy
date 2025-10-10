#!/usr/bin/env bash
set -euo pipefail

MODEL="${BASE_MODEL:-/models/merged_model}"
PORT="${PORT:-8000}"

echo "[LMDeploy] starting api server on port $PORT with model: $MODEL"
# 注意：api_server 是 LMDeploy 0.6+ 的子命令
exec lmdeploy serve api_server "$MODEL" \
  --server-port "$PORT"
