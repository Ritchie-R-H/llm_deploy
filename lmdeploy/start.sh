#!/usr/bin/env bash
set -euo pipefail

MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
PORT="${PORT:-8000}"
ADAPTERS_VAL="${ADAPTERS:-}"

# 先构造基础参数（注意：模型路径是最后的“位置参数”，不加 --model）
ARGS=(serve api_server --server-port "$PORT")

# 只有在 ADAPTERS 非空时才追加
if [ -n "$ADAPTERS_VAL" ]; then
  ARGS+=(--adapters "$ADAPTERS_VAL")
fi

echo "[LMDeploy] starting api server on port $PORT with model: $MODEL"
# 把 MODEL 作为最后一个参数（model_path）
exec lmdeploy "${ARGS[@]}" "$MODEL"
