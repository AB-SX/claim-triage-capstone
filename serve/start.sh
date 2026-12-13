#!/usr/bin/env bash
set -e
MODEL_PATH=${MODEL_PATH:-/models/claimtriage-7b-awq}
python -m vllm.entrypoints.openai.api_server --model "$MODEL_PATH" --served-model-name claimtriage \
  --quantization awq --max-model-len 4096 --gpu-memory-utilization 0.85 --port 8000 &
until curl -sf localhost:8000/v1/models >/dev/null; do sleep 2; done
exec uvicorn serve.app:app --host 0.0.0.0 --port 8080
