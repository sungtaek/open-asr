#!/usr/bin/env bash
set -euo pipefail

# GPU 자동 감지 (Linux NVIDIA CUDA / Mac Apple Silicon MPS)
export ASR_MODEL_ID="${ASR_MODEL_ID:-CohereLabs/cohere-transcribe-2.0}"
export ASR_DEVICE="${ASR_DEVICE:-auto}"
export ASR_REQUIRE_GPU="${ASR_REQUIRE_GPU:-true}"
export ASR_DTYPE="${ASR_DTYPE:-auto}"
export ASR_DEFAULT_LANGUAGE="${ASR_DEFAULT_LANGUAGE:-ko}"
export ASR_STEP_SECONDS="${ASR_STEP_SECONDS:-0.5}"
export ASR_SILENCE_COMMIT_SECONDS="${ASR_SILENCE_COMMIT_SECONDS:-1.0}"
export ASR_HOST="${ASR_HOST:-0.0.0.0}"
export ASR_PORT="${ASR_PORT:-8000}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
exec "${PYTHON_BIN}" -m uvicorn app.main:app --host "${ASR_HOST}" --port "${ASR_PORT}"
