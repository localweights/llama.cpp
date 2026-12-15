#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

LLAMA_SERVER="${LLAMA_SERVER:-$REPO_ROOT/build/bin/llama-server}"
MEM_GUARD="${MEM_GUARD:-$SCRIPT_DIR/mem-guard}"
MODEL_PATH="${MODEL_PATH:-$REPO_ROOT/models/Qwen4-35B-A3B-MTP-IMAT-IQ3-Q8nextn-00001-of-00002.gguf}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"

export LLAMA_PLE_DISK_STREAM=1
export LLAMA_PLE_CACHE_MB="${LLAMA_PLE_CACHE_MB:-256}"
export LLAMA_MOE_CACHE_DIRECT_IO=1
export LLAMA_MMAP_NO_PREFETCH=1

exec "$MEM_GUARD" -- \
  "$LLAMA_SERVER" \
    -m "$MODEL_PATH" \
    --alias qwen4-35b-iq3 \
    -ngl 999 \
    -ncmoe 40 \
    --load-mode mmap \
    --moe-cache-mib 6656 \
    -c 102400 --parallel 1 -b 2048 -ub 2048 \
    -fa on -ctk q8_0 -ctv q8_0 \
    --spec-type draft-mtp --spec-draft-n-max 3 \
    --reasoning-budget 8192 --no-reasoning-preserve \
    --temp 1.0 --top-p 0.95 --top-k 20 \
    --host "$HOST" --port "$PORT" \
    "$@"
