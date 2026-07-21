#!/usr/bin/env bash
set -euo pipefail

# The server implementation lives entirely in IGPO. Large index/model assets may
# remain in Search-R1-main and can be moved later without changing any Python code.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON="${PYTHON:-/home/hadoop-hmart-waimaiad/my_envs/retriever/bin/python}"
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

# Prefer assets stored in IGPO, but automatically reuse the existing Search-R1
# assets when they have not yet been moved (the index is roughly 70 GB).
DEFAULT_ASSET_ROOT="$PROJECT_DIR"

ASSET_ROOT="${ASSET_ROOT:-$DEFAULT_ASSET_ROOT}"
DATA_DIR="${DATA_DIR:-$ASSET_ROOT/seach_file}"
INDEX_PATH="${INDEX_PATH:-$DATA_DIR/e5_HNSW64.index}"
CORPUS_PATH="${CORPUS_PATH:-$DATA_DIR/wiki-18.jsonl}"
MODEL_PATH="${MODEL_PATH:-$ASSET_ROOT/model/e5-base-v2}"
RETRIEVER_NAME="${RETRIEVER_NAME:-e5}"
TOPK="${TOPK:-3}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
DEVICE="${DEVICE:-cuda}"
WORKERS="${WORKERS:-1}"

if [[ ! -x "$PYTHON" ]]; then
    echo "Python interpreter is not executable: $PYTHON" >&2
    exit 1
fi
if [[ ! -f "$INDEX_PATH" ]]; then
    echo "FAISS index not found: $INDEX_PATH" >&2
    echo "Set INDEX_PATH or DATA_DIR before launching." >&2
    exit 1
fi
if [[ ! -f "$CORPUS_PATH" ]]; then
    echo "Corpus not found: $CORPUS_PATH" >&2
    echo "Set CORPUS_PATH or DATA_DIR before launching." >&2
    exit 1
fi
if [[ ! -d "$MODEL_PATH" ]]; then
    echo "Retriever model directory not found: $MODEL_PATH" >&2
    echo "Set MODEL_PATH before launching." >&2
    exit 1
fi

exec "$PYTHON" "$SCRIPT_DIR/search/retrieval_server.py" \
    --index_path "$INDEX_PATH" \
    --corpus_path "$CORPUS_PATH" \
    --retriever_model "$MODEL_PATH" \
    --retriever_name "$RETRIEVER_NAME" \
    --topk "$TOPK" \
    --host "$HOST" \
    --port "$PORT" \
    --device "$DEVICE" \
    --workers "$WORKERS"
