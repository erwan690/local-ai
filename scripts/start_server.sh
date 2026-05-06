#!/usr/bin/env bash
# llama.cpp server — auto-optimised for current hardware
MODEL_PATH="${1:-$HOME/Akse/AI/local-ai/models/qwen3-8b-q4_k_m.gguf}"

if [ ! -f "$MODEL_PATH" ]; then
  echo "Model not found: $MODEL_PATH"
  echo "Download with: ./run.sh browse"
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$SCRIPT_DIR/../.venv"
PYTHON="$VENV/bin/python"

if [ ! -x "$PYTHON" ]; then
  echo "venv not found. Run ./setup.sh first."
  exit 1
fi

echo "==> Computing optimal server params for this hardware..."
ARGS=$("$PYTHON" "$SCRIPT_DIR/gen_server_args.py" "$MODEL_PATH" --flags 2>/dev/tty)

if [ -z "$ARGS" ]; then
  echo "ERROR: gen_server_args.py failed."
  exit 1
fi

echo "==> Starting llama-server..."
eval "llama-server $ARGS"
