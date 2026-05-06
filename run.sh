#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/.venv"
VERBOSE=0
MODEL_PATH=""

# parse --verbose / -v / --model before subcommand check
ARGS=()
for arg in "$@"; do
  case "$arg" in
    --verbose|-v) VERBOSE=1 ;;
    --model=*)    MODEL_PATH="${arg#--model=}" ;;
    *) ARGS+=("$arg") ;;
  esac
done
set -- "${ARGS[@]+"${ARGS[@]}"}"

if [ ! -d "$VENV" ]; then
  echo "Run ./setup.sh first."
  exit 1
fi

# browse — search & download model from HuggingFace
if [ "${1-}" = "browse" ]; then
  shift
  "$VENV/bin/python" "$DIR/scripts/browse_models.py" "$@"
  exit 0
fi

# ingest — bulk load docs into RAG vector store
if [ "${1-}" = "ingest" ]; then
  shift
  "$VENV/bin/python" "$DIR/scripts/ingest.py" "$@"
  exit 0
fi

# model — change saved model preference
if [ "${1-}" = "model" ]; then
  rm -f "$DIR/.model"
  echo "Cleared saved model. Next run will prompt for selection."
  exit 0
fi

# auto-detect model if not specified
MODEL_CACHE="$DIR/.model"

find_model() {
  local models_dir="$DIR/models"
  local gguf_files=()
  while IFS= read -r f; do
    gguf_files+=("$f")
  done < <(find "$models_dir" -maxdepth 1 -name "*.gguf" \
    ! -name "*mmproj*" ! -name "*embed*" ! -name "nomic*" 2>/dev/null | sort)

  if [ "${#gguf_files[@]}" -eq 0 ]; then
    echo "ERROR: No GGUF models found in $models_dir" >&2
    echo "Download one with: ./run.sh browse" >&2
    exit 1
  elif [ "${#gguf_files[@]}" -eq 1 ]; then
    echo "${gguf_files[0]}"
  else
    # check saved preference
    if [ -f "$MODEL_CACHE" ]; then
      saved="$(cat "$MODEL_CACHE")"
      if [ -f "$saved" ]; then
        echo "$saved"
        return
      fi
    fi
    echo "Multiple models found:" >&2
    local i=0
    for f in "${gguf_files[@]}"; do
      i=$((i+1))
      size=$(du -sh "$f" 2>/dev/null | cut -f1)
      echo "  $i) $(basename "$f") ($size)" >&2
    done
    printf "Pick model [1]: " >&2
    read -r choice </dev/tty
    choice="${choice:-1}"
    local selected="${gguf_files[$((choice-1))]}"
    echo "$selected" > "$MODEL_CACHE"
    echo "  (saved to .model — run './run.sh model' to change)" >&2
    echo "$selected"
  fi
}

wait_ready() {
  local url="$1"
  local name="$2"
  local logfile="$3"
  local timeout=120
  local elapsed=0
  printf "==> Waiting for %s" "$name"
  while ! curl -sf "$url" &>/dev/null; do
    sleep 2
    elapsed=$((elapsed + 2))
    printf "."
    if [ "$elapsed" -ge "$timeout" ]; then
      echo " TIMEOUT"
      echo ""
      echo "ERROR: $name did not start within ${timeout}s."
      echo "--- last 20 lines of $logfile ---"
      tail -20 "$logfile" 2>/dev/null || echo "(no log)"
      exit 1
    fi
  done
  echo " ready"
}

LLM_PID=""
EMBED_PID=""

if ! lsof -i :8080 -sTCP:LISTEN -t &>/dev/null; then
  [ -z "$MODEL_PATH" ] && MODEL_PATH="$(find_model)"
  echo "==> Model: $(basename "$MODEL_PATH")"
  echo "==> Starting LLM server (port 8080)..."
  if [ "$VERBOSE" = "1" ]; then
    bash "$DIR/scripts/start_server.sh" "$MODEL_PATH" &
  else
    bash "$DIR/scripts/start_server.sh" "$MODEL_PATH" &>/tmp/llama-server.log &
  fi
  LLM_PID=$!
  wait_ready "http://127.0.0.1:8080/health" "LLM server" "/tmp/llama-server.log"
fi

if ! lsof -i :8081 -sTCP:LISTEN -t &>/dev/null; then
  echo "==> Starting embed server (port 8081)..."
  if [ "$VERBOSE" = "1" ]; then
    bash "$DIR/scripts/start_embed_server.sh" &
  else
    bash "$DIR/scripts/start_embed_server.sh" &>/tmp/llama-embed.log &
  fi
  EMBED_PID=$!
  wait_ready "http://127.0.0.1:8081/health" "embed server" "/tmp/llama-embed.log"
fi

cleanup() {
  echo ""
  [ -n "$LLM_PID" ]   && kill "$LLM_PID"   2>/dev/null
  [ -n "$EMBED_PID" ] && kill "$EMBED_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "==> Agent ready."
"$VENV/bin/python" "$DIR/main.py" "$@"
