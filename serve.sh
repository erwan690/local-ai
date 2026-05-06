#!/usr/bin/env bash
# Start llama-server + optional MCP server for OpenCode / Claude Desktop
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/.venv"
MODEL_CACHE="$DIR/.model"
MCP_PID=""

if [ ! -d "$VENV" ]; then
  echo "Run ./setup.sh first."
  exit 1
fi

# resolve model path
MODEL_PATH="${1:-}"
if [ -z "$MODEL_PATH" ]; then
  if [ -f "$MODEL_CACHE" ] && [ -f "$(cat "$MODEL_CACHE")" ]; then
    MODEL_PATH="$(cat "$MODEL_CACHE")"
  else
    gguf_files=()
    while IFS= read -r f; do
      gguf_files+=("$f")
    done < <(find "$DIR/models" -maxdepth 1 -name "*.gguf" \
      ! -name "*mmproj*" ! -name "*embed*" ! -name "nomic*" 2>/dev/null | sort)

    if [ "${#gguf_files[@]}" -eq 0 ]; then
      echo "No models found. Run: ./run.sh browse"
      exit 1
    elif [ "${#gguf_files[@]}" -eq 1 ]; then
      MODEL_PATH="${gguf_files[0]}"
    else
      for i in "${!gguf_files[@]}"; do
        size=$(du -sh "${gguf_files[$i]}" 2>/dev/null | cut -f1)
        echo "  $((i+1))) $(basename "${gguf_files[$i]}") ($size)"
      done
      printf "Pick model [1]: "
      read -r choice
      choice="${choice:-1}"
      MODEL_PATH="${gguf_files[$((choice-1))]}"
      echo "$MODEL_PATH" > "$MODEL_CACHE"
    fi
  fi
fi

MODEL_NAME="$(basename "$MODEL_PATH" .gguf)"

# compute optimal params to get ctx_size
eval "$("$VENV/bin/python" "$DIR/scripts/gen_server_args.py" "$MODEL_PATH" 2>/dev/null)"
CTX="${OPT_CTX_SIZE:-32768}"
OUTPUT=$((CTX / 8))
[ "$OUTPUT" -gt 8192 ] && OUTPUT=8192
RESERVED=$((OUTPUT))

echo "==> Model: $(basename "$MODEL_PATH")"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " LLM API  : http://127.0.0.1:8080/v1"
echo " API Key  : local"
echo " Model    : $MODEL_NAME"
echo " ctx-size : $CTX tokens"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo " Add to ~/.config/opencode/config.json:"
echo ""
echo ' "provider": {'
echo '   "local-ai": {'
echo '     "npm": "@ai-sdk/openai-compatible",'
echo '     "name": "local-ai",'
echo '     "options": {'
echo '       "baseURL": "http://127.0.0.1:8080/v1"'
echo '     },'
echo '     "models": {'
echo "       \"$MODEL_NAME\": {"
echo "         \"name\": \"$MODEL_NAME\","
echo "         \"limit\": { \"context\": $CTX, \"input\": $CTX, \"output\": $OUTPUT }"
echo '       }'
echo '     }'
echo '   }'
echo ' },'
echo ' "compaction": {'
echo '   "auto": true,'
echo '   "prune": true,'
echo "   \"reserved\": $RESERVED"
echo ' },'
echo ' "mcp": {'
echo '   "local-ai": {'
echo '     "type": "local",'
echo "     \"command\": [\"$VENV/bin/python\", \"$DIR/mcp_server.py\"],"
echo '     "enabled": true'
echo '   }'
echo ' }'
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo " MCP tools: python, bash, search, read,"
echo "            write, ls, rag_search, rag_insert"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Press Ctrl+C to stop."
echo ""

# free port 8080 if already in use
if lsof -i :8080 -sTCP:LISTEN -t &>/dev/null; then
  echo "==> Port 8080 busy — killing existing process..."
  lsof -ti :8080 | xargs kill -9 2>/dev/null || true
  sleep 1
fi

cleanup() {
  [ -n "$MCP_PID" ] && kill "$MCP_PID" 2>/dev/null
}
trap cleanup EXIT INT TERM

bash "$DIR/scripts/start_server.sh" "$MODEL_PATH"
