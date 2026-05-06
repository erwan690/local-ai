#!/usr/bin/env bash
# Separate llama.cpp server for embeddings — nomic-embed-text-v1.5
EMBED_MODEL="${1:-$HOME/Akse/AI/local-ai/models/nomic-embed-text-v1.5.Q8_0.gguf}"

if [ ! -f "$EMBED_MODEL" ]; then
  echo "Embed model not found: $EMBED_MODEL"
  echo "Download with: scripts/download_model.sh embed"
  exit 1
fi

llama-server \
  --model "$EMBED_MODEL" \
  --host 127.0.0.1 \
  --port 8081 \
  --n-gpu-layers 99 \
  --ctx-size 2048 \
  --batch-size 512 \
  --ubatch-size 256 \
  --threads 2 \
  --threads-http 1 \
  --embeddings \
  --mlock
