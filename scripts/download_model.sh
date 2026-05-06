#!/usr/bin/env bash
TARGET="${1:-main}"
MODELS_DIR="$HOME/Akse/AI/local-ai/models"
mkdir -p "$MODELS_DIR"

download() {
  local url="$1"
  local filename="$2"
  echo "Downloading $filename..."
  curl -L --progress-bar -o "$MODELS_DIR/$filename" "$url"
  echo "Saved: $MODELS_DIR/$filename"
}

case "$TARGET" in
  main)
    # Qwen3-8B Q4_K_M — 5.2GB, best balance
    download \
      "https://huggingface.co/bartowski/Qwen3-8B-GGUF/resolve/main/Qwen3-8B-Q4_K_M.gguf" \
      "qwen3-8b-q4_k_m.gguf"
    ;;
  fast)
    # Qwen3-4B Q4_K_M — 2.8GB, faster
    download \
      "https://huggingface.co/bartowski/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q4_K_M.gguf" \
      "qwen3-4b-q4_k_m.gguf"
    ;;
  embed)
    # nomic-embed-text-v1.5 — 274MB, local embeddings
    download \
      "https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF/resolve/main/nomic-embed-text-v1.5.Q8_0.gguf" \
      "nomic-embed-text-v1.5.Q8_0.gguf"
    ;;
  *)
    echo "Usage: $0 [main|fast|embed]"
    exit 1
    ;;
esac
