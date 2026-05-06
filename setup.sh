#!/usr/bin/env bash
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
VENV="$DIR/.venv"

echo "==> Creating venv..."
python3 -m venv "$VENV"

echo "==> Installing deps..."
"$VENV/bin/pip" install --upgrade pip -q
"$VENV/bin/pip" install -r "$DIR/requirements.txt" -q

echo ""
echo "Setup done."
echo ""
echo "Next steps:"
echo "  1. Download model : ./run.sh browse"
echo "  2. Run agent      : ./run.sh"
