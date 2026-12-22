#!/usr/bin/env bash
# Pack the source tree. Excludes build outputs, caches, and downloaded models.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/dist/torrentai-source.tar.gz}"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/torrentai" "$(dirname "$OUT")"
tar -C "$ROOT" \
  --exclude='./target' \
  --exclude='./dist' \
  --exclude='./artifacts' \
  --exclude='./.git' \
  --exclude='*.gguf' \
  --exclude='*.gguf.partial' \
  --exclude='./.torrentai' \
  --exclude='./models' \
  --exclude='./torrentai-data' \
  --exclude='identity.key' \
  --exclude='*.key' \
  --exclude='torrentai.toml' \
  --exclude='*.log' \
  -cf - . | tar -C "$STAGE/torrentai" -xf -
tar -C "$STAGE" -czf "$OUT" torrentai
echo "wrote $OUT"
