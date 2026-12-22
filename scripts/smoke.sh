#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="${1:-$ROOT/target/release/torrentai}"
if [[ ! -x "$BIN" ]]; then
  BIN="$ROOT/target/debug/torrentai"
fi
"$BIN" smoke --two-node
