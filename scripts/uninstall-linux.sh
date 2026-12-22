#!/usr/bin/env bash
set -euo pipefail
PREFIX="${PREFIX:-$HOME/.local/torrentai}"
rm -rf "$PREFIX"
echo "removed $PREFIX"
