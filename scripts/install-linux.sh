#!/usr/bin/env bash
# Install TorrentAI on a Linux x86_64 machine.
set -euo pipefail

PREFIX="${PREFIX:-$HOME/.local/torrentai}"
DATA_DIR="${DATA_DIR:-$PREFIX/data}"
BIN_SRC="${1:-}"
ROLE="${ROLE:-both}"
COORDINATOR="${COORDINATOR:-}"
NODEMON="${NODEMON:-$COORDINATOR}"
NAME="${NAME:-}"
DOWNLOAD_MODELS="${DOWNLOAD_MODELS:-0}"

if [[ -z "$BIN_SRC" ]]; then
  echo "usage: $0 /path/to/torrentai-linux-x86_64" >&2
  exit 1
fi

mkdir -p "$PREFIX" "$DATA_DIR"
install -m 0755 "$BIN_SRC" "$PREFIX/torrentai"

INIT_ARGS=(init --data-dir "$DATA_DIR" --role "$ROLE" --cpu-seed)
if [[ -n "$NAME" ]]; then
  INIT_ARGS+=(--name "$NAME")
fi
if [[ -n "$COORDINATOR" ]]; then
  INIT_ARGS+=(--coordinator "$COORDINATOR")
  INIT_ARGS+=(--nodemon "$NODEMON")
else
  INIT_ARGS+=(--machine loopback)
fi

"$PREFIX/torrentai" "${INIT_ARGS[@]}"
"$PREFIX/torrentai" --config "$DATA_DIR/torrentai.toml" runtime install
"$PREFIX/torrentai" --config "$DATA_DIR/torrentai.toml" models install-fixture

if [[ "$DOWNLOAD_MODELS" == "1" ]]; then
  "$PREFIX/torrentai" --config "$DATA_DIR/torrentai.toml" models download --role parser
fi

cat <<EOF
Installed $PREFIX/torrentai
Config $DATA_DIR/torrentai.toml

Start:
  $PREFIX/torrentai --config $DATA_DIR/torrentai.toml node

Trust a peer after you have its Ed25519 key:
  $PREFIX/torrentai --config $DATA_DIR/torrentai.toml trust <ed25519-hex>

Uninstall:
  rm -rf "$PREFIX"
EOF
