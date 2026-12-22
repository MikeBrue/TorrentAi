#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
mkdir -p dist
cargo build --release --target x86_64-unknown-linux-musl
cargo build --release --target x86_64-pc-windows-gnu
cp target/x86_64-unknown-linux-musl/release/torrentai dist/torrentai-linux-x86_64
cp target/x86_64-pc-windows-gnu/release/torrentai.exe dist/torrentai-windows-x86_64.exe
cp scripts/install-linux.sh scripts/install-windows.ps1 scripts/uninstall-linux.sh dist/
chmod +x dist/torrentai-linux-x86_64 dist/install-linux.sh dist/uninstall-linux.sh
(
  cd dist
  sha256sum torrentai-linux-x86_64 torrentai-windows-x86_64.exe install-linux.sh install-windows.ps1 uninstall-linux.sh > SHA256SUMS
)
echo "wrote dist binaries, install scripts, and dist/SHA256SUMS"
