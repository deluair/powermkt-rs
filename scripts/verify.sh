#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Checking zero .github/workflows files exist..."
if [ -d ".github/workflows" ] && [ -n "$(find .github/workflows -type f 2>/dev/null)" ]; then
  echo "ERROR: .github/workflows files are forbidden; CI must remain 100% local."
  find .github/workflows -type f
  exit 1
fi

echo "[2/4] Running cargo fmt --all -- --check..."
cargo fmt --all -- --check

echo "[3/4] Running cargo clippy --workspace --all-targets -- -D warnings..."
cargo clippy --workspace --all-targets -- -D warnings

echo "[4/4] Running cargo test --workspace --release..."
cargo test --workspace --release

echo "ALL LOCAL VERIFICATION GATES PASSED."
