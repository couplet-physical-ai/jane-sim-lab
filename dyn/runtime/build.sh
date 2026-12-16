#!/usr/bin/env bash
# Build the compiled reflexes with cargo (or a staged toolchain + vendored registry via DYN_ENV, as jane-hegemon's
# night/jlbuild.py does for Jane's library), for this machine, and install lib/jldyn_rs.abi3.so (the pyo3 class + the C ABI in one object).
# Also runs the workspace tests. Usage: timeout 1200 nice -n 15 bash build.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# optional toolchain env (e.g. a staged Rust toolchain + vendored registry for offline builds): DYN_ENV=<file>
OFFLINE=""
if [ -n "${DYN_ENV:-}" ]; then source "$DYN_ENV"; OFFLINE="--offline"; fi
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HERE/crates/target}
unset RUSTUP_TOOLCHAIN
cd "$HERE/crates"
timeout 900 cargo build --release $OFFLINE -p jl-dyn-py
timeout 900 cargo test $OFFLINE -p jl-dyn-abi -p jl-dyn-core -p jl-dyn-examples 2>&1 | grep -E '^test result|FAILED|panicked' || true
mkdir -p "$HERE/lib"
cp "$CARGO_TARGET_DIR/release/libjldyn_rs.so" "$HERE/lib/jldyn_rs.abi3.so"
echo "installed $HERE/lib/jldyn_rs.abi3.so"
