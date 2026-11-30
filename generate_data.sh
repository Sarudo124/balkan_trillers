#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
cargo build --release --offline --manifest-path "$ROOT/data_generator/Cargo.toml"
exec "$ROOT/data_generator/target/release/generate-data" "$@"
