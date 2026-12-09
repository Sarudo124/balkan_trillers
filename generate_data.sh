#!/usr/bin/env bash
# Erzeugt data/training und data/test fürs Training:
#   1. Rust-Generator: WAV + labels.jsonl + vocab.txt (AT_-Tokens, 13 Varianten)
#   2. audio_to_vectors.py: Spektrogramm-Vektoren (features/*.npy) + dataset.jsonl
# Beispiel:  bash generate_data.sh -training_data 20000 -test_data 1000
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"

cargo build --release --offline --manifest-path "$ROOT/data_generator/Cargo.toml"
"$ROOT/data_generator/target/release/generate-data" "$@"

case " $* " in *" --help "*) exit 0 ;; esac
for split in training test; do
    if [ -s "data/$split/labels.jsonl" ]; then
        "$PYTHON" audio_to_vectors.py "data/$split"
    fi
done
