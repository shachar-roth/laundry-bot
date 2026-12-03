#!/usr/bin/env bash
# GPU timing of the cloth step with the rod parked / touching the cloth.
set -uo pipefail
OUT="$1"; shift
python3 scripts/cloud/rod_bench.py 2>&1 | grep -v "^Module" | tee "$OUT/rod_bench.txt"
