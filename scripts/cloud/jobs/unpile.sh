#!/usr/bin/env bash
# Unpile a 3-garment pile (separate, then spread each item). Default: hybrid
# simulator with Newton cloth. Extra job args go to scripts/run_unpile_demo.py.
set -uo pipefail
OUT="$1"; shift
python3 scripts/run_unpile_demo.py --physics newton --out "$OUT" "$@"
