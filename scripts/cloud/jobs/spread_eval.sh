#!/usr/bin/env bash
# Compare flattening strategies on crumpled garments (Newton cloth, hybrid sim).
# Job args go to scripts/spread_eval.py, e.g. --seeds 0 1 2 3 --strategies edge
set -uo pipefail
OUT="$1"; shift
python3 scripts/spread_eval.py --out "$OUT" "$@"
rm -rf "$OUT/_crumples"
