#!/usr/bin/env bash
# Side-by-side spreading data: several edges tried from the same garment state.
# Job args go to scripts/spread_branch.py, e.g. --seed-range 40 45 --picks 0 1 2 3 4 5 0
set -uo pipefail
OUT="$1"; shift
python3 scripts/spread_branch.py --out "$OUT" "$@"
rm -rf "$OUT/_crumples"
