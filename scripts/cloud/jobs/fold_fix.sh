#!/usr/bin/env bash
# Fold-fix test bed: garments with one known fold, robots fix it with the rod.
# Job args go to scripts/fold_fix_eval.py, e.g. --seeds 0 1 --video
set -uo pipefail
OUT="$1"; shift
python3 scripts/fold_fix_eval.py --out "$OUT" "$@"
