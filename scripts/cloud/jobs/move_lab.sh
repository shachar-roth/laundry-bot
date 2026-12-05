#!/usr/bin/env bash
# Move lab: every fold-fix move from the same saved states, with oracle recognition.
# Job args go to scripts/move_lab.py, e.g. --random 24 --standard 0 --moves peel tuck-any rod-over
set -uo pipefail
OUT="$1"; shift
python3 scripts/move_lab.py --out "$OUT" "$@"
rm -rf "$OUT/_crumples"
