#!/usr/bin/env bash
# Phase 1: the 3-garment pile in Newton (real cloth-cloth contact), material and
# friction variants side by side, compared with the MuJoCo pile.
#   job args are passed to the Python job, e.g. --seed 3 --frictions 0.8
set -uo pipefail
OUT="$1"; shift
python3 -m laundrybot.newtonsim.pile_job --out "$OUT" "$@"
