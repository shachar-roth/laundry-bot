#!/usr/bin/env bash
# Save the edge-choice inputs (height map, outline, candidates) for saved garment states.
set -uo pipefail
OUT="$1"; shift
python3 scripts/replay_decisions.py --out "$OUT" "$@"
