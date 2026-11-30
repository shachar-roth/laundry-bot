#!/usr/bin/env bash
# How many sims at once per GPU machine, with and without NVIDIA MPS.
# Job args go to scripts/cloud/parallel_bench.py, e.g. --states-run <run> --configs off:1 off:8 on:8
set -uo pipefail
OUT="$1"; shift
command -v nvidia-cuda-mps-control > /dev/null && echo "MPS control: $(command -v nvidia-cuda-mps-control)" || echo "no nvidia-cuda-mps-control on this machine"
python3 scripts/cloud/parallel_bench.py --out "$OUT" "$@"
