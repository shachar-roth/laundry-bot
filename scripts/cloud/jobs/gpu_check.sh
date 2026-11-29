#!/usr/bin/env bash
# First job on a new kind of machine: does everything work, and how fast is it?
#   1. GPU visible to Warp, 2. GPU rendering (EGL) of the pile camera,
#   3. Newton cloth-pile benchmark with real cloth-cloth contact (1, 16, 64 piles),
#   4. one of our existing fold demos end to end (CPU physics, GPU rendering).
# Every step runs even if an earlier one fails; the job fails if any step did.
set -uo pipefail
OUT="$1"
failed=()
step() { local name="$1"; shift; echo "=== $name"; "$@" || { echo "!!! step failed: $name"; failed+=("$name"); }; }

step "warp sees the GPU" python3 -c "import warp as wp; wp.config.quiet=True; wp.init(); d=[str(x) for x in wp.get_devices()]; print('warp devices:', d); assert any(x.startswith('cuda') for x in d)"
step "GPU rendering" bash -c "python3 scripts/cloud/render_check.py > '$OUT/render_check.json' && cat '$OUT/render_check.json'"
for piles in 1 16 64; do
    step "newton bench $piles piles" python3 scripts/cloud/newton_cloth_bench.py --device cuda --piles "$piles" --seconds 3 --out "$OUT/newton_bench.jsonl"
done
step "towel fold demo" python3 scripts/run_fold_demo.py --garment towel --fast --seed 1 --out "$OUT/towel_fold"

if [ ${#failed[@]} -gt 0 ]; then echo "FAILED STEPS: ${failed[*]}"; exit 1; fi
echo "all steps passed"
