#!/usr/bin/env bash
# Does pre-compiling Warp kernels without a GPU (as GitHub's image build would)
# save compile time on a GPU machine? Compares three starts of the same bench:
#   cold  - empty cache, everything compiles
#   warm  - second run, same cache (best possible case)
#   aot   - fresh cache filled only by warp_precompile.py with the GPU hidden
set -uo pipefail
OUT="$1"
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
echo "GPU compute capability: $ARCH"
bench() { python3 scripts/cloud/newton_cloth_bench.py --device cuda --piles 1 --seconds 1 --verbose; }

WARP_CACHE_PATH=/tmp/wc_cold bench > "$OUT/cold.log" 2>&1
WARP_CACHE_PATH=/tmp/wc_cold bench > "$OUT/warm.log" 2>&1
# only the modules the cold run actually loaded on the GPU (compiling all of Newton takes > 20 min)
grep -oE "Module \S+ \S+ load on device 'cuda" "$OUT/cold.log" | awk '{print $2}' | sort -u > "$OUT/gpu_modules.txt"
echo "GPU modules used: $(wc -l < "$OUT/gpu_modules.txt")"
start=$(date +%s)
WARP_CACHE_PATH=/tmp/wc_aot CUDA_VISIBLE_DEVICES="" python3 scripts/cloud/warp_precompile.py --arch "$ARCH" --modules-from "$OUT/gpu_modules.txt" > "$OUT/precompile.log" 2>&1
echo "precompile took $(( $(date +%s) - start )) s (GPU hidden, like a build machine)"
WARP_CACHE_PATH=/tmp/wc_aot bench > "$OUT/aot.log" 2>&1

python3 - "$OUT" <<'PY'
import json, re, sys, pathlib
out = pathlib.Path(sys.argv[1])
res = {}
for name in ["cold", "warm", "aot"]:
    text = (out / f"{name}.log").read_text()
    gpu = re.findall(r"Module (\S+) \S+ load on device 'cuda:0' took ([\d.]+) ms\s+\((compiled|cached)\)", text)
    cpu = re.findall(r"load on device 'cpu' took [\d.]+ ms\s+\((compiled|cached)\)", text)
    last = [l for l in text.splitlines() if l.startswith("{")]
    bench = json.loads(last[-1]) if last else {}
    res[name] = {
        "setup_seconds": bench.get("setup_seconds"),
        "gpu_modules_compiled": sum(1 for g in gpu if g[2] == "compiled"),
        "gpu_modules_cached": sum(1 for g in gpu if g[2] == "cached"),
        "gpu_compile_ms": round(sum(float(g[1]) for g in gpu if g[2] == "compiled")),
        "cpu_modules_compiled": cpu.count("compiled"),
        "still_compiled_on_gpu": [g[0] for g in gpu if g[2] == "compiled"][:12],
    }
pre = [l for l in (out / "precompile.log").read_text().splitlines() if l.startswith("{")]
res["precompile"] = json.loads(pre[-1]) if pre else (out / "precompile.log").read_text()[-1500:]
json.dump(res, open(out / "warp_cache_experiment.json", "w"), indent=2)
print(json.dumps(res, indent=2))
PY
du -sh /tmp/wc_cold /tmp/wc_aot
