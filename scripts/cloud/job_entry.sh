#!/usr/bin/env bash
# Runs on the GPU machine after bootstrap: one job, results to the Hugging Face
# dataset under runs/<RUN_ID>/, then the machine tries to delete itself (the
# launcher deletes it too - this is the backstop).
#
# Env: RUN_ID, JOB, JOB_ARGS, HF_REPO, HF_TOKEN, MAX_MINUTES, RUNPOD_POD_ID
set -uo pipefail
OUT=/workspace/out
mkdir -p "$OUT"
note() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/log.txt"; }

if [ -n "${EXTRA_PIP:-}" ]; then  # try package changes without rebuilding the image
    note "installing extra packages: $EXTRA_PIP"
    # shellcheck disable=SC2086
    if command -v uv > /dev/null; then uv pip install $EXTRA_PIP >> "$OUT/log.txt" 2>&1; else pip install -q $EXTRA_PIP >> "$OUT/log.txt" 2>&1; fi \
        || note "extra package install FAILED"
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$OUT/gpu.txt" 2>&1 || true
note "gpu: $(cat "$OUT/gpu.txt")"
# What the machine really has (a container may see fewer cores than the host).
CORES=$(nproc)
# a container's CPU share is a quota (cpu.max: "quota period"); nproc shows the whole host
QUOTA=$(awk '$1 != "max" { printf "%d", $1 / $2 }' /sys/fs/cgroup/cpu.max 2> /dev/null \
        || awk -v p="$(cat /sys/fs/cgroup/cpu/cpu.cfs_period_us 2> /dev/null)" '$1 > 0 && p > 0 { printf "%d", $1 / p }' /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2> /dev/null)
[ -n "$QUOTA" ] && [ "$QUOTA" -gt 0 ] && [ "$QUOTA" -lt "$CORES" ] && CORES=$QUOTA
MEM_GB=$(awk '/MemTotal/ {print int($2 / 1048576)}' /proc/meminfo)
LIMIT_GB=$(awk '{ if ($1 != "max" && $1 < 2^50) print int($1 / 2^30) }' /sys/fs/cgroup/memory.max 2> /dev/null)
[ -n "$LIMIT_GB" ] && [ "$LIMIT_GB" -lt "$MEM_GB" ] && MEM_GB=$LIMIT_GB
note "cpu: $CORES cores ($(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)), ${MEM_GB} GB RAM"
# NVIDIA MPS lets many processes' small GPU kernels run at once; without it the
# GPU time-slices between processes. Measured 2026-11-30 (RTX A4500, 5 cores):
# 8 sims 0.79 -> 3.5 simulated s per wall s, 16 sims 0.75 -> 4.5. USE_MPS=0 turns it off.
MPS=0
if [ "${USE_MPS:-1}" != 0 ] && command -v nvidia-cuda-mps-control > /dev/null; then
    export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log
    mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
    nvidia-cuda-mps-control -d && MPS=1 && note "MPS on"
fi
# "--workers auto": sims at once. With MPS ~3 per core (they mostly wait on the
# GPU); also <= RAM/3 GB, <= GPU memory - 2 GB (a sim grows to ~1.2 GB) and <= 16:
# 13-16 sims ran well; 20 on an RTX 4090 (GPU memory full) were ~4x slower per machine.
VRAM_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2> /dev/null | head -1 | awk '{print int($1 / 1024)}')
if [ "$MPS" = 1 ]; then AUTO_WORKERS=$(( 3 * CORES )); else AUTO_WORKERS=$(( CORES > 2 ? CORES - 1 : 1 )); fi
[ $(( MEM_GB / 3 )) -lt "$AUTO_WORKERS" ] && AUTO_WORKERS=$(( MEM_GB / 3 ))
[ -n "$VRAM_GB" ] && [ $(( VRAM_GB - 2 )) -lt "$AUTO_WORKERS" ] && AUTO_WORKERS=$(( VRAM_GB - 2 ))
[ "$AUTO_WORKERS" -gt 16 ] && AUTO_WORKERS=16
[ "$AUTO_WORKERS" -lt 1 ] && AUTO_WORKERS=1
JOB_ARGS="${JOB_ARGS//--workers auto/--workers $AUTO_WORKERS}"
# Every minute: CPU busy %, load, GPU busy %, GPU memory - to see what limits a job.
( prev=$(awk '/^cpu / {print $2+$3+$4+$6+$7+$8, $5}' /proc/stat)
  while sleep 60; do
      cur=$(awk '/^cpu / {print $2+$3+$4+$6+$7+$8, $5}' /proc/stat)
      cpu=$(echo "$prev $cur" | awk '{b=$3-$1; i=$4-$2; printf "%.0f", (b+i) ? 100*b/(b+i) : 0}')
      gpu=$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2> /dev/null | tr -d ' ')
      echo "$(date -u +%H:%M:%S) cpu=${cpu}% load=$(cut -d' ' -f1 /proc/loadavg) gpu,mem_mb=${gpu}" >> "$OUT/util.txt"
      prev=$cur
  done ) &
util_pid=$!
# Shared Warp kernel cache: compiled GPU code for this GPU generation, kept in
# the Hugging Face dataset. Download what earlier machines compiled; upload
# anything new at the end. Keyed by Warp + Newton version and GPU generation.
CACHE_KEY=$(python3 -c "
import subprocess, warp, newton
arch = subprocess.run(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'], capture_output=True, text=True).stdout.split()[0].replace('.', '')
print(f'warp-cache/v2-gpu-only/warp-{warp.__version__}-newton-{newton.__version__}-sm{arch}.tar.gz')" 2>/dev/null || true)
WARP_DIR="${WARP_CACHE_PATH:-$HOME/.cache/warp}"
mkdir -p "$WARP_DIR"
if [ -n "$CACHE_KEY" ]; then
    python3 - "$CACHE_KEY" "$WARP_DIR" <<'PY' && note "warp cache: downloaded $CACHE_KEY" || note "warp cache: none yet for $CACHE_KEY"
import os, sys, tarfile
from huggingface_hub import hf_hub_download
path = hf_hub_download(os.environ["HF_REPO"], sys.argv[1], repo_type="dataset")
with tarfile.open(path) as t:
    t.extractall(sys.argv[2], filter="data")
PY
fi
# GPU code only: CPU code (.o) is tuned to the exact processor (-march=native)
# and could crash on another machine, so each machine keeps its own.
gpu_files() { find "$WARP_DIR" -type f \( -name '*.cubin' -o -name '*.meta' \) | wc -l; }
cache_files_before=$(gpu_files)

# Upload partial results every PARTIAL_MINUTES while the job runs, so a machine
# that is killed (e.g. the RunPod balance ran out) still leaves its data behind.
# DONE.json is only written at the end, so the launcher can tell the difference.
upload_partial() {
    python3 - <<'PY' > /dev/null 2>&1 || note "partial upload failed"
import os
from huggingface_hub import upload_folder
upload_folder(repo_id=os.environ["HF_REPO"], repo_type="dataset", folder_path="/workspace/out",
              path_in_repo=f"runs/{os.environ['RUN_ID']}", commit_message=f"run {os.environ['RUN_ID']} (partial)",
              ignore_patterns=["_*", "_*/**", "**/_*/**", "DONE.json"])
PY
}
( while sleep "$(( ${PARTIAL_MINUTES:-15} * 60 ))"; do upload_partial; done ) &
partial_pid=$!

note "job $JOB (${JOB_ARGS:-no args}), limit ${MAX_MINUTES} min"
start=$(date +%s)
# shellcheck disable=SC2086
timeout "${MAX_MINUTES}m" bash "scripts/cloud/jobs/${JOB}.sh" "$OUT" ${JOB_ARGS:-} >> "$OUT/log.txt" 2>&1
code=$?
kill "$partial_pid" "$util_pid" 2> /dev/null; wait "$partial_pid" "$util_pid" 2> /dev/null
[ "$MPS" = 1 ] && echo quit | nvidia-cuda-mps-control
[ "$code" = 124 ] && note "job hit the ${MAX_MINUTES} min limit"
note "job finished with exit code $code after $(( $(date +%s) - start )) s"
python3 - "$code" "$(( $(date +%s) - start ))" <<'PY'
import json, os, sys
gpu = open("/workspace/out/gpu.txt").read().strip()
json.dump({"exit_code": int(sys.argv[1]), "seconds": int(sys.argv[2]), "gpu": gpu,
           "self_delete_key_present": bool(os.environ.get("RUNPOD_API_KEY"))},
          open("/workspace/out/DONE.json", "w"))
PY
cache_files_after=$(gpu_files)
if [ -n "$CACHE_KEY" ] && [ "$cache_files_after" -gt "$cache_files_before" ]; then
    note "warp cache: $((cache_files_after - cache_files_before)) new files, uploading $CACHE_KEY"
    (cd "$WARP_DIR" && find . -type f \( -name '*.cubin' -o -name '*.meta' \) -print0 | tar --null -czf /tmp/warp-cache.tar.gz -T -) && python3 - "$CACHE_KEY" <<'PY' || note "warp cache upload failed"
import os, sys
from huggingface_hub import upload_file
upload_file(path_or_fileobj="/tmp/warp-cache.tar.gz", path_in_repo=sys.argv[1], repo_id=os.environ["HF_REPO"],
            repo_type="dataset", commit_message=f"warp cache {sys.argv[1]}")
PY
fi
python3 - <<'PY' || note "upload to Hugging Face failed"
import os
from huggingface_hub import upload_folder
upload_folder(repo_id=os.environ["HF_REPO"], repo_type="dataset", folder_path="/workspace/out",
              path_in_repo=f"runs/{os.environ['RUN_ID']}", commit_message=f"run {os.environ['RUN_ID']} ({os.environ['JOB']})")
PY
note "results uploaded to $HF_REPO/runs/$RUN_ID"

# Backstop: delete this machine. RunPod may or may not give the machine a key
# for this; the gpu_check job reports which.
if [ -n "${RUNPOD_API_KEY:-}" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    curl -s -X DELETE -H "Authorization: Bearer ${RUNPOD_API_KEY}" "https://api.runpod.io/v2/pods/${RUNPOD_POD_ID}" > /dev/null || true
fi
sleep 3600  # if still alive, the launcher (or the next launcher run) deletes it
