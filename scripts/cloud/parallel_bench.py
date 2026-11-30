#!/usr/bin/env python
"""How many sims can one GPU machine run at once, and does NVIDIA MPS help?

Runs N copies of a real spreading sim side by side (each from a saved garment
state, for a fixed number of simulated seconds) and reports total simulated
seconds per wall second, for each config such as off:8 (MPS off, 8 sims) or
on:16. Without MPS a GPU runs one process's kernels at a time; MPS lets
small kernels from many processes share it.

    python scripts/cloud/parallel_bench.py --out out --states-run 20261130-164218-spread_branch --configs off:1 off:8 on:8 on:16
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def mps(on: bool, env: dict) -> bool:
    if on:
        for d in (env["CUDA_MPS_PIPE_DIRECTORY"], env["CUDA_MPS_LOG_DIRECTORY"]):
            os.makedirs(d, exist_ok=True)
        r = subprocess.run(["nvidia-cuda-mps-control", "-d"], env=env, capture_output=True, text=True)
        print(f"MPS start: exit {r.returncode} {r.stdout.strip()} {r.stderr.strip()}", flush=True)
        time.sleep(2)
        return r.returncode == 0
    subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", env=env, capture_output=True, text=True)
    time.sleep(2)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--states-run", required=True, help="results run whose states/ to start from")
    ap.add_argument("--configs", nargs="+", default=["off:1", "off:8", "on:8", "off:16", "on:16", "on:32"])
    ap.add_argument("--sim-seconds", type=float, default=40.0)
    args = ap.parse_args()
    from huggingface_hub import snapshot_download

    local = Path(snapshot_download(os.environ["HF_REPO"], repo_type="dataset",
                                   allow_patterns=[f"runs/{args.states_run}/states/*.npz"], local_dir="/tmp/bench_states"))
    states = sorted((local / "runs" / args.states_run / "states").glob("*_after0.npz"))
    print(f"{len(states)} start states", flush=True)
    env = {**os.environ, "CUDA_MPS_PIPE_DIRECTORY": "/tmp/mps-pipe", "CUDA_MPS_LOG_DIRECTORY": "/tmp/mps-log"}
    results = []
    for cfg in args.configs:
        mode, n = cfg.split(":")
        n = int(n)
        if mode == "on" and not mps(True, env):
            results.append({"config": cfg, "error": "MPS would not start"})
            continue
        runs = args.out / cfg.replace(":", "_")
        runs.mkdir(parents=True, exist_ok=True)
        procs, t0 = [], time.time()
        for k in range(n):
            st = states[k % len(states)]
            item, seed = st.name.split("_")[0], int(st.name.split("_")[1][1:])
            cmd = [sys.executable, "-m", "laundrybot.eval.spread_run", "--item", item, "--seed", str(seed), "--strategy", "edge",
                   "--spreads", "1", "--max-attempts", "1", "--max-time", str(args.sim_seconds), "--start-state", str(st),
                   "--no-images", "--tag", f"b{k}", "--out", str(runs)]
            procs.append(subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(runs / f"b{k}.log", "w"), stderr=subprocess.STDOUT))
        codes = [p.wait() for p in procs]
        wall = time.time() - t0
        if mode == "on":
            mps(False, env)
        res = [json.loads((runs / f"b{k}.json").read_text()) for k in range(n) if (runs / f"b{k}.json").exists()]
        sim = sum(r["sim_seconds"] for r in res)
        brk = {key: round(sum(r["wall_breakdown"][key] for r in res) / max(1, len(res)), 1) for key in ("physics", "render", "perceive", "brain")}
        row = {"config": cfg, "sims": n, "ok": len(res), "failed": sum(c != 0 for c in codes), "wall_s": round(wall, 1),
               "sim_s_per_wall_s": round(sim / wall, 3), "per_sim_wall_s": round(wall, 1),
               "mean_breakdown_s": brk}
        print(json.dumps(row), flush=True)
        results.append(row)
        (args.out / "bench.json").write_text(json.dumps(results, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
