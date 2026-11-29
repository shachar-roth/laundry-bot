#!/usr/bin/env python
"""Replay saved garment states up to the first edge choice and save what the
robots saw then (wrist height map, outline, candidate edges): the inputs for
an image-based edge scorer, for branch data collected before spread_run had
--dump-decision.

    python scripts/replay_decisions.py --states data/spread_states --out results/
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", type=Path, default=ROOT / "data" / "spread_states")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    states = sorted(args.states.rglob("*.npz"))
    t0 = time.time()

    def run(st: Path):
        rel = st.relative_to(args.states).with_suffix("")
        item, seed = st.stem.split("_")[0], st.stem.split("_")[1][1:]
        dump = args.out / "decisions" / f"{rel}.npz"
        log = args.out / "logs" / f"{rel}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "laundrybot.eval.spread_run", "--item", item, "--seed", seed, "--strategy", "edge",
               "--force-pick", "0", "--start-state", str(st), "--decision-only", "--dump-decision", str(dump), "--no-images",
               "--max-time", "120", "--tag", st.stem, "--out", str(args.out / "trials" / rel.parent)]
        for _ in range(2):
            with open(log, "w") as f:
                subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
            if dump.exists():
                break
        print(f"[{time.time() - t0:5.0f}s] {rel}: {'ok' if dump.exists() else 'FAILED'}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(run, states))
    print(f"done: {sum(1 for _ in (args.out / 'decisions').rglob('*.npz'))} of {len(states)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
