#!/usr/bin/env python
"""Collect side-by-side spreading data: from the very same garment state, try
several different edges (one spread each) and measure how much flat area each
one gains. This compares edges directly; a normal trial only ever sees one
edge per state, and the state (how crumpled the garment already is) swamps
the effect of the choice.

States: each crumple, plus the garment after each spread of one normal 'edge'
run (saved cloth positions). The robots start fresh for every branch; the
cloth is not touched before the first grasp, so all branches of a state face
the same garment.

    python scripts/spread_branch.py --out results/ --seed-range 40 45 --picks 0 1 2 3 4 5 0 --rollout 2

Writes branches.json (one row per branch) and summary.md.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = [sys.executable, "-m", "laundrybot.eval.spread_run"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--items", nargs="+", default=["towel", "shirt", "pants"])
    ap.add_argument("--seed-range", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"))
    ap.add_argument("--picks", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5, 0],
                    help="candidate ranks to try from each state; a repeated rank measures the sim's noise")
    ap.add_argument("--rollout", type=int, default=2, help="spreads in the run that makes the later states")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out, trials, states = args.out, args.out / "trials", args.out / "states"
    for d in (trials, states):
        d.mkdir(parents=True, exist_ok=True)
    cases = [(i, s) for i in args.items for s in range(args.seed_range[0], args.seed_range[1] + 1)]
    t0 = time.time()
    say = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)

    def call(cmd, log):
        with open(log, "w") as f:
            return subprocess.run(RUN + cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode

    def prepare(case):
        item, seed = case
        call(["--item", item, "--seed", str(seed), "--prepare", "--out", str(trials)], out / f"prep_{item}_s{seed}.log")
        crumple = out / "_crumples" / f"newton_pile_{item}_seed{seed}.npz"
        if crumple.exists():
            shutil.copy(crumple, states / f"{item}_s{seed}_after0.npz")

    def rollout(case):
        item, seed = case
        start = states / f"{item}_s{seed}_after0.npz"
        if not start.exists():
            return
        call(["--item", item, "--seed", str(seed), "--strategy", "edge", "--spreads", str(args.rollout), "--no-images",
              "--start-state", str(start),
              "--tag", f"{item}_s{seed}", "--save-states", str(states), "--out", str(trials / "rollouts")],
             out / f"rollout_{item}_s{seed}.log")

    def branch(job):
        state, rank, rep = job
        item, seed = state.name.split("_")[0], int(state.name.split("_")[1][1:])
        tag = f"{state.stem}_p{rank}_r{rep}"
        cmd = ["--item", item, "--seed", str(seed), "--strategy", "edge", "--force-pick", str(rank), "--spreads", "1",
                     "--max-attempts", "1", "--max-time", "250", "--start-state", str(state), "--no-images", "--tag", tag, "--out", str(trials),
               "--dump-decision", str(out / "decisions" / f"{tag}.npz")]
        code = call(cmd, out / f"{tag}.log")
        f = trials / f"{tag}.json"
        if not f.exists():  # e.g. a rare EGL render error: try once more
            code = call(cmd, out / f"{tag}.log")
        if not f.exists():
            say(f"{tag}: failed (exit {code})")
            return None
        r = json.loads(f.read_text())
        s = next((s for s in r.get("samples", []) if "gain" in s and s.get("features")), None)
        if s is None:
            say(f"{tag}: no spread ({r.get('error')})")
            return None
        say(f"{tag}: pick {s['pick']} of {s['candidates']}: {s['before']} -> {s['after']}")
        return {"state": state.stem, "item": item, "seed": seed, "rank": rank, "rep": rep, "pick": s["pick"],
                "candidates": s["candidates"], "before": s["before"], "after": s["after"], "gain": s["gain"],
                "error": r.get("error"),
                "features": s["features"], "probe": s.get("probe")}

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(prepare, cases))
        say("crumples ready")
        if args.rollout > 0:
            list(pool.map(rollout, cases))
            say("rollouts done")
        reps = defaultdict(int)
        picks = []
        for k in args.picks:
            picks.append((k, reps[k]))
            reps[k] += 1
        jobs = [(st, k, rep) for st in sorted(states.glob("*.npz")) for k, rep in picks]
        say(f"{len(jobs)} branches from {len(jobs) // len(picks)} states")
        rows = [r for r in pool.map(branch, jobs) if r]
    (out / "branches.json").write_text(json.dumps(rows, indent=1))

    by_state = defaultdict(list)
    for r in rows:
        by_state[r["state"]].append(r)
    noise, spread, hand, best, mean = [], [], [], [], []
    for st, rs in by_state.items():
        g = {}
        for r in rs:
            g.setdefault(r["pick"], []).append(r["gain"])
        noise += [abs(v[0] - v[1]) for v in g.values() if len(v) > 1]
        if len(g) >= 2 and 0 in g:
            m = {k: float(np.mean(v)) for k, v in g.items()}
            spread.append(float(np.std(list(m.values()))))
            hand.append(m[0]); best.append(max(m.values())); mean.append(float(np.mean(list(m.values()))))
    lines = [f"branches: {len(rows)} from {len(by_state)} states",
             f"same edge twice, |gain difference| (sim noise): mean {np.mean(noise):.3f}, n={len(noise)}" if noise else "no repeats",
             f"spread of gain between edges of one state (std): mean {np.mean(spread):.3f}" if spread else "",
             f"gain per spread: hand-written pick {np.mean(hand):+.3f} | average edge {np.mean(mean):+.3f} | best edge tried {np.mean(best):+.3f}"
             if hand else ""]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    say("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
