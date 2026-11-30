#!/usr/bin/env python
"""Paired comparison of spreading strategies from spread_eval runs.

    python scripts/compare_spread.py output/cloud/<run1> output/cloud/<run2> ... [--base edge]

Uses only garments (item, seed) that every strategy finished without an error,
so each strategy is judged on exactly the same crumples. Differences to the
base strategy get a 95% bootstrap interval over garments.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--base", default="edge")
    ap.add_argument("--max-time", type=float, default=None, help="flag trials that ran into this sim-time limit")
    args = ap.parse_args()

    trials: dict[tuple[str, int], dict[str, dict]] = defaultdict(dict)
    errors: dict[str, int] = defaultdict(int)
    for run in args.runs:
        for f in sorted((run / "trials").glob("*.json")):
            r = json.loads(f.read_text())
            if not isinstance(r, dict) or "strategy" not in r:
                continue
            if r.get("error") or r.get("final") is None:
                errors[r["strategy"]] += 1
                continue
            trials[(r["item"], r["seed"])][r["strategy"]] = r
    strategies = sorted({s for t in trials.values() for s in t}, key=lambda s: (s != args.base, s))
    complete = sorted(k for k, t in trials.items() if all(s in t for s in strategies))
    print(f"garments with every strategy finished: {len(complete)} (of {len(trials)} seen); "
          f"errors per strategy: {dict(errors) or 'none'}")
    if not complete:
        return 1
    rng = np.random.default_rng(0)

    def table(keys, label):
        print(f"\n{label} ({len(keys)} garments)")
        print("| strategy | start | final | gain | vs " + args.base + " (95% CI) | better / worse | sim s | spreads | edges tested |")
        print("|---|---|---|---|---|---|---|---|---|")
        base = np.array([trials[k][args.base]["final"] for k in keys])
        for s in strategies:
            rs = [trials[k][s] for k in keys]
            fin = np.array([r["final"] for r in rs])
            d = fin - base
            boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            probes = [sum(1 for e in r.get("events", []) if "tested edge" in e) for r in rs]
            cmp = "-" if s == args.base else f"{d.mean():+.3f} ({lo:+.3f} .. {hi:+.3f})"
            wl = "-" if s == args.base else f"{int((d > 0.01).sum())} / {int((d < -0.01).sum())}"
            print(f"| {s} | {np.mean([r['start'] for r in rs]):.3f} | {fin.mean():.3f} | {np.mean([r['gain'] for r in rs]):+.3f} | {cmp} | {wl} | "
                  f"{np.mean([r.get('sim_seconds', np.nan) for r in rs]):.0f} | {np.mean([r.get('spread_attempts', np.nan) for r in rs]):.1f} | "
                  f"{np.mean(probes):.1f} |")
        if args.max_time:
            for s in strategies:
                n = sum(1 for k in keys if trials[k][s].get("sim_seconds", 0) >= args.max_time - 5)
                if n:
                    print(f"  {s}: {n} trials hit the {args.max_time:.0f} s time limit")

    table(complete, "all")
    for item in sorted({k[0] for k in complete}):
        table([k for k in complete if k[0] == item], item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
