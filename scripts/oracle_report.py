#!/usr/bin/env python
"""Recognition or moves? Compare fold fixing with and without the oracle.

    python scripts/oracle_report.py output/cloud/<run> [<run> ...]

Each run holds trials of edge-learned-more-fix and edge-learned-more-fix-oracle
(laundrybot/eval/oracle.py) on the same crumples. Only pairs from the same run
are compared: they start from the same cached crumple, while two machines
settle the same seed differently. If a garment appears in several runs, the
last run listed wins.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

NORMAL, ORACLE = "edge-learned-more-fix", "edge-learned-more-fix-oracle"


def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def fixes(r):
    return [s for s in r.get("samples", []) if s.get("strategy") == "fix"]


def stop_reason(r):
    fx, ev = fixes(r), r.get("events", [])
    chk = [e for e in ev if "flat shape" in e]
    if not fx:
        return "nothing folded" if chk and "missing: nothing" in chk[-1] else "only small flaps (< 100 cm^2)"
    if any("made it worse" in e for e in ev[-3:]):
        return "2 moves made it worse"
    if len(fx) >= 6:
        return "hit the 6-move limit"
    return "every move tried on the folds"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args()
    from laundrybot.metrics import covered_area
    from laundrybot.sim.pile import crumple_scene
    from laundrybot.sim.world import SimWorld

    pairs = {}
    for run in args.runs:
        got = defaultdict(dict)
        for f in (run / "trials").glob("*.json"):
            r = json.loads(f.read_text())
            if r.get("strategy") in (NORMAL, ORACLE) and "final" in r:
                got[(r["item"], r["seed"])][r["strategy"]] = r
        for k, v in got.items():
            if NORMAL in v and ORACLE in v:
                pairs[k] = (v[NORMAL], v[ORACLE], run.name)
    keys = sorted(pairs)
    print(f"{len(keys)} garments with both runs from the same start")
    d = np.array([pairs[k][1]["final"] - pairs[k][0]["final"] for k in keys])
    lo, hi = boot_ci(d)
    print(f"\nwhole run, final coverage: normal {np.mean([pairs[k][0]['final'] for k in keys]):.3f}, "
          f"oracle {np.mean([pairs[k][1]['final'] for k in keys]):.3f}; oracle - normal {d.mean():+.3f} ({lo:+.3f} .. {hi:+.3f}), "
          f"better / worse {int((d > 0.01).sum())} / {int((d < -0.01).sum())}")
    for item in ("pants", "shirt", "towel"):
        di = np.array([pairs[k][1]["final"] - pairs[k][0]["final"] for k in keys if k[0] == item])
        if len(di):
            print(f"  {item}: {di.mean():+.3f} over {len(di)}")

    print("\nfix stage alone (true coverage gain of the fix moves):")
    for name, j in (("normal", 0), ("oracle", 1)):
        stage = [sum(s.get("gain", 0.0) for s in fixes(pairs[k][j])) for k in keys]
        fixed = [k for k in keys if fixes(pairs[k][j])]
        before = [fixes(pairs[k][j])[0].get("before") for k in fixed if "before" in fixes(pairs[k][j])[0]]
        print(f"  {name}: per garment {np.mean(stage):+.3f}, per garment that got a fix "
              f"{np.sum(stage) / max(len(fixed), 1):+.3f} ({len(fixed)} of {len(keys)}), coverage before fixing {np.mean(before):.2f}")

    flat = {}
    for item in ("shirt", "towel", "pants"):
        w = SimWorld(crumple_scene(item, 300), seed=300)
        flat[item] = covered_area(w.vertex_positions()[:, :2], w.garment_triangles(0))
    print("\nwhat is missing when fixing starts and when it ends (oracle runs; share of the flat shape):")
    for item in ("pants", "shirt", "towel", None):
        rows = []
        for k in keys:
            r = pairs[k][1]
            if (item and k[0] != item) or not r["checks"]:
                continue
            a, b = r["checks"][0], r["checks"][-1]
            fa = min(sum(x for _, x in a["missing"]) / flat[k[0]], 1 - a["coverage"])
            fb = min(sum(x for _, x in b["missing"]) / flat[k[0]], 1 - b["coverage"])
            rows.append((1 - a["coverage"], fa, 1 - b["coverage"], fb))
        if rows:
            R = np.array(rows).mean(axis=0)
            print(f"  {item or 'all':6s} n={len(rows):2d}: start missing {R[0]:.2f} (folded flaps {R[1]:.2f}, not folds {R[0] - R[1]:.2f}); "
                  f"end missing {R[2]:.2f} (folded {R[3]:.2f})")

    print("\nwhy the oracle fix stage stopped:", dict(Counter(stop_reason(pairs[k][1]) for k in keys)))
    print("\neach move in the oracle runs, by the true side (mean true gain):")
    rows = [(s["mode"], s.get("p_on_top"), s.get("missing_m2", 0), s["gain"]) for k in keys for s in fixes(pairs[k][1])
            if s.get("done") and "gain" in s]
    for side, label in ((1.0, "on top"), (0.0, "tucked")):
        for mode in ("rod-over", "tuck", "rod-under"):
            g = [x[3] for x in rows if x[0] == mode and x[1] == side]
            if g:
                print(f"  {label:6s} {mode:9s} n={len(g):2d} {np.mean(g):+.3f}")
    print("  rod over, flap on top, by flap size:")
    for lo_, hi_ in ((0, 0.03), (0.03, 0.08), (0.08, 9)):
        g = [x[3] for x in rows if x[0] == "rod-over" and x[1] == 1.0 and lo_ <= x[2] < hi_]
        if g:
            print(f"    {lo_ * 1e4:4.0f}-{min(hi_, 9.99) * 1e4:5.0f} cm^2: n={len(g):2d} {np.mean(g):+.3f}")
    n_start = Counter(s["mode"] for k in keys for s in fixes(pairs[k][1]) if not s.get("done"))
    print("  moves that couldn't start (oracle):", dict(n_start))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
