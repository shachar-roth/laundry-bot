#!/usr/bin/env python
"""Draw saved garment states top-down: the flat shape where it belongs (grey
outline), the fabric coloured by layer (body / flipped-over flap, from the
oracle), and a move's grab and place points if given.

    python scripts/plot_fold_state.py --item towel --seed 0 out.png state1.npz state2.npz [--trial trial.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trial", type=Path, default=None, help="spread_run result: draw the grabs/places of move k in panel k+1")
    ap.add_argument("out", type=Path)
    ap.add_argument("states", type=Path, nargs="+")
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    from laundrybot.eval.oracle import oracle_check
    from laundrybot.metrics import covered_area
    from laundrybot.sim.pile import crumple_scene
    from laundrybot.sim.world import SimWorld

    spec = crumple_scene(args.item, args.seed)
    w = SimWorld(spec, seed=args.seed)
    rest, tris = w.vertex_positions(), w.garment_triangles(0)
    flat = covered_area(rest[:, :2], tris)
    g = spec.garments[0]
    fixes = []
    if args.trial:
        fixes = [s for s in json.loads(args.trial.read_text()).get("samples", []) if s.get("strategy") == "fix"]
    fig, axes = plt.subplots(1, len(args.states), figsize=(4.2 * len(args.states), 4.4), squeeze=False)
    for k, (ax, f) in enumerate(zip(axes[0], args.states)):
        P = np.load(f)["positions"]
        cov = covered_area(P[:, :2], tris) / flat
        chk = oracle_check(args.item, P, rest, tris, g.centre, g.yaw, cov)
        a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
        n = np.cross(b - a, c - a)
        ra, rb, rc = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
        up = (n[:, 2] * np.sign(np.cross(rb - ra, rc - ra)[:, 2])) > 0
        body_up = up.sum() >= (~up).sum()
        flipped = up != body_up
        order = np.argsort(P[tris].mean(axis=1)[:, 2])  # draw low triangles first
        cols = np.where(flipped[order, None], [[0.85, 0.35, 0.2, 0.85]], [[0.2, 0.55, 0.75, 0.75]])
        ax.add_collection(PolyCollection(P[tris[order]][:, :, :2], facecolors=cols, edgecolors=(0, 0, 0, 0.15), linewidths=0.3))
        ax.plot(*np.vstack([chk.template, chk.template[:1]]).T, color="0.4", lw=1, ls="--")
        if 0 < k <= len(fixes):
            s = fixes[k - 1]
            for gp in s.get("grabs", []):
                ax.plot(*gp, "o", color="k", ms=6)
            for gp, pp in zip(s.get("grabs", []), s.get("places", [])):
                ax.annotate("", pp, gp, arrowprops=dict(arrowstyle="->", color="k"))
            ax.set_title(f"after {s['mode']} ({s.get('gain', 0):+.3f})\ncoverage {cov:.2f}", fontsize=9)
        else:
            ax.set_title(f"{f.stem}\ncoverage {cov:.2f}; folded {sum(m.area for m in chk.missing) * 1e4:.0f} cm2", fontsize=9)
        xy = np.vstack([P[:, :2], chk.template])
        lo, hi = xy.min(axis=0) - 0.05, xy.max(axis=0) + 0.05
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
