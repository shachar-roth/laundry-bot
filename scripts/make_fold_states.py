#!/usr/bin/env python
"""Start states for testing fold fixes: a garment laid flat with one known fold.

    python scripts/make_fold_states.py --out output/fold_states [--seeds 0 1]

Each state is the garment's flat mesh (from crumple_scene(item, seed), so run
spread_run with the same --seed) moved to the middle of the room, with the
part beyond a fold line reflected over it: on top of the rest ("over") or
tucked beneath it ("under"). The simulator settles it in the first seconds.

    python -m laundrybot.eval.spread_run --item shirt --seed 0 --strategy fix-only \\
        --start-state output/fold_states/shirt_sleeve_over_s0.npz --out results/
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from laundrybot.sim.pile import CRUMPLE_CENTRE, crumple_scene  # noqa: E402
from laundrybot.sim.world import SimWorld  # noqa: E402

RADIUS = 0.004  # Newton cloth particle radius: one layer is 2 radii thick
# (item, name): fold line n.x = d in the garment's own frame (laid flat, top toward +y);
# everything with n.x > d is folded back over the line
FOLDS = {
    ("shirt", "sleeve"): ((-1.0, 0.0), 0.25),  # left sleeve folded in along the body's side
    ("shirt", "hem"): ((0.0, -1.0), 0.12),  # bottom third folded up
    ("towel", "corner"): ((1 / math.sqrt(2), -1 / math.sqrt(2)), 0.29),  # bottom right corner
    ("towel", "third"): ((0.0, 1.0), 0.15),  # top 20 cm folded down
    ("pants", "cuff"): ((0.0, -1.0), 0.30),  # bottom 20 cm of both legs folded up
}


def fold(P_local: np.ndarray, n, d: float, side: str) -> np.ndarray:
    """Reflect the vertices beyond the line n.x = d over it, layering them over or under the rest."""
    n = np.asarray(n, float)
    P = P_local.copy()
    s = P[:, :2] @ n - d  # > 0: on the flap
    flap = s > 0
    P[flap, :2] -= 2 * s[flap, None] * n
    one, two = RADIUS, 3 * RADIUS  # layer centres
    depth = float(s[flap].max()) if flap.any() else 0.0
    covered = (~flap) & (s > -depth - 0.01)  # body under/over the flap
    if side == "over":
        P[:, 2] = one
        P[flap, 2] = two
    else:
        P[:, 2] = one
        P[covered, 2] = two
    near = np.abs(s) < 0.015  # at the crease the fabric bends between the layers
    P[near, 2] = 2 * RADIUS
    return P


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("output/fold_states"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--random", type=int, default=0, metavar="N",
                    help="instead: N random folds (any direction, flap 8-24 cm, on top or under; seed k = garment rotation)")
    ap.add_argument("--first", type=int, default=0, help="--random: number the states from this seed on")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = []
    if args.random:
        rng = np.random.default_rng(12345 + args.first)
        items = ["shirt", "towel", "pants"]
        for k in range(args.first, args.first + args.random):
            item, side = items[k % 3], ("over", "under")[(k // 3) % 2]
            spec = crumple_scene(item, k)
            g = spec.garments[0]
            P = SimWorld(spec, seed=k).vertex_positions()
            c, s_ = math.cos(g.yaw), math.sin(g.yaw)
            R = np.array([[c, -s_], [s_, c]])
            local = P.copy()
            local[:, :2] = (P[:, :2] - np.asarray(g.centre)) @ R
            a = rng.uniform(-math.pi, math.pi)
            n = np.array([math.cos(a), math.sin(a)])
            depth = rng.uniform(0.08, 0.24)
            d = float(np.max(local[:, :2] @ n)) - depth
            F = fold(local, n, d, side)
            W = F.copy()
            W[:, :2] = F[:, :2] @ R.T + np.asarray(CRUMPLE_CENTRE)
            tag = f"{item}_rand_{side}_s{k}"
            np.savez(args.out / f"{tag}.npz", positions=W.astype(np.float32))
            # the fold line in the world: a point on it and the direction toward where the flap belongs
            foot = n * d
            index.append({"tag": tag, "item": item, "seed": k, "fold": "rand", "side": side, "depth": round(depth, 3),
                          "line_point": (R @ foot + np.asarray(CRUMPLE_CENTRE)).tolist(), "line_normal": (R @ n).tolist()})
            print(tag)
    for seed in (args.seeds if not args.random else []):
        for (item, name), (n, d) in FOLDS.items():
            spec = crumple_scene(item, seed)
            g = spec.garments[0]
            P = SimWorld(spec, seed=seed).vertex_positions()
            c, s = math.cos(g.yaw), math.sin(g.yaw)
            R = np.array([[c, -s], [s, c]])
            local = P.copy()
            local[:, :2] = (P[:, :2] - np.asarray(g.centre)) @ R  # world -> garment frame
            for side in ("over", "under"):
                F = fold(local, n, d, side)
                W = F.copy()
                W[:, :2] = F[:, :2] @ R.T + np.asarray(CRUMPLE_CENTRE)
                tag = f"{item}_{name}_{side}_s{seed}"
                np.savez(args.out / f"{tag}.npz", positions=W.astype(np.float32))
                index.append({"tag": tag, "item": item, "seed": seed, "fold": name, "side": side})
                print(tag)
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
