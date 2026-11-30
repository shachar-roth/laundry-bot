#!/usr/bin/env python
"""Learn to judge an edge by testing it: grab it, lift ~10 cm, pull it
straight, look (laundrybot/spreading.py: probe_features), then predict how
much flat area spreading by it will gain.

Data: side-by-side branch runs (scripts/spread_branch.py) made with probe
logging - every branch spread tests its edge before drawing it out, so each
edge of a state has both its probe and its real gain.

    python scripts/train_probe_scorer.py output/cloud/<run1> output/cloud/<run2> ...

Cross-validates by garment and replays the edge-probe policy offline on
held-out garments: test edges in the order the no-probe model ranks them,
commit to the first predicted at least `commit` better than an average edge,
else after K tests go back to the best tested. (Offline, testing an edge is
assumed not to change the garment; the closed-loop eval checks that.)
Writes laundrybot/models/probe_scorer.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from laundrybot.spreading import PROBE_MODEL_PATH, fit_ridge  # noqa: E402
from train_edge_scorer import BASE, ITEMS, SQUARED, STATE, design, load_branches  # noqa: E402

PROBE = ["p_pulled", "p_taut", "p_span", "p_load", "p_drag", "p_tension", "p_seen", "p_area_ratio", "p_moved", "p_pieces",
         "p_depth_change", "p_bulk_change"]
PROBE_SQ = ["p_pulled", "p_load", "p_drag", "p_moved", "p_depth_change"]
INTERACT = ["p_pulled", "p_load", "p_drag", "p_moved", "p_depth_change", "p_area_ratio"]


def names_for(probe: bool) -> list[str]:
    edge = [k for k in BASE if k not in STATE] + [f"{k}^2" for k in SQUARED if k not in STATE]
    edge += [f"{k}*is_{it}" for k in ("bulk_side", "depth_behind", "thick_band", "thick_behind", "h_corners", "toward_home")
             for it in ITEMS]
    if not probe:
        return edge
    return edge + PROBE + [f"{k}^2" for k in PROBE_SQ] + [f"{k}*is_{it}" for k in INTERACT for it in ITEMS]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=PROBE_MODEL_PATH)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--splits", type=int, default=3, help="different random fold assignments to average over")
    args = ap.parse_args()
    samples = [s for s in load_branches(args.runs) if s.get("probe")]
    if len(samples) < 50:
        print(f"only {len(samples)} branch samples with probes - need more")
        return 1
    for s in samples:
        s["features"] = {**s["features"], **s["probe"]}
    pre_names, probe_names = names_for(False), names_for(True)
    Xpre, Xpr = design(samples, pre_names), design(samples, probe_names)
    y = np.array([s["rel"] for s in samples])
    gain = np.array([s["gain"] for s in samples])
    pick = np.array([s["pick"] for s in samples])
    state = np.array([s["group"] for s in samples])
    item = np.array([s["item"] for s in samples])
    garment = np.array([f'{s["run"]}/{s["item"]}/{s["seed"]}' for s in samples])
    ug = np.unique(garment)
    states = [np.where(state == st)[0] for st in np.unique(state)]
    states = [i for i in states if (pick[i] == 0).any() and len(i) >= 3]

    def cv(X, lam, split):
        fold_of = dict(zip(ug, np.random.default_rng(split).permutation(len(ug)) % args.folds))
        folds = np.array([fold_of[g] for g in garment])
        pred = np.zeros_like(y)
        for k in range(args.folds):
            tr, te = folds != k, folds == k
            mean, std, w, b = fit_ridge(X[tr], y[tr], lam)
            pred[te] = ((np.where(np.isfinite(X[te]), X[te], mean) - mean) / std) @ w + b
        return pred

    def policy(order_score, judge, K, commit):
        """Mean gain per state of the edge-probe policy; also how many edges it tested."""
        out, tests = [], []
        for i in states:
            seq = i[np.argsort(-order_score[i])][:K]
            chosen, n = None, 0
            for j in seq:
                n += 1
                if judge[j] >= commit:
                    chosen = j
                    break
            if chosen is None:
                chosen = seq[np.argmax(judge[seq])]
                n += 1 if chosen != seq[-1] else 0  # grabbing the best one again
            out.append(gain[chosen])
            tests.append(n)
        return float(np.mean(out)), float(np.mean(tests))

    def per_item(order_score, judge, K, commit):
        res = {}
        for it in ITEMS:
            sel = [i for i in states if item[i[0]] == it]
            vals = []
            for i in sel:
                seq = i[np.argsort(-order_score[i])][:K]
                c = next((j for j in seq if judge[j] >= commit), seq[np.argmax(judge[seq])])
                vals.append(gain[c] - gain[i[pick[i] == 0][0]])
            res[it] = round(float(np.mean(vals)), 4)
        return res

    hand_score = np.nan_to_num(Xpre[:, pre_names.index("hand_score")])
    hand = float(np.mean([gain[i[pick[i] == 0][0]] for i in states]))
    best = float(np.mean([gain[i].max() for i in states]))
    avg = float(np.mean([gain[i].mean() for i in states]))
    report = {"samples": len(samples), "states": len(states), "garments": len(ug), "runs": [str(r) for r in args.runs],
              "hand pick": round(hand, 4), "average edge": round(avg, 4), "best edge tried": round(best, 4), "grid": {}}
    rows = []
    for lam in [0.1, 0.3, 1.0, 3.0]:
        res = {}
        for split in range(args.splits):
            pre = cv(Xpre, 3.0, split)
            pr = cv(Xpr, lam, split)
            for K in (1, 2, 3, 4, 6):
                for commit in (-1.0, 0.0, 0.01, 0.02, 0.03, 0.05, 1.0):
                    if K == 1 and commit != 1.0:
                        continue
                    g, n = policy(pre, pr, K, commit)
                    res.setdefault((K, commit), []).append((g, n))
            res.setdefault(("pre only", None), []).append((policy(pre, pre, 1, 1.0)[0], 1.0))
        for key, v in res.items():
            g, n = np.mean([a for a, _ in v]), np.mean([b for _, b in v])
            rows.append((lam, key, g, n))
            report["grid"][f"lam={lam} K={key[0]} commit={key[1]}"] = {"gain": round(float(g), 4), "edges tested": round(float(n), 2)}
    # pick the best policy among K <= 3 (a few tests per spread), report honestly how much the grid search might flatter it
    cand = [r for r in rows if isinstance(r[1][0], int) and r[1][0] <= 3]
    lam, (K, commit), g, n = max(cand, key=lambda r: r[2])
    report["chosen"] = {"lambda": lam, "K": K, "commit": commit, "gain": round(float(g), 4), "edges tested": round(float(n), 2),
                        "vs hand": round(float(g - hand), 4)}
    pre, pr = cv(Xpre, 3.0, 0), cv(Xpr, lam, 0)
    report["chosen_per_item_vs_hand"] = per_item(pre, pr, K, commit)
    # how much better the probe judges edges within one state
    def within(pred):
        rho = []
        for i in states:
            a, b = np.argsort(np.argsort(pred[i])), np.argsort(np.argsort(gain[i]))
            rho.append(np.corrcoef(a, b)[0, 1])
        return round(float(np.nanmean(rho)), 3)
    report["within_state_spearman"] = {"hand": within(hand_score), "pre": within(pre), "probe": within(pr)}
    mean, std, w, b = fit_ridge(Xpr, y, lam)
    order = np.argsort(-np.abs(w))
    report["top_weights"] = {probe_names[i]: round(float(w[i]), 4) for i in order[:15]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"features": probe_names, "mean": mean.tolist(), "std": std.tolist(), "weights": w.tolist(),
                                    "bias": b, "info": report}, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "grid"}, indent=1))
    top = sorted(report["grid"].items(), key=lambda kv: -kv[1]["gain"])[:10]
    print("best policies:", json.dumps(dict(top), indent=1))
    print(f"model written to {args.out}  (use K={K}, commit={commit}: --probe-max {K} --probe-commit {commit})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
