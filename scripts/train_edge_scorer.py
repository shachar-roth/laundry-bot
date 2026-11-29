#!/usr/bin/env python
"""Learn which edge to spread a crumpled garment by, from simulated trials.

Each sample is one spread: the features of the edge that was chosen (outline
shape + wrist-camera height map around it, see laundrybot/spreading.py) and
how much flat area it gained (true coverage, known in simulation). Data comes
from `spread_eval` runs with the strategy edge-explore, which picks a random
candidate half the time so the model sees good and bad choices.

    python scripts/train_edge_scorer.py output/cloud/<run1> output/cloud/<run2> ...

Cross-validates by garment (all spreads of one crumple are held out
together), writes laundrybot/models/edge_scorer.json and a report.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from laundrybot.spreading import MODEL_PATH, EdgeScorer, fit_ridge  # noqa: E402

BASE = ["edge_len", "bulk_side", "depth_behind", "width_ratio", "corner_angle", "toward_home", "area", "solidity", "pieces",
        "hand_score", "h_band", "thick_band", "thick_behind", "h_corners", "thick_all", "h_max_band", "seen_band"]
SQUARED = ["edge_len", "depth_behind", "area", "thick_band", "thick_all", "h_band"]
ITEMS = ["towel", "shirt", "pants"]


def load(dirs: list[Path]) -> list[dict]:
    out = []
    for d in dirs:
        for f in sorted((d / "trials").glob("*.json")) if (d / "trials").exists() else sorted(d.glob("*.json")):
            r = json.loads(f.read_text())
            for s in r.get("samples", []):
                if "gain" in s and s.get("features") and s.get("surveyed"):
                    out.append({**s, "item": r["item"], "seed": r["seed"], "run": d.name})
    return out


STATE = {"area", "solidity", "pieces", "thick_all"}  # the same for every edge of one garment state


def load_branches(dirs: list[Path]) -> list[dict]:
    """Branch rows (scripts/spread_branch.py), repeats of one edge averaged,
    gain taken relative to the mean over the edges tried from that state."""
    rows = []
    for d in dirs:
        f = d / "branches.json"
        if f.exists():
            rows += [{**r, "run": d.name} for r in json.loads(f.read_text())]
    by = {}
    for r in rows:
        by.setdefault((r["run"], r["state"]), {}).setdefault(r["pick"], []).append(r)
    out = []
    for (run, st), picks in by.items():
        if len(picks) < 2:
            continue
        m = float(np.mean([np.mean([r["gain"] for r in rs]) for rs in picks.values()]))
        for k, rs in picks.items():
            g = float(np.mean([r["gain"] for r in rs]))
            out.append({**rs[0], "gain": g, "rel": g - m, "group": f"{run}/{st}"})
    return out


def train_branches(args) -> int:
    samples = load_branches(args.runs)
    if len(samples) < 30:
        print(f"only {len(samples)} branch samples - need more")
        return 1
    edge = [k for k in BASE if k not in STATE] + [f"{k}^2" for k in SQUARED if k not in STATE]
    names = edge + [f"{k}*is_{it}" for k in ("bulk_side", "depth_behind", "thick_band", "thick_behind", "h_corners", "toward_home")
                    for it in ITEMS]
    X, y = design(samples, names), np.array([s["rel"] for s in samples])
    state = np.array([s["group"] for s in samples])
    garment = np.array([hash((s["item"], s["seed"], s["run"])) for s in samples])
    ug = np.unique(garment)
    fold_of = dict(zip(ug, np.random.default_rng(0).permutation(len(ug)) % args.folds))
    folds = np.array([fold_of[g] for g in garment])
    gain = np.array([s["gain"] for s in samples])
    pick = np.array([s["pick"] for s in samples])

    def policy(pred):
        """Mean gain over held-out states of the edge the scores would pick."""
        chosen, hand, avg, best, rho = [], [], [], [], []
        for st in np.unique(state):
            i = np.where(state == st)[0]
            if not (pick[i] == 0).any():
                continue
            chosen.append(gain[i[np.argmax(pred[i])]])
            hand.append(gain[i[pick[i] == 0][0]])
            avg.append(gain[i].mean()); best.append(gain[i].max())
            if len(i) >= 3:
                rho.append(spearman(pred[i], gain[i]))
        return {"chosen": round(float(np.mean(chosen)), 4), "hand": round(float(np.mean(hand)), 4),
                "average edge": round(float(np.mean(avg)), 4), "best edge": round(float(np.mean(best)), 4),
                "within_state_spearman": round(float(np.nanmean(rho)), 3), "states": len(chosen)}

    report = {"mode": "branches", "samples": len(samples), "states": len(np.unique(state)), "garments": len(ug),
              "runs": [str(r) for r in args.runs], "lambdas": {}}
    best = None
    for lam in [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]:
        pred = np.zeros_like(y)
        for k in range(args.folds):
            tr, te = folds != k, folds == k
            mean, std, w, b = fit_ridge(X[tr], y[tr], lam)
            pred[te] = ((np.where(np.isfinite(X[te]), X[te], mean) - mean) / std) @ w + b
        report["lambdas"][lam] = pol = policy(pred)
        if best is None or pol["chosen"] > best[1]:
            best = (lam, pol["chosen"])
    report["hand_score_policy"] = policy(np.nan_to_num(X[:, names.index("hand_score")]))
    lam = report["chosen_lambda"] = best[0]
    report["cv"] = report["lambdas"][lam]
    mean, std, w, b = fit_ridge(X, y, lam)
    order = np.argsort(-np.abs(w))
    report["top_weights"] = {names[i]: round(float(w[i]), 4) for i in order[:12]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"features": names, "mean": mean.tolist(), "std": std.tolist(), "weights": w.tolist(),
                                    "bias": b, "info": report}, indent=1))
    print(json.dumps(report, indent=1))
    print(f"model written to {args.out}")
    return 0


def design(samples, names):
    rows = []
    for s in samples:
        f = dict(s["features"])
        for it in ITEMS:  # the director knows which garment it is handling
            f[f"is_{it}"] = float(s["item"] == it)
        rows.append(EdgeScorer.expand(f, names))
    return np.array(rows, float)


def spearman(a, b) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--out", type=Path, default=MODEL_PATH)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    if any((d / "branches.json").exists() for d in args.runs):
        return train_branches(args)
    samples = load(args.runs)
    if len(samples) < 30:
        print(f"only {len(samples)} samples - need more trials")
        return 1
    names = BASE + [f"{k}^2" for k in SQUARED] + [f"is_{it}" for it in ITEMS]
    X, y = design(samples, names), np.array([s["gain"] for s in samples])
    groups = np.array([hash((s["item"], s["seed"], s["run"])) for s in samples])
    ug = np.unique(groups)
    rng = np.random.default_rng(0)
    fold_of = dict(zip(ug, rng.permutation(len(ug)) % args.folds))
    folds = np.array([fold_of[g] for g in groups])

    report = {"samples": len(samples), "garments": len(ug), "runs": [str(r) for r in args.runs], "lambdas": {}}
    best = None
    for lam in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]:
        pred = np.zeros_like(y)
        for k in range(args.folds):
            tr, te = folds != k, folds == k
            mean, std, w, b = fit_ridge(X[tr], y[tr], lam)
            Xt = np.where(np.isfinite(X[te]), X[te], mean)
            pred[te] = ((Xt - mean) / std) @ w + b
        r2 = 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
        rho = spearman(pred, y)
        report["lambdas"][lam] = {"cv_r2": round(float(r2), 3), "cv_spearman": round(rho, 3)}
        if best is None or rho > best[1]:
            best = (lam, rho, r2)
    lam, rho, r2 = best
    hs = X[:, names.index("hand_score")]
    report["hand_score_spearman"] = round(spearman(np.nan_to_num(hs), y), 3)
    report["chosen_lambda"] = lam
    mean, std, w, b = fit_ridge(X, y, lam)
    order = np.argsort(-np.abs(w))
    report["top_weights"] = {names[i]: round(float(w[i]), 4) for i in order[:12]}
    report["gain_mean"] = round(float(y.mean()), 4)
    report["gain_by_choice"] = {
        "hand-written pick": round(float(np.mean([s["gain"] for s in samples if s["pick"] == 0])), 4),
        "random pick": round(float(np.mean([s["gain"] for s in samples if s["pick"] != 0])), 4),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"features": names, "mean": mean.tolist(), "std": std.tolist(), "weights": w.tolist(),
                                    "bias": b, "info": report}, indent=1))
    print(json.dumps(report, indent=1))
    print(f"model written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
