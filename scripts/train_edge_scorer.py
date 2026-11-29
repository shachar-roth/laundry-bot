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
