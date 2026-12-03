#!/usr/bin/env python
"""Train the on-top / tucked-under fold classifier from fold_fix_eval --dump runs.

    python scripts/train_fold_class.py output/cloud/<run1> [<run2> ...] [--save]

Each dump is what the robots measured at the first fold-fix decision of a
garment with one random fold whose side (over / under) is known. Features are
recomputed from the saved close-look height maps (laundrybot/fold_class.py),
so changing them needs no new simulation. Decisions whose fold line isn't the
planted one (the check picked something else) are left out. Reports
10-fold cross-validated accuracy, then fits on everything; --save writes the package model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from laundrybot.fold_class import MODEL_PATH, FoldClassifier, fold_features  # noqa: E402
from laundrybot.spreading import HeightMap  # noqa: E402

NAMES = ["after_edge", "back", "crease_rel", "edge_at", "edge_slope_rel", "edge_width", "edge_width_lines", "lines", "plateau", "plateau_std", "pre_edge_drop", "seen"]


def as_map(lo, res, height) -> HeightMap | None:
    if np.asarray(height).size == 0:
        return None
    hm = HeightMap(np.asarray(lo, float), np.asarray(lo, float) + 0.01, res=float(res))
    h = np.asarray(height, float)
    hm.shape = h.shape
    hm.sum = np.where(np.isfinite(h), 2 * h, 0.0)
    hm.n = np.where(np.isfinite(h), 2.0, 0.0)
    return hm


def load(runs: list[Path]) -> list[dict]:
    rows = []
    for run in runs:
        index = {e["tag"]: e for e in json.loads((run / "states" / "index.json").read_text())}
        for f in sorted((run / "trials").glob("*_fix.npz")):
            tag = f.name[: -len("_fix.npz")]
            e = index.get(tag)
            if e is None or "line_point" not in e:
                continue
            z = np.load(f, allow_pickle=False)
            crease, u = z["crease"], z["direction"]
            # is this the planted fold? crease on the fold line, pointing where the flap belongs
            lp, ln = np.asarray(e["line_point"]), np.asarray(e["line_normal"])
            off = abs(float((crease - lp) @ ln))
            align = float(u @ ln)  # the flap belongs on the -n side... sign checked below
            m = SimpleNamespace(crease=crease, direction=u, depth=float(z["depth"]),
                                crease_ends=[p for p in z["crease_ends"]])
            close = as_map(z["close_lo"], z["close_res"], z["close_height"])
            survey = as_map(z["hm_lo"], z["hm_res"], z["hm_height"])
            saved = json.loads(str(z["features"]) or "{}")
            back = float(saved.get("back", max(min(float(z["depth"]), 0.3), 0.06)))
            feats = fold_features(None, m, close, back) if close is not None else {}
            rows.append({"run": run.name, "tag": tag, "item": e["item"], "side": e["side"], "on_top": e["side"] == "over",
                         "off_line": off, "align": align, "est_coverage": float(z["est_coverage"]), "features": feats,
                         "survey_features": fold_features(None, m, survey, back) if survey is not None else {}})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--max-off", type=float, default=0.12, help="max distance of the found fold line from the planted one (m)")
    ap.add_argument("--C", type=float, default=0.3)
    ap.add_argument("--model", choices=["trees", "logistic"], default="trees")
    args = ap.parse_args()
    from sklearn.linear_model import LogisticRegression

    rows = load(args.runs)
    good = [r for r in rows if r["off_line"] <= args.max_off and abs(r["align"]) > 0.8 and r["features"]]
    print(f"{len(rows)} decisions, {len(good)} on the planted fold with a close look "
          f"({sum(r['on_top'] for r in good)} on top, {sum(not r['on_top'] for r in good)} tucked)")
    if len(good) < 10:
        return 1
    X = np.array([[r["features"].get(k, np.nan) for k in NAMES] for r in good], float)
    y = np.array([r["on_top"] for r in good], int)
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isfinite(X), X, med)
    lo, hi = np.percentile(X, 5, axis=0), np.percentile(X, 95, axis=0)
    X = np.clip(X, lo, hi)
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = (X - mean) / std
    for k, name in enumerate(NAMES):
        a, b = X[y == 1, k], X[y == 0, k]
        print(f"  {name:18s} on top {np.median(a):+.4f}   tucked {np.median(b):+.4f}")
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict

    make = (lambda: GradientBoostingClassifier(max_depth=2, n_estimators=100, learning_rate=0.1, random_state=0)) \
        if args.model == "trees" else (lambda: LogisticRegression(C=args.C, max_iter=3000))
    pred = cross_val_predict(make(), Z if args.model == "logistic" else X, y, cv=10, method="predict_proba")[:, 1]
    acc = float(np.mean((pred >= 0.5) == y))
    sure = np.abs(pred - 0.5) >= 0.3
    print(f"10-fold cross-validated accuracy {acc:.1%}; when confident (p<0.2 or >0.8, {sure.mean():.0%} of folds): "
          f"{np.mean((pred[sure] >= 0.5) == y[sure]) if sure.any() else float('nan'):.1%}")
    for item in sorted({r["item"] for r in good}):
        k = np.array([r["item"] == item for r in good])
        print(f"  {item}: {np.mean((pred[k] >= 0.5) == y[k]):.1%} of {k.sum()}")
    data = {"names": NAMES, "mean": med.tolist(), "std": std.tolist(), "lo": lo.tolist(), "hi": hi.tolist()}
    if args.model == "trees":
        gb = make().fit(X, y)
        p0 = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
        trees = [{"left": e.tree_.children_left.tolist(), "right": e.tree_.children_right.tolist(),
                  "feature": e.tree_.feature.tolist(), "threshold": e.tree_.threshold.tolist(),
                  "value": e.tree_.value[:, 0, 0].tolist()} for e in gb.estimators_[:, 0]]
        data.update(w=[0.0] * len(NAMES), b=float(np.log(p0 / (1 - p0))), trees=trees)
        rate = 0.1
    else:
        clf = make().fit(Z, y)
        data.update(mean=mean.tolist(), w=clf.coef_[0].tolist(), b=float(clf.intercept_[0]))
        rate = None
    model = FoldClassifier({**data,
                            "info": {"n": int(len(y)), "cv_accuracy": round(acc, 3), "model": args.model, "rate": rate,
                                     "runs": [r.name for r in args.runs]}})
    if args.model == "trees":  # the exported model must give sklearn's answers
        gb_p = gb.predict_proba(X)[:, 1]
        ours = np.array([model(dict(zip(NAMES, row))) for row in X])
        print(f"export check: max |difference| {np.max(np.abs(gb_p - ours)):.2e}")
    if args.save:
        model.save(MODEL_PATH)
        print(f"saved {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
