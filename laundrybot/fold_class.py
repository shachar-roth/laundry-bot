"""Is a folded-over flap lying on top of the garment, or tucked underneath it?

From above both look the same: the same outline, the same doubled thickness.
What differs is where the doubled fabric ends (the flap's free edge):

- on top, the flap's hem is a step in the wrist height map, sharp to within
  a few millimetres;
- tucked under, the garment drapes over the hidden hem, so the height falls
  off over a few centimetres, and the top surface is the garment's own,
  continuous with the single layer beyond.

fold_features() reads profiles across the fold from a fine height map (the
close look Unpiler.look_at_fold takes). FoldClassifier is a logistic model on
them, trained on simulator states where the answer is known
(scripts/train_fold_class.py).
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "fold_class.json"
STEP = 0.004  # profile sample spacing (m)


def _profiles(m, hm, back: float, n_lat: int = 7):
    """Excess height along lines from the fold line back across the doubled part (rows: lateral offsets)."""
    u, c = np.asarray(m.direction, float), np.asarray(m.crease, float)
    side = np.array([-u[1], u[0]])
    ends = [np.asarray(e, float) for e in (m.crease_ends or ())]
    half = 0.5 * float(np.linalg.norm(ends[0] - ends[1])) if len(ends) == 2 else 0.05
    lat = np.linspace(-0.7 * half, 0.7 * half, n_lat) if half > 0.02 else np.zeros(1)
    s = np.arange(-0.04, back + 0.10, STEP)  # s: distance behind the fold line (against u)
    rows = []
    for d in lat:
        pts = c[None] + side[None] * d - np.outer(s, u)
        rows.append(hm.sample(pts))
    return s, np.array(rows)


def fold_features(v, m, hm, back: float | None = None) -> dict:
    """Features of one missing part's fold (m: garment_check.MissingPart) from a height map."""
    if hm is None:
        return {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _features(m, hm, back)


def _crossing(prof: np.ndarray, level: float, k0: int) -> int | None:
    """First index at or after k0 where the profile drops below level."""
    k = np.nonzero((prof < level) & (np.arange(len(prof)) >= k0))[0]
    return int(k[0]) if len(k) else None


def _features(m, hm, back):
    back = float(back)
    s, P = _profiles(m, hm, max(back, 0.2))
    filled = []
    for row in P:  # gaps (occlusion, dropouts) filled along each line
        ok = np.isfinite(row)
        filled.append(np.interp(s, s[ok], row[ok]) if ok.sum() >= 10 else np.full(len(s), np.nan))
    F = np.array(filled)
    good = np.isfinite(F).all(axis=1)
    f: dict[str, float] = {"back": back, "seen": float(np.isfinite(P).mean()), "lines": float(good.sum())}
    keys = ("plateau", "edge_at", "edge_width", "edge_slope_rel", "pre_edge_drop", "crease_rel", "plateau_std",
            "after_edge", "edge_width_lines")
    if not good.any():
        return {**f, **{k: np.nan for k in keys}}
    prof = np.median(F[good], axis=0)
    # excess is measured from the single layer, so the single layer is ~0; the doubled part
    # starts at the fold line: its level is what lies just behind it
    near = (s >= 0.015) & (s <= 0.05)
    plateau = float(np.median(prof[near]))
    f["plateau"] = plateau
    if plateau < 0.004:  # nothing doubled behind the fold line
        return {**f, **{k: np.nan for k in keys if k != "plateau"}}
    k_start = int(np.searchsorted(s, 0.03))
    k_hi = _crossing(prof, 0.8 * plateau, k_start)
    k_mid = _crossing(prof, 0.5 * plateau, k_start)
    k_lo = _crossing(prof, 0.2 * plateau, k_start)
    if k_mid is None:
        return {**f, **{k: np.nan for k in keys if k != "plateau"}}
    k_hi = k_hi if k_hi is not None and k_hi <= k_mid else k_mid
    k_lo = k_lo if k_lo is not None else len(s) - 1
    f["edge_at"] = float(s[k_mid])  # where the doubled part ends: the flap's (visible or hidden) edge
    f["edge_width"] = float(s[k_lo] - s[k_hi])
    g = np.gradient(prof, STEP)
    lo_k, hi_k = max(k_hi - 2, 0), min(k_lo + 3, len(s))
    f["edge_slope_rel"] = float(-np.min(g[lo_k:hi_k]) * 0.01 / plateau)  # steepest drop per cm, as a fraction of the step
    pre = (s > s[k_mid] - 0.04) & (s <= s[k_mid] - 0.01) & (s > 0.015)
    f["pre_edge_drop"] = float((plateau - np.mean(prof[pre])) / plateau) if pre.any() else np.nan
    cr = (s >= -0.01) & (s <= 0.01)
    f["crease_rel"] = float(np.mean(prof[cr]) / plateau)
    mid = (s > 0.015) & (s < s[k_mid] - 0.01)
    f["plateau_std"] = float(np.std(F[good][:, mid]) / plateau) if mid.any() else np.nan
    aft = (s > s[k_mid] + 0.02) & (s < s[k_mid] + 0.06)
    f["after_edge"] = float(np.mean(prof[aft]) / plateau) if aft.any() else np.nan
    widths = []
    for row in F[good]:
        lv = float(np.median(row[near]))
        if lv < 0.004:
            continue
        a_ = _crossing(row, 0.8 * lv, k_start)
        b_ = _crossing(row, 0.2 * lv, k_start)
        if a_ is not None and b_ is not None and b_ >= a_:
            widths.append(float(s[b_] - s[a_]))
    f["edge_width_lines"] = float(np.median(widths)) if widths else np.nan
    return f


class FoldClassifier:
    """P(the flap lies on top) from fold_features: logistic regression (features clipped
    to the 5-95% training range) or, with "trees" in the file, boosted regression trees."""

    def __init__(self, data: dict):
        self.names = data["names"]
        self.trees = data.get("trees")  # [{"left","right","feature","threshold","value"}], with "init", "rate"
        self.mean = np.asarray(data["mean"], float)
        self.std = np.asarray(data["std"], float)
        self.w = np.asarray(data["w"], float)
        self.b = float(data["b"])
        self.lo = np.asarray(data.get("lo", [-np.inf] * len(self.names)), float)  # features clipped to the training range
        self.hi = np.asarray(data.get("hi", [np.inf] * len(self.names)), float)
        self.info = data.get("info", {})

    def vector(self, f: dict) -> np.ndarray:
        x = np.array([float(f.get(k, np.nan)) for k in self.names])
        x = np.where(np.isfinite(x), x, self.mean)  # unknown -> average
        return (np.clip(x, self.lo, self.hi) - self.mean) / self.std

    def __call__(self, f: dict) -> float:
        if not f:
            return 0.5
        if self.trees is not None:
            x = np.array([float(f.get(k, np.nan)) for k in self.names])
            x = np.where(np.isfinite(x), x, self.mean)
            z = self.b
            for t in self.trees:
                i = 0
                while t["left"][i] != -1:
                    i = t["left"][i] if x[t["feature"][i]] <= t["threshold"][i] else t["right"][i]
                z += self.info.get("rate", 0.1) * t["value"][i]
        else:
            z = float(self.vector(f) @ self.w + self.b)
        return 1.0 / (1.0 + math.exp(-z))

    def to_dict(self) -> dict:
        return {"names": self.names, "mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(), "b": self.b,
                "lo": self.lo.tolist(), "hi": self.hi.tolist(), "trees": self.trees, "info": self.info}

    def save(self, path: Path = MODEL_PATH) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "FoldClassifier | None":
        path = Path(path)
        return cls(json.loads(path.read_text())) if path.exists() else None
