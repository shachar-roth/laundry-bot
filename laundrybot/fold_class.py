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


def _features(m, hm, back):
    back = float(back if back is not None else max(min(m.depth, 0.3), 0.06))
    s, P = _profiles(m, hm, back)
    prof = np.nanmedian(P, axis=0) if np.isfinite(P).any() else np.full(len(s), np.nan)
    f: dict[str, float] = {"back": back, "seen": float(np.isfinite(prof).mean())}
    inside = (s > 0.02) & (s < back - 0.03)
    beyond = (s > back + 0.05)
    plateau = float(np.nanmedian(prof[inside])) if np.isfinite(prof[inside]).any() else np.nan
    base = float(np.nanmedian(prof[beyond])) if np.isfinite(prof[beyond]).any() else np.nan
    f["plateau"], f["beyond"] = plateau, base
    step = plateau - base if np.isfinite(plateau) and np.isfinite(base) else np.nan
    f["step"] = step
    # where and how sharply the doubled part ends: from 80% to 20% of the step
    if np.isfinite(step) and step > 0.002:
        sm = np.where(np.isfinite(prof), prof, np.interp(s, s[np.isfinite(prof)], prof[np.isfinite(prof)]))
        hi_lvl, lo_lvl = base + 0.8 * step, base + 0.2 * step
        last_hi = np.nonzero((sm >= hi_lvl) & (s > 0))[0]
        k0 = int(last_hi.max()) if len(last_hi) else 0
        after = np.nonzero((sm <= lo_lvl) & (np.arange(len(s)) > k0))[0]
        k1 = int(after.min()) if len(after) else len(s) - 1
        f["edge_at"] = float(s[k0])
        f["edge_width"] = float(s[k1] - s[k0])
        g = np.gradient(sm, STEP)
        win = (np.arange(len(s)) >= max(k0 - 3, 0)) & (np.arange(len(s)) <= k1 + 3)
        f["edge_slope"] = float(-np.min(g[win])) if win.any() else np.nan
        f["edge_slope_rel"] = f["edge_slope"] * 0.01 / step  # per cm, as a fraction of the step
        # curvature just before the edge: a hem on top stays level to its end, a drape rounds off early
        pre = (s > s[k0] - 0.03) & (s <= s[k0])
        f["pre_edge_drop"] = float((plateau - np.nanmean(prof[pre])) / step) if np.isfinite(prof[pre]).any() else np.nan
    else:
        f.update(edge_at=np.nan, edge_width=np.nan, edge_slope=np.nan, edge_slope_rel=np.nan, pre_edge_drop=np.nan)
    # the fold line itself: a flap on top rounds up over the crease; a tucked flap's crease is the top layer curling down
    near = (s >= -0.01) & (s <= 0.015)
    f["crease_rel"] = float((np.nanmean(prof[near]) - base) / step) if np.isfinite(step) and step > 0.002 and np.isfinite(prof[near]).any() else np.nan
    # roughness of the top of the doubled part (a flap's top vs the garment's own surface)
    f["plateau_std"] = float(np.nanstd(P[:, inside])) if np.isfinite(P[:, inside]).any() else np.nan
    # sharpness across the lateral lines (median of per-line widths)
    widths = []
    for row in P:
        ok = np.isfinite(row)
        if ok.sum() < 10 or not np.isfinite(step) or step <= 0.002:
            continue
        r = np.interp(s, s[ok], row[ok])
        hi_i = np.nonzero((r >= base + 0.8 * step) & (s > 0))[0]
        if not len(hi_i):
            continue
        k0 = int(hi_i.max())
        lo_i = np.nonzero((r <= base + 0.2 * step) & (np.arange(len(s)) > k0))[0]
        if len(lo_i):
            widths.append(float(s[int(lo_i.min())] - s[k0]))
    f["edge_width_lines"] = float(np.median(widths)) if widths else np.nan
    return f


class FoldClassifier:
    """Logistic regression on fold_features: P(the flap lies on top)."""

    def __init__(self, data: dict):
        self.names = data["names"]
        self.mean = np.asarray(data["mean"], float)
        self.std = np.asarray(data["std"], float)
        self.w = np.asarray(data["w"], float)
        self.b = float(data["b"])
        self.info = data.get("info", {})

    def vector(self, f: dict) -> np.ndarray:
        x = np.array([float(f.get(k, np.nan)) for k in self.names])
        x = np.where(np.isfinite(x), x, self.mean)  # unknown -> average
        return (x - self.mean) / self.std

    def __call__(self, f: dict) -> float:
        if not f:
            return 0.5
        z = float(self.vector(f) @ self.w + self.b)
        return 1.0 / (1.0 + math.exp(-z))

    def to_dict(self) -> dict:
        return {"names": self.names, "mean": self.mean.tolist(), "std": self.std.tolist(), "w": self.w.tolist(), "b": self.b,
                "info": self.info}

    def save(self, path: Path = MODEL_PATH) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "FoldClassifier | None":
        path = Path(path)
        return cls(json.loads(path.read_text())) if path.exists() else None
