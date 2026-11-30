"""Choosing which edge of a crumpled garment to spread it by.

The ceiling camera only shows the garment's outline. A sleeve folded under
the body, or the garment doubled over, looks the same from above as a single
layer. So before choosing, the robots' wrist cameras take a close look from
above the garment and build a HeightMap of the fabric: where it's higher than
one layer, there's more fabric hidden underneath.

Every candidate edge gets a feature vector (outline shape + height map
around it), and an EdgeScorer predicts how much flat area spreading by that
edge will gain. The scorer is learned from simulated trials
(scripts/train_edge_scorer.py); no hand-written rules about folds.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

MODEL_PATH = Path(__file__).parent / "models" / "edge_scorer.json"
PROBE_MODEL_PATH = Path(__file__).parent / "models" / "probe_scorer.json"  # edge + what lifting it showed


class HeightMap:
    """Height of the top of the fabric above the floor, on a 1 cm grid,
    fused from wrist-camera depth images taken from known poses."""

    def __init__(self, lo: np.ndarray, hi: np.ndarray, res: float = 0.01):
        self.lo, self.res = np.asarray(lo, float), res
        self.shape = tuple(np.ceil((np.asarray(hi) - self.lo) / res).astype(int) + 1)
        self.sum = np.zeros(self.shape)
        self.n = np.zeros(self.shape)
        self.views = 0

    def add(self, depth: np.ndarray, K: np.ndarray, T_wc: np.ndarray, fabric: np.ndarray, step: int = 2) -> int:
        """Fuse one depth image; `fabric` is the item's mask in the same image."""
        H, W = depth.shape
        v, u = np.mgrid[0:H:step, 0:W:step]
        d = depth[v, u]
        keep = np.isfinite(d) & (fabric[v, u] > 0) & (d > 0.05) & (d < 1.5)
        if not keep.any():
            return 0
        uv1 = np.stack([u[keep], v[keep], np.ones(keep.sum())], axis=1).astype(float)
        P = (uv1 @ np.linalg.inv(K).T) * d[keep][:, None]  # camera frame
        Pw = P @ T_wc[:3, :3].T + T_wc[:3, 3]
        ij = np.floor((Pw[:, :2] - self.lo) / self.res).astype(int)
        ok = (ij >= 0).all(axis=1) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] < self.shape[1]) & (Pw[:, 2] > -0.01) & (Pw[:, 2] < 0.3)
        np.add.at(self.sum, (ij[ok, 0], ij[ok, 1]), Pw[ok, 2])
        np.add.at(self.n, (ij[ok, 0], ij[ok, 1]), 1)
        self.views += 1
        return int(ok.sum())

    @property
    def height(self) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.n >= 2, self.sum / np.maximum(self.n, 1), np.nan)

    def excess(self) -> np.ndarray:
        """Height above the lowest fabric seen (one layer), metres."""
        h = self.height
        if np.isfinite(h).sum() < 10:
            return h
        return h - np.nanpercentile(h, 15)

    def sample(self, pts: np.ndarray, grid: np.ndarray | None = None) -> np.ndarray:
        grid = self.excess() if grid is None else grid
        ij = np.floor((np.atleast_2d(pts) - self.lo) / self.res).astype(int)
        ok = (ij >= 0).all(axis=1) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] < self.shape[1])
        out = np.full(len(ij), np.nan)
        out[ok] = grid[ij[ok, 0], ij[ok, 1]]
        return out


THICK = 0.006  # m above a single layer: there's fabric folded under here


def _frac(x: np.ndarray, cond) -> float:
    x = x[np.isfinite(x)]
    return float(np.mean(cond(x))) if len(x) else np.nan


def _mean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if len(x) else np.nan


def edge_features(pi, pj, n, inner: np.ndarray, outline: np.ndarray, area: float, pieces: int, home: np.ndarray,
                  corner_angles: tuple[float, float], hm: HeightMap | None) -> dict[str, float]:
    """What the robots know about spreading by the edge pi-pj (n points from
    the edge into the fabric)."""
    pi, pj, n = (np.asarray(a, float) for a in (pi, pj, n))
    d = float(np.linalg.norm(pj - pi))
    u = (pj - pi) / max(d, 1e-9)
    rel = inner - pi
    s, t = rel @ n, rel @ u
    hull = cv2.convexHull(outline.astype(np.float32))
    to_home = home - inner.mean(axis=0)
    f = {
        "edge_len": d,
        "bulk_side": float(np.mean(s > -0.02)),
        "depth_behind": float(np.percentile(s, 95)),  # how far the fabric reaches behind the edge
        "width_ratio": d / max(float(np.ptp(t)), 1e-3),
        "corner_angle": float(np.mean(corner_angles)) / 180.0,
        "toward_home": float(-n @ to_home / max(np.linalg.norm(to_home), 1e-6)) if np.linalg.norm(to_home) > 0.1 else 0.0,
        "area": area,
        "solidity": area / max(float(cv2.contourArea(hull)), 1e-6),
        "pieces": float(pieces),
    }
    if hm is not None:
        ex = hm.excess()
        band = inner[(s >= 0) & (s < 0.08) & (t > -0.02) & (t < d + 0.02)]
        behind = inner[(s >= 0.08) & (s < 0.3)]
        hb = hm.sample(band, ex) if len(band) else np.array([np.nan])
        hk = hm.sample(behind, ex) if len(behind) else np.array([np.nan])
        ha = hm.sample(inner, ex)
        near = np.concatenate([hm.sample(pi + np.array([dx, dy]) * 0.03, ex) for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]]
                              + [hm.sample(pj + np.array([dx, dy]) * 0.03, ex) for dx, dy in [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]])
        f.update({
            "h_band": _mean(hb), "thick_band": _frac(hb, lambda x: x > THICK),
            "thick_behind": _frac(hk, lambda x: x > THICK), "h_corners": _mean(near),
            "thick_all": _frac(ha, lambda x: x > THICK), "h_max_band": float(np.nanmax(hb)) if np.isfinite(hb).any() else np.nan,
            "seen_band": float(np.mean(np.isfinite(hb))),
        })
    return f


class EdgeScorer:
    """Linear model on standardised features (+ squares), predicting the gain
    in flat area. Missing values are filled with the training mean."""

    def __init__(self, data: dict):
        self.names = data["features"]
        self.mean = np.array(data["mean"])
        self.std = np.array(data["std"])
        self.w = np.array(data["weights"])
        self.b = float(data["bias"])
        self.info = data.get("info", {})

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "EdgeScorer | None":
        return cls(json.loads(Path(path).read_text())) if Path(path).exists() else None

    @staticmethod
    def expand(f: dict, names: list[str]) -> np.ndarray:
        """Feature values by name; 'x^2' is x squared, 'x*y' is x times y."""
        def one(k):
            if k.endswith("^2"):
                return f.get(k[:-2], np.nan) ** 2
            if "*" in k:
                a, b = k.split("*")
                return f.get(a, np.nan) * f.get(b, np.nan)
            return f.get(k, np.nan)
        return np.array([one(k) for k in names], float)

    def predict(self, f: dict) -> float:
        x = self.expand(f, self.names)
        x = np.where(np.isfinite(x), x, self.mean)
        return float(((x - self.mean) / self.std) @ self.w + self.b)


def fit_ridge(X: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mean = np.nanmean(X, axis=0)
    X = np.where(np.isfinite(X), X, mean)
    std = X.std(axis=0) + 1e-9
    Z = (X - mean) / std
    b = float(y.mean())
    w = np.linalg.solve(Z.T @ Z + lam * len(y) * np.eye(Z.shape[1]), Z.T @ (y - b))
    return mean, std, w, b


def corner_angle(a, b, c) -> float:
    ea, ec = np.asarray(a) - b, np.asarray(c) - b
    return math.degrees(math.acos(np.clip(ea @ ec / (np.linalg.norm(ea) * np.linalg.norm(ec) + 1e-9), -1, 1)))


# ------------------------------------------------------------------ probing an edge
def _raster(pieces: list[np.ndarray], lo: np.ndarray, res: float, shape: tuple[int, int]) -> np.ndarray:
    """Fabric mask on a world grid (rows = x, cols = y) from outline polygons."""
    m = np.zeros(shape, np.uint8)
    for poly in pieces:
        if len(poly) >= 3:
            q = np.round((np.asarray(poly) - lo) / res * 8).astype(np.int32)[:, ::-1]  # (col=y, row=x), 1/8 px
            cv2.fillPoly(m, [q], 1, shift=3)
    return m.astype(bool)


def probe_features(before, during, grabs, n, tips, forces, pulled: float, taut: bool) -> dict[str, float]:
    """What the robots learn by lifting an edge ~10 cm and pulling it straight,
    before committing to drawing the garment out by it.

    before/during: the ceiling camera's view of the garment (ClothObservation,
    `during` may be None if the lifted fabric hid it); grabs: the two grab
    points; n: from the edge into the fabric; tips: the two fingertips (world
    xy) now; forces: the cloth's pull on each fingertip (N, world)."""
    pi, pj = (np.asarray(g, float) for g in grabs)
    n = np.asarray(n, float)
    d0 = float(np.linalg.norm(pj - pi))
    F = np.asarray(forces, float).reshape(2, 3)
    f = {
        "p_pulled": float(pulled),
        "p_taut": float(taut),
        "p_span": float(np.linalg.norm(np.asarray(tips[1]) - np.asarray(tips[0]))) / max(d0, 1e-3),
        "p_load": float(max(0.0, -F[:, 2].sum())),  # weight of the fabric hanging from the edge
        "p_drag": float(F[:, :2].sum(axis=0) @ n),  # how hard the fabric behind pulls back toward the bulk
        "p_tension": float(np.linalg.norm(F[0, :2] - F[1, :2]) / 2),  # pull along the edge, between the robots
    }
    if during is None:
        f.update(p_seen=0.0)
        return f
    p0 = before.piece_outlines or [before.outline]
    p1 = during.piece_outlines or [during.outline]
    allp = np.concatenate(p0 + p1)
    res = 0.01
    lo = allp.min(axis=0) - 0.05
    shape = tuple(np.ceil((allp.max(axis=0) + 0.05 - lo) / res).astype(int) + 1)
    m0, m1 = _raster(p0, lo, res, shape), _raster(p1, lo, res, shape)
    union = max(int((m0 | m1).sum()), 1)
    mid = (pi + pj) / 2

    def behind(v):
        pts = v.inner_points if v.inner_points is not None and len(v.inner_points) else v.outline
        s = (pts - mid) @ n
        return float(np.percentile(s, 95)), float(np.mean(s > -0.02))

    db0, bs0 = behind(before)
    db1, bs1 = behind(during)
    f.update({
        "p_seen": 1.0,
        "p_area_ratio": during.area / max(before.area, 1e-6),
        "p_moved": 1.0 - float((m0 & m1).sum()) / union,  # share of the garment that shifted when lifted
        "p_pieces": float(during.pieces),
        "p_depth_change": db1 - db0,
        "p_bulk_change": bs1 - bs0,
    })
    return f
