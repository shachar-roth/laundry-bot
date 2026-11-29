"""A small learned image model for choosing which edge to spread a garment by.

For each candidate edge the robots build an edge-aligned patch: the edge runs
along the patch's x axis (grab points at +-half its length), the fabric lies
in +y. Channels:

    0  fabric (from the ceiling camera's outline of the garment)
    1  height of the fabric above one layer (wrist-camera height map)
    2  where the wrist cameras saw the fabric
    3  the grab segment

plus a few numbers (edge length, which way home is, corner angle, garment
type). A small CNN predicts how much more flat area spreading by this edge
gains than the other candidates. Trained in scripts/train_edge_net.py on
side-by-side simulated spreads; inference here is plain numpy, so the robot
doesn't need a deep learning library.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

NET_PATH = Path(__file__).parent / "models" / "edge_net.npz"

SIZE = 40  # patch pixels per side
ALONG = (-0.45, 0.45)  # metres along the edge
INTO = (-0.15, 0.75)  # metres from the edge into the fabric
SCALARS = ["hand_score", "edge_len", "toward_home", "corner_angle", "width_ratio", "bulk_side", "depth_behind", "area",
           "is_towel", "is_shirt", "is_pants"]
H_SCALE = 0.03  # metres of extra height -> 1.0


def _to_patch(P: np.ndarray, m: np.ndarray, u: np.ndarray, n: np.ndarray) -> np.ndarray:
    """World points -> patch pixel coordinates (x along the edge, y into the fabric)."""
    rel = np.atleast_2d(P) - m
    a, b = rel @ u, rel @ n
    x = (a - ALONG[0]) / (ALONG[1] - ALONG[0]) * SIZE - 0.5
    y = (b - INTO[0]) / (INTO[1] - INTO[0]) * SIZE - 0.5
    return np.stack([x, y], axis=1)


def edge_patch(pi, pj, n, pieces: list[np.ndarray], hm_lo, hm_res, hm_excess) -> np.ndarray:
    """4 x SIZE x SIZE float32 patch for the edge pi-pj (n points into the fabric)."""
    pi, pj, n = (np.asarray(x, float) for x in (pi, pj, n))
    m = (pi + pj) / 2
    u = pj - pi
    u /= max(np.linalg.norm(u), 1e-9)
    if u[0] * n[1] - u[1] * n[0] < 0:  # keep a right-handed frame (so a flip is the only symmetry)
        u = -u
    out = np.zeros((4, SIZE, SIZE), np.float32)
    mask = np.zeros((SIZE, SIZE), np.uint8)
    for poly in pieces:
        if len(poly) >= 3:
            q = np.round(_to_patch(poly, m, u, n) * 8).astype(np.int32)  # sub-pixel accuracy
            cv2.fillPoly(mask, [q], 1, lineType=cv2.LINE_8, shift=3)
    out[0] = mask
    # sample the height map at every patch pixel centre
    gx, gy = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
    a = ALONG[0] + gx / SIZE * (ALONG[1] - ALONG[0])
    b = INTO[0] + gy / SIZE * (INTO[1] - INTO[0])
    W = m + a[..., None] * u + b[..., None] * n
    if hm_excess is not None and np.size(hm_excess):
        ij = np.floor((W - np.asarray(hm_lo)) / hm_res).astype(int)
        ok = (ij >= 0).all(-1) & (ij[..., 0] < hm_excess.shape[0]) & (ij[..., 1] < hm_excess.shape[1])
        h = np.full((SIZE, SIZE), np.nan)
        h[ok] = hm_excess[ij[ok][:, 0], ij[ok][:, 1]]
        seen = np.isfinite(h)
        out[1] = np.where(seen, np.clip(h, -0.01, 0.06) / H_SCALE, 0.0)
        out[2] = seen
    g = np.round(_to_patch(np.stack([pi, pj]), m, u, n)).astype(int)
    cv2.line(out[3], tuple(g[0]), tuple(g[1]), 1.0, 1)
    return out


def scalars(f: dict) -> np.ndarray:
    return np.array([float(f.get(k, 0.0)) if np.isfinite(f.get(k, 0.0)) else 0.0 for k in SCALARS], np.float32)


def decision_inputs(z) -> tuple[np.ndarray, np.ndarray]:
    """Patches and scalars for every candidate in a saved decision (.npz from spread_run --dump-decision)."""
    lens = z["piece_len"]
    pieces = np.split(z["outline"], np.cumsum(lens)[:-1])
    feats = json.loads(str(z["features"]))
    P = np.stack([edge_patch(g[0], g[1], nn, pieces, z["hm_lo"], float(z["hm_res"]), z["hm_excess"])
                  for g, nn in zip(z["grabs"], z["normals"])]) if len(feats) else np.zeros((0, 4, SIZE, SIZE), np.float32)
    S = np.stack([scalars(f) for f in feats]) if feats else np.zeros((0, len(SCALARS)), np.float32)
    return P, S


# ------------------------------------------------------------------ numpy inference
def _conv(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """3x3 'same' convolution, x: (C, H, W), w: (O, C, 3, 3)."""
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.stack([xp[:, i:i + H, j:j + W] for i in range(3) for j in range(3)], axis=1)  # C, 9, H, W
    return np.einsum("ocn,cnhw->ohw", w.reshape(w.shape[0], C, 9), cols, optimize=True) + b[:, None, None]


def _pool(x: np.ndarray) -> np.ndarray:
    C, H, W = x.shape
    return x[:, :H // 2 * 2, :W // 2 * 2].reshape(C, H // 2, 2, W // 2, 2).max(axis=(2, 4))


class EdgeNet:
    """Numpy forward pass of the ensemble trained by scripts/train_edge_net.py."""

    def __init__(self, params: dict):
        self.info = json.loads(str(params["info"])) if "info" in params else {}
        self.scale = float(self.info.get("scale", 0.05))
        self.members = []
        for e in range(int(self.info.get("members", 1))):
            self.members.append({k.split("/", 1)[1]: np.asarray(v, np.float32) for k, v in params.items() if k.startswith(f"m{e}/")})

    @classmethod
    def load(cls, path: Path = NET_PATH) -> "EdgeNet | None":
        return cls(dict(np.load(path))) if Path(path).exists() else None

    @staticmethod
    def _forward(p: dict, patch: np.ndarray, s: np.ndarray) -> float:
        x = patch.astype(np.float32)
        for k in range(3):
            x = _pool(np.maximum(_conv(x, p[f"conv{k}.weight"], p[f"conv{k}.bias"]), 0))
        z = np.concatenate([x.ravel(), (s - p["s_mean"]) / p["s_std"]])
        z = np.maximum(p["fc1.weight"] @ z + p["fc1.bias"], 0)
        return float((p["fc2.weight"] @ z + p["fc2.bias"])[0])

    def predict(self, patch: np.ndarray, s: np.ndarray) -> float:
        """Predicted extra gain in flat fraction over the other candidates; averaged
        over the ensemble and the mirror image (grab points swapped: the same action)."""
        flipped = np.ascontiguousarray(patch[:, :, ::-1])
        v = [0.5 * (self._forward(p, patch, s) + self._forward(p, flipped, s)) for p in self.members]
        return float(np.mean(v)) * self.scale
