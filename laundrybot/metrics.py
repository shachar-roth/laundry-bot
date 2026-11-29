"""Ground-truth measurements of cloth, for evaluating simulations."""
from __future__ import annotations

import cv2
import numpy as np


def covered_area(vertices_xy: np.ndarray, triangles: np.ndarray, res: float = 0.005) -> float:
    """Floor area (m^2) a garment covers, seen from above."""
    pts = np.asarray(vertices_xy)[triangles]  # T x 3 x 2
    lo = pts.reshape(-1, 2).min(axis=0) - 0.05
    hi = pts.reshape(-1, 2).max(axis=0) + 0.05
    W, H = np.ceil((hi - lo) / res).astype(int)
    canvas = np.zeros((H, W), np.uint8)
    cv2.fillPoly(canvas, [((t - lo) / res).astype(np.int32) for t in pts], 1)
    return float(canvas.sum() * res * res)
