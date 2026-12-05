"""Is the garment fully laid out? Compare what the camera sees with its flat shape.

After spreading, the outline from the ceiling camera is matched against the
garment's flat profile (laundrybot/garment_profiles.py): every rotation, every
position. A good placement covers the visible fabric, and where the fabric is
laid out its outline runs along the flat shape's own outline (hems); where it
doesn't, it ends at a fold. The parts of the flat shape left uncovered are what
is still folded (under or on top), each next to the fold line it hangs from.

The fix for a missing part (Unpiler.unfold_part) is turning a page: one robot
holds the fold line (the spine) down, the other pinches only the top layer near
where the doubled fabric ends (its free edge, from the wrist height map) and
carries it over the fold to the other side. That lays the garment flat whether
the flap was folded on top or tucked under. (Grabbing every layer at the fold
and pulling, the first version, can't work: the fold can't roll past the
gripper, so the pull only stretches the fabric.)

Pure geometry on a 1 cm grid; a learned model (trained on simulator renders,
where every pixel's garment part is known) could replace the fit later.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .garment_profiles import outline as profile_outline
from .garment_profiles import part_of

RES = 0.01  # metres per grid cell


@dataclass
class MissingPart:
    part: str  # which part of the flat garment, e.g. "left sleeve"
    area: float  # m^2 of the flat shape not covered
    centre: np.ndarray  # world xy of the missing area's middle
    crease: np.ndarray  # world xy: the fold line point to grab (on the visible outline)
    direction: np.ndarray  # unit vector: pull the fold this way
    depth: float  # how far the missing area reaches from the crease along direction (m)
    crease_ends: tuple = ()  # the two ends of the fold line (world xy)
    on_top: bool | None = None  # known side of the flap (only from the evaluation oracle; else unknown)
    hints: dict | None = None  # the oracle's full picture, for the move lab (see eval/oracle.py)


@dataclass
class GarmentCheck:
    item: str
    coverage: float  # fraction of the flat shape the visible fabric covers
    fit: float  # fraction of the visible fabric inside the fitted flat shape
    hem_match: float  # fraction of the visible outline lying on the flat shape's outline
    centre: np.ndarray  # fitted pose: where the flat garment's origin lies ...
    yaw: float  # ... and its rotation
    template: np.ndarray  # fitted flat outline, world Nx2 (for drawing)
    missing: list[MissingPart] = field(default_factory=list)

    def summary(self) -> str:
        parts = ", ".join(f"{m.part} {m.area * 1e4:.0f} cm^2" for m in self.missing) or "nothing"
        return f"{self.item}: {self.coverage:.0%} of its flat shape laid out (fit {self.fit:.0%}); missing: {parts}"


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _fill(polys: list[np.ndarray], lo: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Rasterise world polygons into a (rows=y, cols=x) mask."""
    m = np.zeros(shape, np.uint8)
    for p in polys:
        px = np.round((np.asarray(p) - lo) / RES).astype(np.int32)
        cv2.fillPoly(m, [px.reshape(-1, 1, 2)], 1)
    return m


def _edge(mask: np.ndarray) -> np.ndarray:
    return mask & (1 - cv2.erode(mask, np.ones((3, 3), np.uint8)))


def check(item: str, visible: list[np.ndarray], step_deg: float = 4.0, min_missing: float = 0.008,
          hem_weight: float = 0.5) -> GarmentCheck:
    """visible: the garment's outline pieces as the ceiling camera sees them (world Nx2 each)."""
    flat = profile_outline(item)
    radius = float(np.max(np.linalg.norm(flat, axis=1))) + 0.03
    pts = np.concatenate(visible)
    lo = pts.min(axis=0) - radius - 0.02
    hi = pts.max(axis=0) + radius + 0.02
    shape = (int(math.ceil((hi[1] - lo[1]) / RES)) + 1, int(math.ceil((hi[0] - lo[0]) / RES)) + 1)
    V = _fill(visible, lo, shape)
    n_vis = max(int(V.sum()), 1)
    V_edge = _edge(V).astype(np.float32)
    n_edge = max(float(V_edge.sum()), 1.0)
    Vf = V.astype(np.float32)

    k = int(math.ceil(radius / RES))  # template kernel: (2k+1)^2 cells, garment origin at its centre
    best = None
    for yaw in np.radians(np.arange(0.0, 360.0, step_deg)):
        poly = flat @ _rot(yaw).T
        T = _fill([poly], np.array([-k * RES, -k * RES]), (2 * k + 1, 2 * k + 1))
        T_hem = cv2.dilate(_edge(T), np.ones((3, 3), np.uint8)).astype(np.float32)  # +-1 cm
        # cross-correlation over every shift: overlap with the visible fabric, and visible outline on hems
        overlap = cv2.matchTemplate(np.pad(Vf, k), T.astype(np.float32), cv2.TM_CCORR)
        hems = cv2.matchTemplate(np.pad(V_edge, k), T_hem, cv2.TM_CCORR)
        score = overlap / n_vis + hem_weight * hems / n_edge
        i = np.unravel_index(int(np.argmax(score)), score.shape)
        if best is None or score[i] > best[0]:
            best = (float(score[i]), yaw, i, float(overlap[i]) / n_vis, float(hems[i]) / n_edge)
    _, yaw, (r, c), fit, hem = best
    origin = lo + np.array([c, r]) * RES  # result[r, c] puts the kernel's centre (the garment origin) on cell (r, c)
    template = flat @ _rot(yaw).T + origin
    T_full = _fill([template], lo, shape)
    coverage = float((T_full & V).sum()) / max(float(T_full.sum()), 1.0)

    # what of the flat shape isn't covered (1 cm slack for outline noise), in pieces
    gap = T_full & (1 - cv2.dilate(V, np.ones((3, 3), np.uint8)))
    gap = cv2.morphologyEx(gap, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(gap, connectivity=4)
    edge_rc = np.argwhere(_edge(V) > 0)
    edge_xy = lo + edge_rc[:, ::-1] * RES
    missing = []
    for j in range(1, n):
        area = stats[j, cv2.CC_STAT_AREA] * RES * RES
        if area < min_missing:
            continue
        rc = np.argwhere(labels == j)
        xy = lo + rc[:, ::-1] * RES
        centre = xy.mean(axis=0)
        # the fold: visible outline cells touching this gap (else the one nearest it)
        near = cv2.dilate((labels == j).astype(np.uint8), np.ones((5, 5), np.uint8))
        touch = edge_xy[near[edge_rc[:, 0], edge_rc[:, 1]] > 0]
        if len(touch) == 0:
            touch = edge_xy[[int(np.argmin(np.linalg.norm(edge_xy - centre, axis=1)))]]
        crease = touch[int(np.argmin(np.linalg.norm(touch - np.median(touch, axis=0), axis=1)))]
        d = centre - crease
        direction = d / max(float(np.linalg.norm(d)), 1e-6)
        depth = float(np.max((xy - crease) @ direction))
        side = np.array([-direction[1], direction[0]])
        ends = (touch[int(np.argmin(touch @ side))], touch[int(np.argmax(touch @ side))])
        local = (centre - origin) @ _rot(yaw)  # into the flat garment's own frame
        missing.append(MissingPart(part_of(item, local)[0], area, centre, crease, direction, depth, ends))
    missing.sort(key=lambda m: -m.area)
    return GarmentCheck(item, coverage, fit, hem, origin, float(yaw), template, missing)
