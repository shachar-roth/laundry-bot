"""A perfect fold check, from the simulator's ground truth (for evaluation only).

The real robots must recognise what is still folded from camera images
(garment_check.py, fold_class.py). This oracle answers the same questions
from the cloth mesh itself, so a run with it shows how far the fold-fix
moves get when recognition is perfect: the gap to a normal run is the
recognition problem, what's left is the moves.

- Folded flaps are the triangles lying upside down. The garment's own
  orientation is whichever side up most of its (rest) area lies. Flipped
  triangles that touch each other form one flap.
- The crease is where flipped and unflipped triangles share an edge.
- The flap belongs on the other side of the crease: direction points from
  the flap across it, and depth is how far the flap reaches from it.
- On top or tucked: the flap's height against the rest of the garment at
  the same spot.
- Coverage is the true one (the same measure as the trial's score).

Bunched or crumpled fabric that isn't flipped over is not a fold: the oracle
reports nothing for it, as there is no fold to fix.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from ..garment_check import GarmentCheck, MissingPart
from ..garment_profiles import outline as profile_outline
from ..garment_profiles import part_of

MIN_NORMAL = 0.3  # |normal z| below this: a vertical wall of a wrinkle, neither up nor down
NEAR = 0.025  # m: fabric of the garment's body this close (in xy) to a flap point lies over or under it


def _rot(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def _components(tri_ids: np.ndarray, tris: np.ndarray) -> list[np.ndarray]:
    """Groups of the given triangles that share an edge."""
    edge_tris = defaultdict(list)
    for t in tri_ids:
        a, b, c = tris[t]
        for e in ((a, b), (b, c), (c, a)):
            edge_tris[tuple(sorted(e))].append(t)
    nbr = defaultdict(set)
    for ts in edge_tris.values():
        for t in ts:
            nbr[t].update(ts)
    seen, out = set(), []
    for t in tri_ids:
        if t in seen:
            continue
        stack, comp = [t], []
        seen.add(t)
        while stack:
            u = stack.pop()
            comp.append(u)
            for w in nbr[u]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        out.append(np.array(comp))
    return out


def oracle_check(item: str, P: np.ndarray, rest: np.ndarray, tris: np.ndarray, centre, yaw: float,
                 coverage: float, min_area: float = 0.005) -> GarmentCheck:
    """P: current vertex positions (N x 3), rest: the flat garment's (N x 3, laid out at centre, yaw)."""
    P, rest, tris = np.asarray(P, float), np.asarray(rest, float), np.asarray(tris)
    # current normals, and each triangle's flat area
    a, b, c = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    n = np.cross(b - a, c - a)
    nz = n[:, 2] / np.maximum(np.linalg.norm(n, axis=1), 1e-12)
    ra, rb, rc = rest[tris[:, 0]], rest[tris[:, 1]], rest[tris[:, 2]]
    rn = np.cross(rb - ra, rc - ra)
    area = 0.5 * np.linalg.norm(rn, axis=1)
    nz = nz * np.sign(rn[:, 2] + 1e-12)  # relative to the triangle's orientation laid flat
    up, down = nz > MIN_NORMAL, nz < -MIN_NORMAL
    body_up = area[up].sum() >= area[down].sum()
    flipped = np.nonzero(down if body_up else up)[0]
    body = up if body_up else down
    local = (rest[:, :2] - np.asarray(centre, float)) @ _rot(yaw)  # the flat garment's own frame
    # each mesh edge -> its triangles, to find creases (flipped next to body)
    edge_tris = defaultdict(list)
    for t, (i, j, k) in enumerate(tris):
        for e in ((i, j), (j, k), (k, i)):
            edge_tris[tuple(sorted(e))].append(t)
    body_v = np.unique(tris[body].ravel())
    body_xy, body_z = P[body_v, :2], P[body_v, 2]
    missing = []
    for comp in _components(flipped, tris):
        flap_area = float(area[comp].sum())
        if flap_area < min_area:
            continue
        in_comp = set(comp.tolist())
        crease_v = set()
        for t in comp:
            i, j, k = tris[t]
            for e in ((i, j), (j, k), (k, i)):
                if any(body[u] for u in edge_tris[tuple(sorted(e))] if u not in in_comp):
                    crease_v.update(e)
        if not crease_v:
            continue  # a flipped island not joined to the body (e.g. through a twist): no crease to unfold over
        cv = np.array(sorted(crease_v))
        cxy = P[cv, :2]
        fv = np.unique(tris[comp].ravel())
        fxy = P[fv, :2]
        crease = np.median(cxy, axis=0)
        crease = cxy[int(np.argmin(np.linalg.norm(cxy - crease, axis=1)))]  # a real point on the crease
        # the crease line's direction: the crease points' main axis (or across the flap, if they're bunched)
        if len(cxy) >= 2 and np.ptp(cxy, axis=0).max() > 0.03:
            _, _, vt = np.linalg.svd(cxy - cxy.mean(axis=0))
            along = vt[0]
            u = np.array([-along[1], along[0]])
            if (fxy.mean(axis=0) - crease) @ u > 0:
                u = -u  # point away from the flap
        else:
            d = crease - fxy.mean(axis=0)
            u = d / max(float(np.linalg.norm(d)), 1e-9)
            along = np.array([-u[1], u[0]])
        depth = float(max(np.max((crease - fxy) @ u), 0.02))
        ends = (cxy[int(np.argmin(cxy @ along))], cxy[int(np.argmax(cxy @ along))])
        centre_xy = crease + u * 0.5 * depth  # where the flap belongs, laid out
        # on top or tucked: the flap's height against the body fabric at the same spots
        above = []
        for p in P[fv]:
            near = np.linalg.norm(body_xy - p[:2], axis=1) < NEAR
            if near.any():
                above.append(p[2] - float(np.median(body_z[near])))
        on_top = bool(np.median(above) >= 0) if above else True
        names = part_of(item, local[fv])
        part = max(set(names), key=names.count)
        m = MissingPart(part, flap_area, centre_xy, crease, u, depth, ends, on_top)
        missing.append(m)
    missing.sort(key=lambda m: -m.area)
    # where the flat garment lies now (for drawing): the rigid fit of its body vertices
    src, dst = local[body_v], P[body_v, :2]
    if len(src) >= 3:
        sm, dm = src.mean(axis=0), dst.mean(axis=0)
        H = (src - sm).T @ (dst - dm)
        yaw_now = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
        origin = dm - _rot(yaw_now) @ sm
    else:
        yaw_now, origin = float(yaw), np.asarray(centre, float)
    template = profile_outline(item) @ _rot(yaw_now).T + origin
    return GarmentCheck(item, float(coverage), 1.0, 1.0, origin, float(yaw_now), template, missing)
