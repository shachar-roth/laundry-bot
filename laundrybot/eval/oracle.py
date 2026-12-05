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

For the move lab (finding moves that work, recognition aside) each flap also
carries `hints`: every mesh point's position now, where it belongs, whether it
lies on the top layer (a pinch would take it), whether it is on the garment's
edge, and which points are the flap's and which the body's. Where a point
belongs: a robust rigid fit of the body fabric (mirrored if the garment lies
face down) (fitted again without what
lies out of place, e.g. the part of a flap that settled flat next to its
crease and no longer counts as flipped). The flap's direction (where to unfold
it toward) is the mean way its points have to move.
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


def _fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid 2D fit (rotation, translation) taking src onto dst."""
    sm, dm = src.mean(axis=0), dst.mean(axis=0)
    H = (src - sm).T @ (dst - dm)
    R = _rot(math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1]))
    return R, dm - R @ sm


def _robust_fit(src: np.ndarray, dst: np.ndarray, iters: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """_fit, again and again without the points that lie far from where the fit puts them."""
    keep = np.ones(len(src), bool)
    R, t = _fit(src, dst)
    for _ in range(iters):
        res = np.linalg.norm(src @ R.T + t - dst, axis=1)
        new = res < max(0.04, 2.5 * float(np.median(res[keep])))
        if new.sum() < 3 or (new == keep).all():
            break
        keep = new
        R, t = _fit(src[keep], dst[keep])
    return R, t


MOVED = 0.04  # m: a point this far from where it belongs is out of place
FLAT = 0.7  # mean |normal z| of a point's triangles: at least this to pinch it (a curled edge stands up)


def _out_of_place_region(seed: np.ndarray, off: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The points joined (through mesh edges) to `seed` by points out of place:
    a flap together with the part of it that settled flat next to the crease."""
    nbr = defaultdict(set)
    for i, j, k in tris:
        nbr[i].update((j, k))
        nbr[j].update((i, k))
        nbr[k].update((i, j))
    region = seed.copy()
    stack = list(np.flatnonzero(seed & off))
    while stack:
        v = stack.pop()
        for w in nbr[v]:
            if off[w] and not region[w]:
                region[w] = True
                stack.append(w)
    return region


TOP_NEAR, TOP_ABOVE = 0.03, 0.004  # m: a point with fabric this close (xy) and this much higher is not on top


def _mesh_hints(P: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(on the top layer, on the garment's edge) for every mesh point."""
    d = np.linalg.norm(P[:, None, :2] - P[None, :, :2], axis=2)
    higher = (d < TOP_NEAR) & (P[None, :, 2] > P[:, None, 2] + TOP_ABOVE)
    count = defaultdict(int)
    for i, j, k in tris:
        for e in ((i, j), (j, k), (k, i)):
            count[tuple(sorted(e))] += 1
    edge = np.zeros(len(P), bool)
    for e, c in count.items():
        if c == 1:
            edge[list(e)] = True
    return ~higher.any(axis=1), edge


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
    top, edge = _mesh_hints(P, tris)
    # flat enough to pinch: the fabric around the point faces up or down, not a curled-up edge
    vn = np.zeros(len(P))
    vc = np.zeros(len(P))
    for k in range(3):
        np.add.at(vn, tris[:, k], np.abs(nz))
        np.add.at(vc, tris[:, k], 1.0)
    flat = vn / np.maximum(vc, 1) >= FLAT
    flap_any = np.zeros(len(P), bool)
    flap_any[np.unique(tris[flipped].ravel())] = True
    is_body = np.zeros(len(P), bool)
    is_body[body_v] = True
    is_body &= ~flap_any
    # a garment lying face down is the mirror image of its flat layout: fit the mirrored layout
    mirror = np.array([1.0, 1.0]) if body_up else np.array([1.0, -1.0])
    if len(body_v) >= 3:
        Rg, tg = _robust_fit(local[body_v] * mirror, P[body_v, :2])
        goal_all = (local * mirror) @ Rg.T + tg
    else:
        Rg, tg = None, None
        goal_all = P[:, :2].copy()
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
        move = (goal_all[fv] - fxy).mean(axis=0)  # the way the flap has to go, from where it belongs
        if np.linalg.norm(move) > 0.03:
            u = move / np.linalg.norm(move)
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
        flap = np.zeros(len(P), bool)
        flap[fv] = True
        off = np.linalg.norm(goal_all - P[:, :2], axis=1) > MOVED
        m.hints = {"xy": P[:, :2].copy(), "goal": goal_all, "goal_all": goal_all, "flat": flat,
                   "tris": tris, "tri_flat": np.abs(nz) >= FLAT,
                   "moved": _out_of_place_region(flap, off, tris), "top": top, "edge": edge,
                   "flap": flap, "body": is_body & ~flap, "rest": local}
        missing.append(m)
    missing.sort(key=lambda m: -m.area)
    # where the flat garment lies now (for drawing): the rigid fit of its body vertices
    if Rg is not None:
        yaw_now = math.atan2(Rg[1, 0], Rg[0, 0])
        origin = tg
    else:
        yaw_now, origin = float(yaw), np.asarray(centre, float)
    template = (profile_outline(item) * mirror) @ _rot(yaw_now).T + origin
    return GarmentCheck(item, float(coverage), 1.0, 1.0, origin, float(yaw_now), template, missing)
