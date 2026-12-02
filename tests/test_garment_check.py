"""The flat-shape check on synthetic folds: fold one part of the flat mesh over
a line, look at it from above, and check what it says is missing and how to
pull it out."""
import math

import cv2
import numpy as np
import pytest

from laundrybot.garment_check import check
from laundrybot.garment_profiles import outline
from laundrybot.sim.garments import mesh_polygon


def seen_from_above(item, flap, line_p, line_n, yaw=0.7, shift=(0.3, -0.2)):
    """Fold the vertices where flap(xy) is true across the line (point, normal), turn and move
    the garment, and return its visible outline pieces the way the camera detector would."""
    pts, tris = mesh_polygon(outline(item), 0.02)
    pts = pts.copy()
    f = flap(pts)
    d = (pts[f] - line_p) @ line_n
    pts[f] -= 2 * d[:, None] * line_n
    c, s = math.cos(yaw), math.sin(yaw)
    pts = pts @ np.array([[c, -s], [s, c]]).T + np.asarray(shift)
    res, lo = 0.005, pts.min(axis=0) - 0.05
    m = np.zeros(tuple((np.ceil((pts.max(axis=0) + 0.05 - lo) / res)).astype(int)[::-1]), np.uint8)
    for t in tris:
        cv2.fillPoly(m, [np.round((pts[t] - lo) / res).astype(np.int32).reshape(-1, 1, 2)], 1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    to_world = lambda v: np.asarray(v, float) @ np.array([[c, -s], [s, c]]).T
    return [lo + cn[:, 0, :] * res for cn in cnts if cv2.contourArea(cn) > 20], to_world


def test_flat_garments_are_complete():
    for item in ("towel", "shirt", "pants"):
        vis, _ = seen_from_above(item, lambda p: np.zeros(len(p), bool), np.zeros(2), np.array([1.0, 0.0]))
        r = check(item, vis)
        assert r.coverage > 0.93, r.summary()
        assert not r.missing or r.missing[0].area < 0.015, r.summary()


@pytest.mark.parametrize("item, flap, p, n, part, pull", [
    ("shirt", lambda q: q[:, 0] < -0.25, (-0.25, 0.0), (1.0, 0.0), "left sleeve", (-1.0, 0.0)),
    ("pants", lambda q: (q[:, 1] < -0.15) & (q[:, 0] > 0), (0.0, -0.15), (0.0, 1.0), "right leg (lower)", (0.0, -1.0)),
    ("towel", lambda q: q[:, 0] + q[:, 1] > 0.35, (0.175, 0.175), (-1 / math.sqrt(2), -1 / math.sqrt(2)), "top right corner",
     (1 / math.sqrt(2), 1 / math.sqrt(2))),
])
def test_finds_the_folded_part_and_which_way_to_pull(item, flap, p, n, part, pull):
    vis, to_world = seen_from_above(item, flap, np.array(p), np.array(n))
    r = check(item, vis)
    assert r.missing, r.summary()
    m = r.missing[0]
    assert m.part == part, r.summary()
    assert float(m.direction @ to_world(pull)) > 0.8, (m.direction, to_world(pull))
    assert 0.05 < m.depth < 0.45


def test_towel_folded_in_half():
    # either half can be the one on top: any placement explains it, pulling out across the fold or the hems
    vis, to_world = seen_from_above("towel", lambda q: q[:, 1] > 0, np.zeros(2), np.array([0.0, -1.0]))
    r = check("towel", vis)
    assert 0.4 < r.coverage < 0.6, r.summary()
    assert abs(float(r.missing[0].direction @ to_world((0.0, 1.0)))) > 0.8, r.summary()
