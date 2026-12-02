"""What each garment looks like laid out flat, as the director knows it.

A real household registers each garment once (laid flat under the ceiling
camera) - sorting by person needs to know every garment anyway - so the
director can compare what it sees with the garment's own flat shape. Here the
profiles are the simulator's garment shapes (laundrybot/sim/garments.py builds
its meshes from these same outlines).

Outlines: counter-clockwise polygons in metres, laid out with the top toward +y.
"""
from __future__ import annotations

import math

import numpy as np


def tshirt_outline(
    body_width=0.50, length=0.70, sleeve_length=0.20, sleeve_width=0.17, sleeve_angle_deg=-25.0, neck_width=0.18, neck_depth=0.065
) -> np.ndarray:
    """T-shirt silhouette, laid flat, collar toward +y. Counter-clockwise polygon (N x 2)."""
    b, top = body_width / 2, length / 2
    a = math.radians(sleeve_angle_deg)
    d = np.array([math.cos(a), math.sin(a)])  # along the sleeve
    nrm = np.array([-d[1], d[0]])  # across the sleeve opening (points up)
    armpit = np.array([b, top - 0.21])
    tip_low = armpit + sleeve_length * d
    tip_high = tip_low + sleeve_width * nrm
    shoulder_y = top - 0.02
    shoulder = tip_high - ((shoulder_y - tip_high[1]) / -d[1]) * d  # sleeve top seam meets the body
    nw = neck_width / 2
    neck = [(nw * math.cos(t), top + 0.015 - neck_depth * math.sin(t)) for t in np.linspace(0, math.pi / 2, 5)]
    right = [(0.0, -top), (b, -top), tuple(armpit), tuple(tip_low), tuple(tip_high), tuple(shoulder), (nw, top + 0.015)] + neck[1:]
    # right half goes bottom-centre -> up the right side -> neck centre; mirror for the left half
    left = [(-x, y) for x, y in reversed(right[1:-1])]
    return np.array(right + left, dtype=float)


def pants_outline(waist=0.40, hip=0.46, length=1.0, rise=0.28, hem=0.20, hem_splay=0.04) -> np.ndarray:
    """Trousers laid flat, waistband toward +y, legs slightly apart. Counter-clockwise."""
    top = length / 2
    crotch = (0.0, top - rise)
    outer_hem_x = hip / 2 + hem_splay
    right = [crotch, (outer_hem_x - hem, -top), (outer_hem_x, -top), (hip / 2, top - rise + 0.06), (waist / 2, top)]
    left = [(-x, y) for x, y in reversed(right[1:])]
    return np.array(right + left, dtype=float)


def towel_outline(width=0.50, length=0.70) -> np.ndarray:
    w, h = width / 2, length / 2
    return np.array([(-w, -h), (w, -h), (w, h), (-w, h)], dtype=float)


def outline(item: str) -> np.ndarray:
    return {"towel": towel_outline, "shirt": tshirt_outline, "pants": pants_outline}[item]()


def part_of(item: str, pts: np.ndarray) -> list[str]:
    """Name the part of the flat garment each point (garment frame, Nx2) lies in."""
    pts = np.atleast_2d(pts)
    out = []
    for x, y in pts:
        if item == "shirt":
            out.append("left sleeve" if x < -0.25 else "right sleeve" if x > 0.25 else ("top of body" if y > 0 else "bottom of body"))
        elif item == "pants":
            out.append("seat" if y > 0.5 - 0.28 else ("left leg" if x < 0 else "right leg") + (" (lower)" if y < -0.15 else " (upper)"))
        else:
            out.append(("top" if y > 0 else "bottom") + (" left" if x < 0 else " right") + " corner")
    return out
