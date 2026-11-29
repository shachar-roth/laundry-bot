"""Inverse / forward kinematics for the planar 3-joint arm.

Joint convention: every joint pitches about the robot's -y axis, so a positive
angle lifts the link. q3 (wrist) is always chosen so the finger points straight
down, which is what you want for pinching cloth off a flat surface.
"""
from __future__ import annotations

import math

import numpy as np

from .geometry import RobotGeometry


class Unreachable(ValueError):
    pass


HAND_DOWN = -math.pi / 2


def _in_range(q: float, rng) -> bool:
    return rng is None or rng[0] - 1e-9 <= q <= rng[1] + 1e-9


def arm_ik(g: RobotGeometry, r: float, z: float, hand: float = HAND_DOWN) -> np.ndarray:
    """Joint angles (q1, q2, q3) that put the fingertip at reach r, height z with
    the hand (wrist -> fingertip) pointing at angle `hand` from horizontal
    (default: straight down). Elbow-up solution; respects the joint limits.
    """
    wx = r - g.mount_x - g.finger * math.cos(hand)
    wz = z - g.mount_z - g.finger * math.sin(hand)
    d = math.hypot(wx, wz)
    if d > g.l1 + g.l2 - 1e-3 or d < abs(g.l1 - g.l2) + 0.02:
        raise Unreachable(f"tip (r={r:.3f}, z={z:.3f}) is out of reach")
    c = (d * d - g.l1**2 - g.l2**2) / (2 * g.l1 * g.l2)
    q2 = -math.acos(max(-1.0, min(1.0, c)))
    q1 = math.atan2(wz, wx) - math.atan2(g.l2 * math.sin(q2), g.l1 + g.l2 * math.cos(q2))
    q3 = hand - HAND_DOWN - q1 - q2
    if not (_in_range(q1, g.q1_range) and _in_range(q2, g.q2_range) and _in_range(q3, g.q3_range)):
        raise Unreachable(f"tip (r={r:.3f}, z={z:.3f}) needs joint angles outside the arm's limits")
    return np.array([q1, q2, q3])


def arm_ik_auto(g: RobotGeometry, r: float, z: float) -> np.ndarray:
    """Like arm_ik, but if the hand can't point straight down there, tilt it
    forward step by step (fine while carrying cloth) until it works."""
    for deg in range(0, 100, 5):
        try:
            return arm_ik(g, r, z, HAND_DOWN + math.radians(deg))
        except Unreachable:
            continue
    raise Unreachable(f"tip (r={r:.3f}, z={z:.3f}) is out of reach at any hand angle")


def arm_fk(g: RobotGeometry, q) -> tuple[float, float]:
    """Fingertip (r, z) for joint angles q."""
    q1, q2, q3 = q
    wx = g.l1 * math.cos(q1) + g.l2 * math.cos(q1 + q2)
    wz = g.l1 * math.sin(q1) + g.l2 * math.sin(q1 + q2)
    hand = q1 + q2 + q3 + HAND_DOWN
    return g.mount_x + wx + g.finger * math.cos(hand), g.mount_z + wz + g.finger * math.sin(hand)


def max_reach(g: RobotGeometry, z: float, hand_down: bool = True) -> float:
    """Farthest reach (m from base centre) at fingertip height z."""
    solve = (lambda r: arm_ik(g, r, z)) if hand_down else (lambda r: arm_ik_auto(g, r, z))
    best = 0.0
    for r in np.arange(0.0, 1.2, 0.002):
        try:
            solve(r)
            best = r
        except Unreachable:
            pass
    return float(best)


def max_height(g: RobotGeometry, r: float) -> float:
    """Highest fingertip at reach r (hand at any feasible angle)."""
    best = -1.0
    for z in np.arange(0.0, 1.0, 0.005):
        try:
            arm_ik_auto(g, r, z)
            best = z
        except Unreachable:
            pass
    return float(best)
