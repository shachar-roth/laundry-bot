"""Physical dimensions of one robot ("arm on wheels").

These numbers are shared by the simulator (to build the model) and by the
director (to plan motions), exactly as a real robot's spec sheet would be.

Kinematic layout of the arm
---------------------------
The arm is planar: three pitch joints (shoulder, elbow, wrist) acting in the
robot's forward/up plane, plus a gripper. This matches the pitch joints of an
SO-100/SO-101 arm (shoulder_lift, elbow_flex, wrist_flex) with its pan and roll
joints held at zero. Sideways reach comes from turning the holonomic base
instead, so the arm stays simple.

Frames: robot frame x = forward, y = left, z = up, origin on the floor under the
base centre. "Reach" r is the forward distance of the fingertip from the base
centre; z is fingertip height above the floor.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RobotGeometry:
    # Base (rectangular, holonomic like LeKiwi's three omni-wheels)
    base_half_length: float = 0.16
    base_half_width: float = 0.13
    base_height: float = 0.10

    # ArUco marker on the base's top plate, at the rear (away from the arm)
    marker_size: float = 0.11  # outer black square, metres
    marker_offset_x: float = -0.075  # marker centre, in robot frame
    # Raise the marker on a mast above everything the arm (and lifted cloth)
    # can reach, so a camera looking from the side can never see it covered.
    marker_mast: float = 0.0

    # Arm
    mount_x: float = 0.14  # shoulder position, robot frame
    mount_z: float = 0.16
    l1: float = 0.24  # upper arm
    l2: float = 0.24  # forearm
    finger: float = 0.08  # wrist joint -> fingertip (kept vertical)

    # Joint limits in this file's convention (q1 = upper-arm elevation from
    # horizontal, q2/q3 = relative elbow/wrist bends; positive lifts). None = loose.
    q1_range: tuple[float, float] | None = None
    q2_range: tuple[float, float] | None = None
    q3_range: tuple[float, float] | None = None
    max_speed: float = 0.25  # base, m/s
    home_tip: tuple[float, float] = (0.45, 0.25)  # arm parked: reach, height
    name: str = "legacy sim arm"

    @property
    def marker_z(self) -> float:
        return self.base_height + 0.002 + self.marker_mast

    @property
    def footprint_radius(self) -> float:
        """Radius of the circle that contains the base at any heading."""
        return math.hypot(self.base_half_length, self.base_half_width)


LEGACY_GEOMETRY = RobotGeometry()

# The real hardware we plan to buy: a TheRobotStudio SO-101 arm on a LeRobot
# LeKiwi base. Arm numbers are measured from the official MuJoCo model
# (google-deepmind/mujoco_menagerie robotstudio_so101, derived from
# TheRobotStudio/SO-ARM100): upper arm 11.6 cm, forearm 13.5 cm, wrist-flex to
# grasp point 16.1 cm, shoulder-lift axis 11.7 cm above the arm's base plate and
# 3 cm forward of the pan axis; joint ranges +-100/97/95 deg mapped into our
# convention (real = offset - ours, see laundrybot/kinematics.py). Base numbers
# from LeRobot's LeKiwi code (wheel radius 5 cm, wheels 12.5 cm from centre,
# ~0.23 m/s top speed) and a reseller's 33 x 33 x 12 cm.
# ESTIMATES, to measure on a real kit: arm plate height on the base (12 cm) and
# how far forward of the base centre the arm's pan axis sits (8 cm).
SO101_LEKIWI = RobotGeometry(
    base_half_length=0.165,
    base_half_width=0.145,
    base_height=0.12,
    marker_size=0.11,
    marker_offset_x=-0.08,
    mount_x=0.08 + 0.0304,
    mount_z=0.12 + 0.1166,
    l1=0.116,
    l2=0.135,
    finger=0.1606,
    q1_range=(1.3270 - 1.7453, 1.3270 + 1.7453),
    q2_range=(-1.2885 - 1.69, -1.2885 + 1.69),
    q3_range=(0.0366 + math.pi / 2 - 1.6581, 0.0366 + math.pi / 2 + 1.6581),
    max_speed=0.20,
    home_tip=(0.28, 0.16),
    name="SO-101 on LeKiwi",
)

DEFAULT_GEOMETRY = SO101_LEKIWI
