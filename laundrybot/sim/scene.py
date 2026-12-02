"""Builds the MuJoCo world as an MJCF XML string.

Scene: a floor, a towel (MuJoCo 'flex' cloth), N robots, ArUco markers on the
floor corners and on each robot, a ceiling camera looking straight down and a
second 'view' camera for pretty videos.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..geometry import DEFAULT_GEOMETRY, RobotGeometry
from ..interfaces import ROD_GRIP_TILT, ROD_SIZE
from ..perception import ARUCO_DICT
from .garments import PantsSpec, ShirtSpec, TowelSpec  # noqa: F401  (re-exported)


@dataclass
class RobotSpec:
    name: str
    marker_id: int
    x: float
    y: float
    yaw: float
    colour: tuple = (0.95, 0.5, 0.1, 1.0)


@dataclass
class SceneSpec:
    garment: TowelSpec | ShirtSpec | PantsSpec = field(default_factory=TowelSpec)
    # Several garments at once (overrides `garment`). Flex k is named
    # "cloth" for k = 0, else f"cloth{k}"; its vertex bodies are <name>_<i>.
    garments: list | None = None
    # For building a pile: an invisible mocap "dropper" that can hold one
    # chosen vertex of each garment: {garment index: vertex index}.
    dropper_vertices: dict[int, int] | None = None
    robots: list[RobotSpec] = field(default_factory=list)
    geometry: RobotGeometry = DEFAULT_GEOMETRY
    # Floor markers {id: (x, y, size)} - their positions are "measured" once at install time
    floor_markers: dict[int, tuple[float, float, float]] = field(
        default_factory=lambda: {0: (-1.6, 1.25, 0.16), 1: (1.6, 1.25, 0.16), 2: (1.6, -1.25, 0.16), 3: (-1.6, -1.25, 0.16)}
    )
    # Printed markers taped low on the walls {id: (x, y, z, facing yaw, size)},
    # for the robots' front cameras. The director is NOT told where they are
    # (it maps them itself). None = a ring of them around the room.
    landmarks: dict[int, tuple[float, float, float, float, float]] | None = None
    camera_height: float = 2.6
    camera_fovy_deg: float = 62.0  # wide-ish lens: home ceilings are only ~2.6 m
    camera_res: tuple[int, int] = (1280, 960)  # (W, H)
    view_camera: str = 'pos="0 -2.9 2.1" xyaxes="1 0 0 0 0.6 0.8" fovy="50"'
    # Extra <option> attributes, e.g. a faster solver for big scenes
    solver_options: str = ""

    @property
    def garment_list(self) -> list:
        return self.garments if self.garments is not None else [self.garment]


LANDMARK_SIZE = 0.18  # fits on an A4 sheet
# the rod tool: 40 x 3 x 0.6 cm, held crosswise at the fingertip (half sizes; x along the hand's
# forward direction, y across). Drawn on the tip body, invisible until taken; the cloth sim has
# its own copy (newtonsim/cloth.py) that touches the fabric.
ROD_HALF = (ROD_SIZE[1] / 2, ROD_SIZE[0] / 2, ROD_SIZE[2] / 2)
ROD_SIGN = 1.0  # direction of the handle's bend about the hand's pitch axis
LANDMARK_FIRST_ID = 20


def room_half_size(spec: "SceneSpec") -> tuple[float, float]:
    """Half the room's size: the floor reaches 0.8 m past the floor markers."""
    return (max(abs(x) for x, _, _ in spec.floor_markers.values()) + 0.8,
            max(abs(y) for _, y, _ in spec.floor_markers.values()) + 0.8)


def wall_landmarks(spec: "SceneSpec", spacing: float = 1.3, z: float = 0.13, size: float = LANDMARK_SIZE):
    """A marker every ~`spacing` m along each wall, centred `z` above the floor
    (skirting-board height: the front camera is 10 cm up, tilted down, so a
    higher marker leaves the top of its view when the robot is near the wall)."""
    if spec.landmarks is not None:
        return spec.landmarks
    mx, my = room_half_size(spec)
    out, mid = {}, LANDMARK_FIRST_ID
    for (x0, y0), (x1, y1), yaw in [((-mx, my), (mx, my), -math.pi / 2), ((mx, -my), (-mx, -my), math.pi / 2),
                                    ((mx, my), (mx, -my), math.pi), ((-mx, -my), (-mx, my), 0.0)]:
        length = math.hypot(x1 - x0, y1 - y0)
        n = max(1, round(length / spacing) - 1)
        for k in range(1, n + 1):
            s = k / (n + 1)
            out[mid] = (x0 + (x1 - x0) * s, y0 + (y1 - y0) * s, z, yaw, size)
            mid += 1
    return out


def _wall_marker_xml(mid: int, x, y, z, yaw, size) -> str:
    """A marker standing upright, its printed face toward direction `yaw`."""
    ax = f"{-math.sin(yaw):.5f} {math.cos(yaw):.5f} 0 0 0 1"
    back = size * 8 / 6 / 2 + 0.02
    return (f'<body name="landmark{mid}" pos="{x:.4f} {y:.4f} {z:.4f}" xyaxes="{ax}">'
            f'<geom type="box" size="{back:.4f} {back:.4f} 0.002" pos="0 0 -0.003" rgba=".55 .55 .6 1" contype="0" conaffinity="0" mass="0"/>'
            + _marker_geoms(mid, size, 0.0, 0.0, 0.0, f"landmark{mid}") + "</body>")


def flex_name(k: int) -> str:
    return "cloth" if k == 0 else f"cloth{k}"


def _marker_geoms(marker_id: int, size: float, cx: float, cy: float, z: float, prefix: str) -> str:
    """An ArUco marker as a white plate with black boxes (no textures needed).

    Image row 0 (top of the printed marker) is placed toward +y, column 0
    toward -x, so seen from above (camera up = +y) the marker reads correctly.
    """
    bits = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(ARUCO_DICT), marker_id, 6)
    n = bits.shape[0]  # 6 cells incl. border
    cell = size / n
    plate = (n + 2) * cell  # one white cell of quiet zone each side
    out = [
        f'<geom name="{prefix}_plate" type="box" size="{plate/2:.5f} {plate/2:.5f} 0.0005" '
        f'pos="{cx:.5f} {cy:.5f} {z - 0.0006:.5f}" rgba="1 1 1 1" contype="0" conaffinity="0" mass="0"/>'
    ]
    for i in range(n):  # merge horizontal runs of black cells into one box
        j = 0
        while j < n:
            if bits[i, j] == 0:
                k = j
                while k < n and bits[i, k] == 0:
                    k += 1
                x0 = cx + (j - n / 2) * cell
                x1 = cx + (k - n / 2) * cell
                y = cy + (n / 2 - i - 0.5) * cell
                out.append(
                    f'<geom type="box" size="{(x1-x0)/2:.5f} {cell/2:.5f} 0.0005" pos="{(x0+x1)/2:.5f} {y:.5f} {z:.5f}" '
                    f'rgba="0 0 0 1" contype="0" conaffinity="0" mass="0"/>'
                )
                j = k
            else:
                j += 1
    return "\n".join(out)


def _robot_xml(r: RobotSpec, g: RobotGeometry) -> str:
    c = " ".join(f"{v:.3f}" for v in r.colour)
    hz = g.base_height / 2
    marker = _marker_geoms(r.marker_id, g.marker_size, g.marker_offset_x, 0.0, g.marker_z, f"{r.name}_marker")
    if g.marker_mast > 0:
        marker += (
            f'\n<geom type="cylinder" size="0.012 {g.marker_mast / 2:.4f}" pos="{g.marker_offset_x} 0 {g.base_height + g.marker_mast / 2:.4f}" '
            f'rgba=".3 .3 .3 1" contype="0" conaffinity="0" mass="0.1"/>'
        )
    wheels = "\n".join(
        f'<geom type="cylinder" size="0.04 0.012" pos="{0.1*math.cos(a):.3f} {0.1*math.sin(a):.3f} 0.04" '
        f'euler="{math.pi/2:.4f} 0 {a + math.pi/2:.4f}" rgba=".1 .1 .1 1" contype="0" conaffinity="0" mass="0"/>'
        for a in (0, 2 * math.pi / 3, 4 * math.pi / 3)
    )
    arm_geom = 'contype="0" conaffinity="0"'
    rng = lambda r_, default: f"{r_[0]:.4f} {r_[1]:.4f}" if r_ else default
    return f"""
    <body name="{r.name}" pos="{r.x:.4f} {r.y:.4f} 0">  <!-- initial yaw is set through the yaw joint -->
      <joint name="{r.name}_x" type="slide" axis="1 0 0"/>
      <joint name="{r.name}_y" type="slide" axis="0 1 0"/>
      <joint name="{r.name}_yaw" type="hinge" axis="0 0 1"/>
      <!-- chassis: collides with the cloth only (so driving over a towel drags it, like real wheels would) -->
      <geom name="{r.name}_chassis" type="box" size="{g.base_half_length} {g.base_half_width} {hz}" pos="0 0 {hz}"
            rgba=".22 .23 .26 1" contype="2" conaffinity="0" mass="6"/>
      {wheels}
      {marker}
      <geom type="box" size="0.035 0.035 {(g.mount_z - g.base_height)/2:.4f}" pos="{g.mount_x} 0 {(g.mount_z + g.base_height)/2:.4f}"
            rgba="{c}" {arm_geom} mass="0.2"/>
      <!-- front camera (LeKiwi standard: 640x480): front edge of the base, looking ahead, 20 deg down -->
      <camera name="{r.name}_front_cam" pos="{g.base_half_length:.3f} 0 {g.base_height:.3f}" xyaxes="0 -1 0 0.342 0 0.940" fovy="58"/>
      <body name="{r.name}_upper" pos="{g.mount_x} 0 {g.mount_z}" gravcomp="1">
        <joint name="{r.name}_q1" type="hinge" axis="0 -1 0" range="{rng(g.q1_range, '-1.4 2.4')}" damping="1" armature="0.01"/>
        <geom type="capsule" fromto="0 0 0 {g.l1} 0 0" size="0.018" rgba="{c}" {arm_geom} mass="0.3"/>
        <body name="{r.name}_fore" pos="{g.l1} 0 0" gravcomp="1">
          <joint name="{r.name}_q2" type="hinge" axis="0 -1 0" range="{rng(g.q2_range, '-3.0 0.6')}" damping="1" armature="0.01"/>
          <geom type="capsule" fromto="0 0 0 {g.l2} 0 0" size="0.015" rgba="{c}" {arm_geom} mass="0.2"/>
          <body name="{r.name}_wrist" pos="{g.l2} 0 0" gravcomp="1">
            <!-- wrist camera (LeKiwi standard: 480x640 portrait): behind the finger, looking along the hand,
                 image "up" = toward the fingertip's forward side -->
            <camera name="{r.name}_wrist_cam" pos="-0.035 0 -0.03" xyaxes="0 -1 0 1 0 0" fovy="70"/>
            <joint name="{r.name}_q3" type="hinge" axis="0 -1 0" range="{rng(g.q3_range, '-3.2 3.2')}" damping="0.5" armature="0.01"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-(g.finger - 0.015):.4f}" size="0.011" rgba=".2 .2 .2 1" {arm_geom} mass="0.05"/>
            <body name="{r.name}_tip" pos="0 0 {-g.finger}">
              <geom name="{r.name}_tipgeom" type="sphere" size="0.012" rgba=".2 .9 .2 1" {arm_geom} mass="0.01"/>
              <geom name="{r.name}_rod" type="box" euler="0 {ROD_SIGN * ROD_GRIP_TILT:.4f} 0" size="{ROD_HALF[0]} {ROD_HALF[1]} {ROD_HALF[2]}" rgba=".72 .52 .3 0" contype="0" conaffinity="0" mass="0.001"/>
            </body>
          </body>
        </body>
      </body>
    </body>"""


def build_scene_xml(spec: SceneSpec) -> str:
    g = spec.geometry
    garments = spec.garment_list
    W, H = spec.camera_res
    floor_markers = "\n".join(
        _marker_geoms(mid, size, x, y, 0.0012, f"floor_marker{mid}") for mid, (x, y, size) in spec.floor_markers.items()
    )
    floor_markers += "\n" + "\n".join(_wall_marker_xml(mid, *v) for mid, v in wall_landmarks(spec).items())
    robots = "\n".join(_robot_xml(r, g) for r in spec.robots)
    vertex_bodies = [f"{flex_name(k)}_{i}" for k, gm in enumerate(garments) for i in range(gm.n_vertices)]

    # "Grasp" model: one inactive connect-constraint per (robot, cloth vertex).
    # Closing the gripper switches on the constraints for vertices within the
    # gripper's pinch zone. See SimRobot.set_gripper.
    eqs = "\n".join(
        f'<connect name="{r.name}_grip{i}" body1="{b}" body2="{r.name}_tip" anchor="0 0 0" active="false" solref="0.01 1"/>'
        for r in spec.robots
        for i, b in enumerate(vertex_bodies)
    )
    dropper = ""
    if spec.dropper_vertices:
        dropper = '<body name="dropper" mocap="true" pos="0 0 2"/>'
        eqs += "\n" + "\n".join(
            f'<connect name="drop{k}" body1="{flex_name(k)}_{v}" body2="dropper" anchor="0 0 0" active="false" solref="0.02 1"/>'
            for k, v in spec.dropper_vertices.items()
        )
    materials = "\n".join(
        f'<material name="{flex_name(k)}" rgba="{" ".join(map(str, gm.rgba))}" specular="0" shininess="0"/>'
        for k, gm in enumerate(garments)
    )
    flexes = "\n".join(gm.flexcomp_xml(flex_name(k), flex_name(k)) for k, gm in enumerate(garments))
    mx, my = room_half_size(spec)
    acts = "\n".join(
        f"""<velocity name="{r.name}_vx" joint="{r.name}_x" kv="400"/>
        <velocity name="{r.name}_vy" joint="{r.name}_y" kv="400"/>
        <velocity name="{r.name}_wz" joint="{r.name}_yaw" kv="40"/>
        <position name="{r.name}_a1" joint="{r.name}_q1" kp="150" kv="6"/>
        <position name="{r.name}_a2" joint="{r.name}_q2" kp="120" kv="4"/>
        <position name="{r.name}_a3" joint="{r.name}_q3" kp="60" kv="2"/>"""
        for r in spec.robots
    )
    return f"""
<mujoco model="laundry_bot">
  <compiler angle="radian"/>
  <option timestep="0.004" integrator="implicitfast" {spec.solver_options}/>
  <visual>
    <global offwidth="{W}" offheight="{H}"/>
    <headlight ambient="0.38 0.38 0.38" diffuse="0.3 0.3 0.3" specular="0 0 0"/>
    <quality shadowsize="4096"/>
  </visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1=".80 .77 .72" rgb2=".78 .75 .70" width="300" height="300"/>
    <material name="floor" texture="grid" texrepeat="8 8" reflectance="0"/>
    {materials}
  </asset>
  <worldbody>
    <light directional="true" pos="0.5 -0.5 3" dir="-0.15 0.15 -1" diffuse="0.5 0.5 0.5" castshadow="true"/>
    <geom name="floor" type="plane" size="{mx:.2f} {my:.2f} 0.1" material="floor" friction="0.8" contype="1" conaffinity="1"/>
    {floor_markers}
    <camera name="overhead" pos="0 0 {spec.camera_height}" fovy="{spec.camera_fovy_deg}"/>
    <camera name="view" {spec.view_camera}/>
    {flexes}
    {dropper}
    {robots}
  </worldbody>
  <equality>
    {eqs}
  </equality>
  <actuator>
    {acts}
  </actuator>
</mujoco>"""
