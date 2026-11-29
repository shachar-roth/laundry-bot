import math
import os

os.environ.setdefault("MUJOCO_GL", "osmesa")

import numpy as np
import pytest

from laundrybot.geometry import LEGACY_GEOMETRY as G, SO101_LEKIWI
from laundrybot.kinematics import Unreachable, arm_fk, arm_ik, arm_ik_auto
from laundrybot.perception import CameraModel, ClothDetector, RobotTracker, detect_markers
from laundrybot.sim.scene import RobotSpec, SceneSpec, TowelSpec
from laundrybot.sim.world import SimCamera, SimWorld


@pytest.mark.parametrize("r,z", [(0.52, 0.006), (0.45, 0.25), (0.6, 0.1), (0.4, 0.3)])
def test_ik_roundtrip(r, z):
    q = arm_ik(G, r, z)
    assert np.allclose(arm_fk(G, q), (r, z), atol=1e-9)
    assert abs(q.sum()) < 1e-9  # finger points straight down


@pytest.mark.parametrize("r,z", [(0.32, 0.006), (0.28, 0.16), (0.22, 0.05)])
def test_so101_ik_roundtrip_hand_down(r, z):
    q = arm_ik(SO101_LEKIWI, r, z)
    assert np.allclose(arm_fk(SO101_LEKIWI, q), (r, z), atol=1e-9)
    for qi, rng in zip(q, (SO101_LEKIWI.q1_range, SO101_LEKIWI.q2_range, SO101_LEKIWI.q3_range)):
        assert rng[0] - 1e-9 <= qi <= rng[1] + 1e-9


def test_so101_lifts_high_by_tilting_the_hand():
    with pytest.raises(Unreachable):
        arm_ik(SO101_LEKIWI, 0.27, 0.40)  # hand pointing down can't get that high
    q = arm_ik_auto(SO101_LEKIWI, 0.27, 0.40)
    assert np.allclose(arm_fk(SO101_LEKIWI, q), (0.27, 0.40), atol=1e-9)


def test_ik_unreachable():
    with pytest.raises(Unreachable):
        arm_ik(G, 1.5, 0.0)


@pytest.fixture(scope="module")
def sim():
    spec = SceneSpec(
        garment=TowelSpec(centre=(0.05, -0.03), yaw=0.3, self_collision=False),
        robots=[RobotSpec("r0", 10, -0.9, -0.75, math.pi / 2), RobotSpec("r1", 11, 0.9, -0.6, 2.0)],
    )
    world = SimWorld(spec)
    world.step(0.3)
    cam = SimCamera(world)
    return spec, world, cam, cam.capture()


def test_camera_calibration_and_tracking(sim):
    spec, world, cam, img = sim
    det = detect_markers(img)
    model = CameraModel(cam.K)
    assert model.calibrate(det, spec.floor_markers)
    assert model.reprojection_error_px < 0.5
    tracker = RobotTracker(model, spec.geometry, [10, 11])
    tracker.update(det, 0.0)
    for r in world.robots:
        est, true = tracker.poses[r.marker_id], r.true_pose()
        assert math.hypot(est.x - true.x, est.y - true.y) < 0.005
        assert abs(math.remainder(est.yaw - true.yaw, 2 * math.pi)) < math.radians(1.5)


def test_cloth_corners(sim):
    spec, world, cam, img = sim
    model = CameraModel(cam.K)
    model.calibrate(detect_markers(img), spec.floor_markers)
    obs = ClothDetector().detect(img, model)
    v = world.vertex_positions()[:, :2]
    true_corners = v[[0, 14, 150, 164]]
    for c in obs.corners:
        assert np.min(np.linalg.norm(true_corners - c, axis=1)) < 0.01
    assert 2 * obs.half_long == pytest.approx(0.7, abs=0.02)
    assert 2 * obs.half_short == pytest.approx(0.5, abs=0.02)


def test_gripper_pinches_only_nearby_cloth(sim):
    _, world, _, _ = sim
    r = world.robots[0]
    r.set_gripper(True)  # tip is far from the towel
    assert not r.holding()
    r.set_gripper(False)


@pytest.mark.parametrize("yaw", [0.0, 1.2, -2.6])
def test_shirt_orientation_and_keypoints(yaw):
    from laundrybot.perception import shirt_frame, shirt_keypoints
    from laundrybot.sim.garments import ShirtSpec, tshirt_outline

    centre = np.array([0.05, -0.02])
    spec = SceneSpec(
        garment=ShirtSpec(centre=tuple(centre), yaw=yaw, self_collision=False),
        robots=[RobotSpec("r0", 10, -0.95, -0.8, math.pi / 2), RobotSpec("r1", 11, 0.95, -0.8, math.pi / 2)],
    )
    world = SimWorld(spec)
    world.step(0.2)
    cam = SimCamera(world)
    img = cam.capture()
    cam.renderer.close()
    model = CameraModel(cam.K)
    model.calibrate(detect_markers(img), spec.floor_markers)
    frame = shirt_frame(ClothDetector().detect(img, model))
    collar_dir = np.array([-math.sin(yaw), math.cos(yaw)])
    assert frame.e_v @ collar_dir > math.cos(math.radians(3))
    k = shirt_keypoints(ClothDetector().detect(img, model).outline, frame)
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    o = tshirt_outline()
    expected = {
        "sleeve_left": o[np.argmin(o[:, 0])],
        "sleeve_right": o[np.argmax(o[:, 0])],
        "hem_left": (-0.25, -0.35),
        "hem_right": (0.25, -0.35),
    }
    for name, local in expected.items():
        assert np.linalg.norm(getattr(k, name) - (R @ np.asarray(local) + centre)) < 0.025, name


@pytest.mark.parametrize("yaw", [0.0, 2.2, -1.5])
def test_pants_orientation_and_keypoints(yaw):
    from laundrybot.perception import garment_frame, pants_keypoints
    from laundrybot.sim.garments import PantsSpec

    centre = np.array([0.03, -0.02])
    spec = SceneSpec(
        garment=PantsSpec(centre=tuple(centre), yaw=yaw, self_collision=False),
        robots=[RobotSpec("r0", 10, -0.95, -0.8, math.pi / 2), RobotSpec("r1", 11, 0.95, -0.8, math.pi / 2)],
    )
    world = SimWorld(spec)
    world.step(0.2)
    cam = SimCamera(world)
    img = cam.capture()
    cam.renderer.close()
    model = CameraModel(cam.K)
    model.calibrate(detect_markers(img), spec.floor_markers)
    obs = ClothDetector().detect(img, model)
    frame = garment_frame(obs, top="closed")
    assert frame.e_v @ np.array([-math.sin(yaw), math.cos(yaw)]) > math.cos(math.radians(3))  # waist found
    k = pants_keypoints(obs.outline, frame)
    R = np.array([[math.cos(yaw), -math.sin(yaw)], [math.sin(yaw), math.cos(yaw)]])
    for name, local in {"waist_left": (-0.2, 0.5), "waist_right": (0.2, 0.5), "hem_left": (-0.27, -0.5), "hem_right": (0.27, -0.5)}.items():
        assert np.linalg.norm(getattr(k, name) - (R @ np.asarray(local) + centre)) < 0.025, name
