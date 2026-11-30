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


def _wall_marker_corners(x, y, z, yaw, size):
    """Corners (TL, TR, BR, BL) of a marker on a wall, facing direction yaw."""
    from laundrybot.perception import marker_corners_local

    right = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    L = marker_corners_local(size)
    return np.array([x, y, z]) + L[:, :1] * right + L[:, 1:] * up


def test_landmark_map_learns_markers_and_relocates_robot():
    from laundrybot.perception import LandmarkMap, Pose2D, _project, planar_pose_matrix

    K = np.array([[433.0, 0, 320], [0, 433.0, 240], [0, 0, 1]])
    T_rc = np.eye(4)  # front camera: 16 cm forward, 10 cm up, tilted 20 deg down, OpenCV axes
    tilt = math.radians(20)
    T_rc[:3, :3] = np.column_stack([[0, -1, 0], [-math.sin(tilt), 0, -math.cos(tilt)], [math.cos(tilt), 0, -math.sin(tilt)]])
    T_rc[:3, 3] = [0.16, 0, 0.10]
    walls = {20: (2.5, 0.3, 0.2, math.pi, 0.18), 21: (2.5, -0.9, 0.2, math.pi, 0.18), 22: (1.0, 2.0, 0.2, -math.pi / 2, 0.18)}
    truth = {i: _wall_marker_corners(*w) for i, w in walls.items()}
    rng = np.random.default_rng(0)

    def view(pose):
        T_wc = planar_pose_matrix(pose.x, pose.y, pose.yaw) @ T_rc
        out = {}
        for i, P in truth.items():
            if (((P - T_wc[:3, 3]) @ T_wc[:3, :3])[:, 2] > 0.1).all():
                uv = _project(K, T_wc, P) + rng.normal(0, 0.3, (4, 2))
                if ((uv > 0) & (uv < [640, 480])).all():
                    out[i] = uv
        return out, T_wc

    lm = LandmarkMap(0.18, ignore=[10, 11])
    for k in range(12):  # tracked from above while looking around
        pose = Pose2D(0.5 + 0.05 * k, -0.2 + 0.03 * k, math.radians(-30 + 8 * k))
        det, T_wc = view(pose)
        lm.observe(det, K, T_wc)
    mapped = lm.corners()
    assert set(mapped) >= {20, 21}
    for i in mapped:
        assert np.abs(mapped[i] - truth[i]).max() < 0.03, (i, mapped[i] - truth[i])

    true = Pose2D(1.1, -0.3, math.radians(10))  # lost by the overhead camera
    det, _ = view(true)
    pose = lm.locate(det, K, T_rc)[0].pose
    assert math.hypot(pose.x - true.x, pose.y - true.y) < 0.03
    assert abs(math.remainder(pose.yaw - true.yaw, 2 * math.pi)) < math.radians(1.5)


def test_pose_filter_ignores_a_bad_fix_and_restarts_when_moved():
    from laundrybot.perception import Fix, Pose2D, PoseFilter

    cov = np.diag([0.02**2, 0.02**2, math.radians(1) ** 2])
    f = PoseFilter(Pose2D(0.0, 0.0, 0.0), t=0.0)
    for k in range(1, 11):  # driving forward at 0.1 m/s, good fixes
        f.predict(0.1 * k, (0.1, 0.0, 0.0))
        assert f.update([Fix(Pose2D(0.01 * k, 0.0, 0.0), 0.3, cov, [20])]) is not None
    assert abs(f.pose.x - 0.1) < 0.01
    # a one-off wrong solution (the mirror fit of a lone marker) is ignored
    assert f.update([Fix(Pose2D(0.1, 1.5, 0.4), 0.3, cov, [20])]) is None
    assert abs(f.pose.y) < 0.01
    # ...but a run of consistent fixes elsewhere means the robot was moved
    for _ in range(PoseFilter.RESET_AFTER):
        f.update([Fix(Pose2D(-0.7, 0.55, -2.4), 0.3, cov, [28])])
    assert f.resets == 1 and math.hypot(f.pose.x + 0.7, f.pose.y - 0.55) < 0.01


def test_height_map_finds_a_double_layer_and_edge_features_see_it():
    from laundrybot.spreading import HeightMap, edge_features

    # camera 0.4 m above the floor looking straight down (OpenCV axes)
    K = np.array([[400.0, 0, 200], [0, 400.0, 200], [0, 0, 1]])
    T_wc = np.eye(4)
    T_wc[:3, :3] = np.diag([1.0, -1.0, -1.0])
    T_wc[:3, 3] = [0.0, 0.0, 0.4]
    v, u = np.mgrid[0:400, 0:400]
    x, y = (u - 200) / 400 * 0.4, -(v - 200) / 400 * 0.4  # floor coords seen by each pixel (approx at z=0)
    fabric = (np.abs(x) < 0.15) & (np.abs(y) < 0.15)
    top = np.where(fabric & (x > 0.05), 0.016, 0.008)  # a strip folded over on the +x side
    depth = (0.4 - top).astype(np.float32)
    hm = HeightMap(np.array([-0.2, -0.2]), np.array([0.2, 0.2]))
    hm.add(depth, K, T_wc, fabric.astype(np.uint8) * 255)
    ex = hm.excess()
    assert abs(np.nanmedian(hm.sample(np.array([[0.1, 0.0], [0.1, 0.05]]), ex)) - 0.008) < 0.0015
    assert abs(np.nanmedian(hm.sample(np.array([[-0.1, 0.0], [-0.1, 0.05]]), ex))) < 0.0015
    g = np.mgrid[-0.13:0.13:0.01, -0.13:0.13:0.01].reshape(2, -1).T
    outline = np.array([[-0.15, -0.15], [0.15, -0.15], [0.15, 0.15], [-0.15, 0.15]])
    kw = dict(inner=g, outline=outline, area=0.09, pieces=1, home=np.zeros(2), corner_angles=(90, 90), hm=hm)
    folded_edge = edge_features([0.15, -0.15], [0.15, 0.15], [-1, 0], **kw)
    plain_edge = edge_features([-0.15, -0.15], [-0.15, 0.15], [1, 0], **kw)
    assert folded_edge["thick_band"] > 0.8 and plain_edge["thick_band"] < 0.2


def test_edge_patch_and_conv():
    from laundrybot.edge_net import INTO, SIZE, _conv, edge_patch

    # a 0.6 m square of fabric; spread it by its bottom edge (n = +y into the fabric)
    sq = np.array([[0, 0], [0.6, 0], [0.6, 0.6], [0, 0.6]], float)
    hm_lo, res = np.array([-0.1, -0.1]), 0.01
    ex = np.zeros((81, 81))
    ex[40:50, 40:50] = 0.012  # a fold, 2 layers thick
    p = edge_patch([0.0, 0.0], [0.6, 0.0], [0.0, 1.0], [sq], hm_lo, res, ex)
    row = lambda b: int((b - INTO[0]) / (INTO[1] - INTO[0]) * SIZE)
    assert p[0, row(0.3), SIZE // 2] == 1 and p[0, row(-0.1), SIZE // 2] == 0  # fabric in front of the edge only
    assert p[1].max() > 0.3 and p[3].sum() > 0
    # same edge given the other way round: the same patch, mirrored
    q = edge_patch([0.6, 0.0], [0.0, 0.0], [0.0, 1.0], [sq], hm_lo, res, ex)
    assert np.allclose(p, q) or np.allclose(p, q[:, :, ::-1])
    # numpy conv matches a direct loop
    rng = np.random.default_rng(0)
    x, w, b = rng.normal(size=(2, 5, 6)), rng.normal(size=(3, 2, 3, 3)), rng.normal(size=3)
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    ref = np.array([[[np.sum(xp[:, i:i + 3, j:j + 3] * w[o]) + b[o] for j in range(6)] for i in range(5)] for o in range(3)])
    assert np.allclose(_conv(x, w, b), ref)


def test_probe_features():
    from types import SimpleNamespace

    from laundrybot.spreading import probe_features

    def view(x0, x1):
        o = np.array([[x0, 0.0], [x1, 0.0], [x1, 0.4], [x0, 0.4]])
        g = np.mgrid[x0 + 0.02:x1 - 0.02:0.02, 0.02:0.38:0.02].reshape(2, -1).T
        return SimpleNamespace(outline=o, piece_outlines=None, inner_points=g, area=(x1 - x0) * 0.4, pieces=1)

    before = view(0.0, 0.6)  # edge along y at x=0, fabric toward +x
    grabs, n = [[0.0, 0.0], [0.0, 0.4]], [1.0, 0.0]
    forces = [[0.1, 0.0, -0.5], [0.1, 0.0, -0.3]]
    same = probe_features(before, view(0.0, 0.6), grabs, n, [[0.0, -0.05], [0.0, 0.45]], forces, 0.05, True)
    moved = probe_features(before, view(0.1, 0.5), grabs, n, [[0.0, -0.05], [0.0, 0.45]], forces, 0.05, True)
    assert abs(same["p_moved"]) < 0.02 and abs(same["p_area_ratio"] - 1) < 1e-6
    assert moved["p_moved"] > 0.25 and moved["p_area_ratio"] < 0.7 and moved["p_depth_change"] < -0.05
    assert abs(same["p_load"] - 0.8) < 1e-9 and abs(same["p_drag"] - 0.2) < 1e-9 and abs(same["p_span"] - 1.25) < 1e-9
    assert probe_features(before, None, grabs, n, [[0, 0], [0, 0.4]], forces, 0.0, False)["p_seen"] == 0.0
