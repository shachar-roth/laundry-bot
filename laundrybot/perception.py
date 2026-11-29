"""Everything the overhead camera tells the director.

1. CameraModel   - where the camera is, found from ArUco markers taped to the
                   floor at known spots (no manual measuring of the camera).
2. RobotTracker  - each robot's position + heading from the marker on its top.
3. ClothDetector - the towel's outline and corners (colour segmentation).
4. LandmarkMap   - markers the robots' own front cameras see (printed sheets
                   taped low on the walls), mapped automatically, so a robot the
                   ceiling camera has lost can still work out where it is.

All of this is classic OpenCV, no machine learning yet. It works because the
sim towel is a solid colour on a contrasting floor. Real laundry on a real bed
will need a learned segmenter here; the rest of the pipeline stays the same.
"""
from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import RobotGeometry

ARUCO_DICT = cv2.aruco.DICT_4X4_50


def marker_corners_local(size: float) -> np.ndarray:
    """ArUco corner order (TL, TR, BR, BL) in the marker's own frame.

    The marker's +x points from its left edge to its right edge, +y from its
    bottom edge to its top edge (as printed).
    """
    h = size / 2
    return np.array([[-h, h], [h, h], [h, -h], [-h, -h]], dtype=float)


def marker_corners_world(cx: float, cy: float, size: float, yaw: float = 0.0, z: float = 0.0) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s], [s, c]])
    xy = marker_corners_local(size) @ R.T + [cx, cy]
    return np.column_stack([xy, np.full(4, z)])


_detector = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(ARUCO_DICT),
    (lambda p: (setattr(p, "cornerRefinementMethod", cv2.aruco.CORNER_REFINE_SUBPIX), p)[1])(
        cv2.aruco.DetectorParameters()
    ),
)


def detect_markers(rgb: np.ndarray) -> dict[int, np.ndarray]:
    """{marker id: 4x2 pixel corners (TL, TR, BR, BL)}."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    corners, ids, _ = _detector.detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)}


class CameraModel:
    """Pinhole camera + its pose relative to the floor."""

    def __init__(self, K: np.ndarray):
        self.K = np.asarray(K, dtype=float)
        self.Kinv = np.linalg.inv(self.K)
        self.R: np.ndarray | None = None  # world -> camera rotation
        self.t: np.ndarray | None = None
        self.reprojection_error_px: float | None = None

    @property
    def calibrated(self) -> bool:
        return self.R is not None

    def calibrate(self, detections: dict[int, np.ndarray], floor_markers: dict[int, tuple[float, float, float]]) -> bool:
        """Solve camera pose from floor markers {id: (x, y, size)} seen in the image."""
        obj, img = [], []
        for mid, (x, y, size) in floor_markers.items():
            if mid in detections:
                obj.append(marker_corners_world(x, y, size))
                img.append(detections[mid])
        if len(obj) < 2:
            return False
        obj = np.concatenate(obj).astype(np.float64)
        img = np.concatenate(img).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, self.K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return False
        self.R, _ = cv2.Rodrigues(rvec)
        self.t = tvec.reshape(3)
        proj = self.world_to_pixel(obj)
        self.reprojection_error_px = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))
        return True

    def pixel_to_world(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Intersect the camera rays through pixels uv (Nx2) with the plane at height z."""
        uv = np.atleast_2d(uv).astype(float)
        rays_cam = np.column_stack([uv, np.ones(len(uv))]) @ self.Kinv.T
        rays = rays_cam @ self.R  # == (R^T @ ray)^T, camera -> world
        origin = -self.R.T @ self.t
        s = (z - origin[2]) / rays[:, 2]
        return origin + rays * s[:, None]

    def world_to_pixel(self, pts: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(pts).astype(float)
        if pts.shape[1] == 2:
            pts = np.column_stack([pts, np.zeros(len(pts))])
        cam = pts @ self.R.T + self.t
        uv = cam @ self.K.T
        return uv[:, :2] / uv[:, 2:3]


@dataclass
class Pose2D:
    x: float
    y: float
    yaw: float

    @property
    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y])

    @property
    def heading(self) -> np.ndarray:
        return np.array([math.cos(self.yaw), math.sin(self.yaw)])


class RobotTracker:
    """Robot poses from the markers on their tops."""

    def __init__(self, camera: CameraModel, geometry: RobotGeometry, robot_ids: list[int]):
        self.cam = camera
        self.g = geometry
        self.poses: dict[int, Pose2D] = {}
        self.last_seen: dict[int, float] = {i: -math.inf for i in robot_ids}
        self.source: dict[int, str] = {}  # "overhead" or "front camera"

    def update(self, detections: dict[int, np.ndarray], t: float) -> None:
        for rid in self.last_seen:
            if rid not in detections:
                continue
            c = self.cam.pixel_to_world(detections[rid], z=self.g.marker_z)[:, :2]
            tl, tr, br, bl = c
            right = (tr - tl) + (br - bl)  # marker +x == robot forward
            yaw = math.atan2(right[1], right[0])
            centre = c.mean(axis=0)
            base = centre - self.g.marker_offset_x * np.array([math.cos(yaw), math.sin(yaw)])
            self.poses[rid] = Pose2D(base[0], base[1], yaw)
            self.last_seen[rid] = t
            self.source[rid] = "overhead"

    def set(self, rid: int, pose: Pose2D, t: float, source: str) -> None:
        """A pose found some other way (e.g. by the robot's own front camera)."""
        self.poses[rid] = pose
        self.last_seen[rid] = t
        self.source[rid] = source

    def age(self, rid: int, t: float) -> float:
        return t - self.last_seen[rid]


def planar_pose_matrix(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, 0], [0, 0, 0, 1.0]])


def _project(K: np.ndarray, T_wc: np.ndarray, P: np.ndarray) -> np.ndarray:
    Pc = (P - T_wc[:3, 3]) @ T_wc[:3, :3]  # world -> camera
    uv = Pc @ K.T
    return uv[:, :2] / uv[:, 2:3]


class LandmarkMap:
    """World positions (4 corners each) of markers a robot's front camera can
    use to find itself.

    A camera 10 cm above the floor can't read flat floor markers more than
    ~0.6 m away (they're seen almost edge-on), so the house gets a few printed
    markers taped low on its walls. Nobody measures where: while the ceiling
    camera tracks a robot, every marker its front camera sees is placed in the
    world (marker pose in the image + robot pose from above) and averaged over
    sightings, nearer sightings counting more. The floor markers, whose
    positions are known, are in the map from the start.
    """

    MAX_MAP_DIST = 3.0  # m; farther sightings are too noisy to map from
    MIN_SIGHTINGS = 3
    MAP_SIGMA = 0.03  # m; how far off a learned marker position may be (fixes are no better than the map)

    def __init__(self, size: float, known: dict[int, np.ndarray] | None = None, ignore: Iterable[int] = ()):
        self.size = size  # printed size of the wall markers (m)
        self.known = {i: np.asarray(c, float) for i, c in (known or {}).items()}
        self.ignore = set(ignore)  # e.g. the robots' own markers: they move
        self._sum: dict[int, np.ndarray] = {}
        self._w: dict[int, float] = {}
        self.sightings: dict[int, int] = {}
        self._views: dict[int, list] = {}  # id -> [(uv 4x2, K, T_wc, distance)]
        self._refined: dict[int, np.ndarray] = {}
        self._refined_at: dict[int, int] = {}

    MAX_VIEWS = 60  # per marker, nearest kept

    def corners(self) -> dict[int, np.ndarray]:
        out = dict(self.known)
        for i, w in self._w.items():
            if self.sightings[i] >= self.MIN_SIGHTINGS:
                if self._refined_at.get(i, 0) * 1.25 < self.sightings[i]:  # refit when 25 % more sightings came in
                    self._refined[i] = self._refine_marker(i, self._sum[i] / w)
                    self._refined_at[i] = self.sightings[i]
                out[i] = self._refined[i]
        return out

    def observe(self, detections: dict[int, np.ndarray], K: np.ndarray, T_wc: np.ndarray) -> int:
        """Add the markers in one front-camera image taken from a known pose."""
        obj = np.column_stack([marker_corners_local(self.size), np.zeros(4)])
        added = 0
        for mid, uv in detections.items():
            if mid in self.ignore or mid in self.known:
                continue
            ok, rvec, tvec = cv2.solvePnP(obj, uv.astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if not ok:
                continue
            R, _ = cv2.Rodrigues(rvec)
            Pc = obj @ R.T + tvec.reshape(3)
            dist = float(np.linalg.norm(Pc.mean(axis=0)))
            if dist > self.MAX_MAP_DIST:
                continue
            Pw = Pc @ T_wc[:3, :3].T + T_wc[:3, 3]
            w = 1.0 / max(dist, 0.3) ** 2
            self._sum[mid] = self._sum.get(mid, 0.0) + w * Pw
            self._w[mid] = self._w.get(mid, 0.0) + w
            self.sightings[mid] = self.sightings.get(mid, 0) + 1
            views = self._views.setdefault(mid, [])
            views.append((uv.astype(np.float64), K, T_wc.copy(), dist))
            if len(views) > self.MAX_VIEWS:
                views.sort(key=lambda v: v[3])
                del views[self.MAX_VIEWS:]
            added += 1
        return added

    def _upright_corners(self, q) -> np.ndarray:
        x, y, z, yaw = q
        right, up = np.array([-math.sin(yaw), math.cos(yaw), 0.0]), np.array([0.0, 0.0, 1.0])
        L = marker_corners_local(self.size)
        return np.array([x, y, z]) + L[:, :1] * right + L[:, 1:] * up

    def _refine_marker(self, mid: int, avg: np.ndarray) -> np.ndarray:
        """Fit the marker to all its sightings at once (reprojection error).
        One sighting judges distance poorly; several from different places
        pin it down. Markers hang upright on walls, so fit x, y, z, facing."""
        right = (avg[1] - avg[0]) + (avg[2] - avg[3])
        up = (avg[0] - avg[3]) + (avg[1] - avg[2])
        if abs(up[2]) < 0.7 * np.linalg.norm(up):  # not upright: keep the plain average
            return avg
        q = np.r_[avg.mean(axis=0), math.atan2(-right[0], right[1])]
        views = self._views[mid]

        def residual(q):
            P = self._upright_corners(q)
            return np.concatenate([(_project(K, T, P) - uv).ravel() for uv, K, T, _ in views])

        r = residual(q)
        for _ in range(20):
            J = np.empty((len(r), 4))
            for k, h in enumerate((1e-4, 1e-4, 1e-4, 1e-4)):
                dq = np.zeros(4)
                dq[k] = h
                J[:, k] = (residual(q + dq) - r) / h
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            r_new = residual(q + step)
            if r_new @ r_new >= r @ r:
                break
            q, r = q + step, r_new
            if np.linalg.norm(step) < 1e-6:
                break
        return self._upright_corners(q)

    def locate(self, detections: dict[int, np.ndarray], K: np.ndarray, T_rc: np.ndarray, guess: Pose2D | None = None,
               max_rms_px: float = 2.5) -> list["Fix"]:
        """Candidate robot poses from the mapped markers in one front-camera
        image, best fit first (one marker can fit two ways). The camera's mount
        on the robot (T_rc) is known and the robot stands on the floor, so only
        x, y, heading are unknown: solve those 3 directly (fitting all 6 would
        let noise tilt the robot)."""
        mapped = self.corners()
        ids = [i for i in detections if i in mapped and i not in self.ignore]
        if not ids:
            return []
        P = np.concatenate([mapped[i] for i in ids])
        uv = np.concatenate([detections[i] for i in ids]).astype(np.float64)
        T_cr = np.linalg.inv(T_rc)
        starts = []
        flags = cv2.SOLVEPNP_IPPE if len(ids) == 1 else cv2.SOLVEPNP_SQPNP
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(P, uv, K, None, flags=flags)
        for rvec, tvec in zip(rvecs, tvecs):
            R, _ = cv2.Rodrigues(rvec)
            T_cw = np.eye(4)
            T_cw[:3, :3], T_cw[:3, 3] = R, tvec.reshape(3)
            T_wr = np.linalg.inv(T_cw) @ T_cr
            starts.append(np.array([T_wr[0, 3], T_wr[1, 3], math.atan2(T_wr[1, 0], T_wr[0, 0])]))
        if guess is not None:
            starts.append(np.array([guess.x, guess.y, guess.yaw]))
        fixes: list[Fix] = []
        for p in starts:
            p, rms, J = self._refine(p, P, uv, K, T_rc)
            if not np.isfinite(rms) or rms > max_rms_px:
                continue
            if any(np.hypot(*(f.vec[:2] - p[:2])) < 0.01 and abs(math.remainder(f.vec[2] - p[2], 2 * math.pi)) < 0.01 for f in fixes):
                continue
            # uncertainty: pixel noise through the fit, plus a floor for map error
            sigma = max(rms, 0.7)
            cov = sigma**2 * np.linalg.pinv(J.T @ J) + np.diag([self.MAP_SIGMA**2, self.MAP_SIGMA**2, math.radians(1.0) ** 2])
            fixes.append(Fix(Pose2D(float(p[0]), float(p[1]), float(math.remainder(p[2], 2 * math.pi))), rms, cov, ids))
        return sorted(fixes, key=lambda f: f.rms)

    @staticmethod
    def _refine(p, P, uv, K, T_rc, iters: int = 15):
        """Gauss-Newton on (x, y, yaw), reprojection error in pixels.
        Returns (pose, rms px, Jacobian)."""
        def residual(q):
            T_wc = planar_pose_matrix(*q) @ T_rc
            Pc_z = ((P - T_wc[:3, 3]) @ T_wc[:3, :3])[:, 2]
            if np.any(Pc_z < 0.05):  # marker behind the camera: wrong solution
                return None
            return (_project(K, T_wc, P) - uv).ravel()

        def jacobian(q, r):
            J = np.empty((len(r), 3))
            for k in range(3):
                dq = np.zeros(3)
                dq[k] = 1e-5
                rk = residual(q + dq)
                if rk is None:
                    return None
                J[:, k] = (rk - r) / 1e-5
            return J

        p = np.asarray(p, float)
        r = residual(p)
        if r is None:
            return p, math.inf, None
        for _ in range(iters):
            J = jacobian(p, r)
            if J is None:
                return p, math.inf, None
            step = np.linalg.lstsq(J, -r, rcond=None)[0]
            q = p + step
            rq = residual(q)
            if rq is None:
                return p, math.inf, None
            if rq @ rq < r @ r:
                p, r = q, rq
            if np.linalg.norm(step) < 1e-6:
                break
        J = jacobian(p, r)
        if J is None:
            return p, math.inf, None
        return p, float(np.sqrt(np.mean(np.sum(r.reshape(-1, 2) ** 2, axis=1)))), J


@dataclass
class Fix:
    """One robot pose found from markers, with its uncertainty (x, y, yaw)."""
    pose: Pose2D
    rms: float  # px
    cov: np.ndarray  # 3x3
    ids: list[int]

    @property
    def vec(self) -> np.ndarray:
        return np.array([self.pose.x, self.pose.y, self.pose.yaw])


class PoseFilter:
    """Kalman filter for one robot's pose while the ceiling camera can't see
    it: drive it forward with the speeds the robot was told to go (wheels slip,
    so the uncertainty grows), correct it with front-camera fixes. A fix that
    doesn't fit the prediction is ignored, unless several in a row agree with
    each other - then the robot must have been moved (picked up, bumped hard)
    and the filter starts again from the fixes."""

    GATE = 16.0  # squared Mahalanobis distance (3 dof: ~99.9 %)
    RESET_AFTER = 4  # consecutive rejected-but-consistent fixes

    def __init__(self, pose: Pose2D, t: float, cov: np.ndarray | None = None):
        self.x = np.array([pose.x, pose.y, pose.yaw], float)
        self.P = np.diag([0.005**2, 0.005**2, math.radians(0.5) ** 2]) if cov is None else np.array(cov, float)
        self.t = t
        self.rejected: list[Fix] = []
        self.resets = 0

    @property
    def pose(self) -> Pose2D:
        return Pose2D(float(self.x[0]), float(self.x[1]), float(math.remainder(self.x[2], 2 * math.pi)))

    def predict(self, t: float, cmd: tuple[float, float, float]) -> None:
        dt = max(0.0, t - self.t)
        self.t = t
        vx, vy, wz = cmd
        c, s = math.cos(self.x[2]), math.sin(self.x[2])
        self.x += np.array([c * vx - s * vy, s * vx + c * vy, wz]) * dt
        speed = math.hypot(vx, vy)
        q_pos = (0.003 + 0.15 * speed) ** 2 * dt  # slip: ~15 % of the distance driven, as a random walk
        q_yaw = (math.radians(0.5) + 0.15 * abs(wz)) ** 2 * dt
        self.P += np.diag([q_pos, q_pos, q_yaw])

    def _innovation(self, f: Fix):
        y = f.vec - self.x
        y[2] = math.remainder(y[2], 2 * math.pi)
        S = self.P + f.cov
        return y, S, float(y @ np.linalg.solve(S, y))

    def update(self, fixes: list[Fix]) -> Fix | None:
        """Use the candidate that fits the prediction best. Returns it, or None
        if none fits (or the filter just restarted from the fixes)."""
        if not fixes:
            return None
        scored = [(self._innovation(f), f) for f in fixes]
        (y, S, d2), f = min(scored, key=lambda a: a[0][2])
        if d2 > self.GATE:
            best = fixes[0]
            if self.rejected and np.hypot(*(self.rejected[-1].vec[:2] - best.vec[:2])) > 0.15:
                self.rejected = []
            self.rejected.append(best)
            if len(self.rejected) >= self.RESET_AFTER:
                self.x, self.P = best.vec.copy(), best.cov + np.diag([0.02**2, 0.02**2, math.radians(2) ** 2])
                self.rejected, self.resets = [], self.resets + 1
            return None
        self.rejected = []
        Kg = self.P @ np.linalg.inv(S)
        self.x = self.x + Kg @ y
        self.P = (np.eye(3) - Kg) @ self.P
        return f


@dataclass
class ClothObservation:
    corners: np.ndarray  # 4x2 world, metres (actual cloth corner points)
    outline: np.ndarray  # Nx2 world
    area: float  # m^2
    centre: np.ndarray  # 2
    u: np.ndarray  # unit vector along the long side
    v: np.ndarray  # unit vector along the short side
    half_long: float
    half_short: float
    pixel_corners: np.ndarray  # 4x2 px (for drawing)
    pixel_outline: np.ndarray
    # Multi-piece view (an item partly hidden in a pile shows as several pieces)
    pieces: int = 1
    piece_outlines: list | None = None  # world Nx2 per visible piece
    inner_points: np.ndarray | None = None  # world points >= 2 cm inside visible fabric (grasp candidates)


class ClothDetector:
    """Finds a solid-coloured towel by hue."""

    def __init__(self, hue_range=(95, 130), min_sat=80, min_val=40, min_area_px=1500):
        self.hue_range = hue_range
        self.min_sat = min_sat
        self.min_val = min_val
        self.min_area_px = min_area_px

    def mask(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        lo = np.array([self.hue_range[0], self.min_sat, self.min_val])
        hi = np.array([self.hue_range[1], 255, 255])
        m = cv2.inRange(hsv, lo, hi)
        k = np.ones((5, 5), np.uint8)
        return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    def detect(self, rgb: np.ndarray, cam: CameraModel, cloth_z: float = 0.006, merge: bool = False) -> ClothObservation | None:
        """Find the item. merge=True treats all visible pieces as one item (its
        outline is then the convex hull of every piece) - for items partly
        hidden under others in a pile."""
        m = self.mask(rgb)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        if merge:
            contours = [c for c in contours if cv2.contourArea(c) >= self.min_area_px / 5]
            if not contours or sum(cv2.contourArea(c) for c in contours) < self.min_area_px:
                return None
            cnt = cv2.convexHull(np.concatenate(contours))
        else:
            cnt = max(contours, key=cv2.contourArea)
            if cv2.contourArea(cnt) < self.min_area_px:
                return None
            contours = [cnt]
        pix_outline = cnt.reshape(-1, 2).astype(float)
        # Approximate rectangle, then snap each rectangle corner to the nearest
        # real outline point so we target actual cloth, not empty floor.
        box = cv2.boxPoints(cv2.minAreaRect(cnt))
        pix_corners = np.array([pix_outline[np.argmin(np.sum((pix_outline - b) ** 2, axis=1))] for b in box])

        outline = cam.pixel_to_world(pix_outline, z=cloth_z)[:, :2]
        corners = cam.pixel_to_world(pix_corners, z=cloth_z)[:, :2]
        shoelace = lambda o: 0.5 * abs(np.dot(o[:, 0], np.roll(o[:, 1], 1)) - np.dot(o[:, 1], np.roll(o[:, 0], 1)))
        pieces = [cam.pixel_to_world(c.reshape(-1, 2).astype(float), z=cloth_z)[:, :2] for c in contours]
        area = sum(shoelace(o) for o in pieces)  # visible fabric only
        # grasp candidates: pixels at least ~2 cm inside the visible fabric
        px_per_m = np.linalg.norm(pix_outline.max(axis=0) - pix_outline.min(axis=0)) / max(
            np.linalg.norm(outline.max(axis=0) - outline.min(axis=0)), 1e-6
        )
        inner = cv2.erode(m, np.ones((max(3, int(0.04 * px_per_m)),) * 2, np.uint8))
        ys, xs = np.nonzero(inner[::3, ::3])
        inner_points = cam.pixel_to_world(np.column_stack([xs * 3, ys * 3]).astype(float), z=cloth_z)[:, :2] if len(xs) else None

        # Rectangle axes in world coordinates, from the minimum-area rectangle
        box_w = cam.pixel_to_world(box, z=cloth_z)[:, :2]
        centre = box_w.mean(axis=0)
        e1, e2 = box_w[1] - box_w[0], box_w[2] - box_w[1]
        long_e, short_e = (e1, e2) if np.linalg.norm(e1) >= np.linalg.norm(e2) else (e2, e1)
        u = long_e / np.linalg.norm(long_e)
        v = np.array([-u[1], u[0]])
        pu, pv = (outline - centre) @ u, (outline - centre) @ v
        return ClothObservation(
            corners=corners,
            outline=outline,
            area=float(area),
            centre=centre,
            u=u,
            v=v,
            half_long=float(np.max(np.abs(pu))),
            half_short=float(np.max(np.abs(pv))),
            pixel_corners=pix_corners,
            pixel_outline=pix_outline,
            pieces=len(pieces),
            piece_outlines=pieces,
            inner_points=inner_points,
        )


# ---------------------------------------------------------- shirts, pants
@dataclass
class GarmentFrame:
    """A garment's own axes on the floor: e_v points bottom -> top (hem to
    collar, or leg hems to waistband), e_h to the garment's right."""

    centre: np.ndarray
    e_h: np.ndarray
    e_v: np.ndarray

    def to_local(self, pts: np.ndarray) -> np.ndarray:
        d = np.atleast_2d(pts) - self.centre
        return np.column_stack([d @ self.e_h, d @ self.e_v])

    def to_world(self, hv: np.ndarray) -> np.ndarray:
        hv = np.atleast_2d(hv)
        return self.centre + hv[:, :1] * self.e_h + hv[:, 1:2] * self.e_v


@dataclass
class ShirtKeypoints:
    sleeve_left: np.ndarray
    sleeve_right: np.ndarray
    hem_left: np.ndarray
    hem_right: np.ndarray
    body_centre_h: float  # body centre line, shirt frame
    body_half_width: float


def _poly(outline: np.ndarray) -> np.ndarray:
    return outline.astype(np.float32).reshape(-1, 1, 2)


ShirtFrame = GarmentFrame  # backwards-compatible name


def garment_frame(obs: ClothObservation, top: str = "wider") -> GarmentFrame:
    """Find a flat garment's orientation from its silhouette alone.

    1. The two principal axes of the shape (image moments).
    2. The symmetry axis is the one the outline is mirror-symmetric about.
    3. Which end is the top:
       - top="wider":  the wider end (shirts: that's where the sleeves are)
       - top="closed": the end where the centre line runs through fabric
                       (pants: the other end has the gap between the legs)
    A learned keypoint detector would replace this for real, messy clothes.
    """
    poly = _poly(obs.outline)
    m = cv2.moments(poly)
    c = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
    theta = 0.5 * math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"])
    axes = [np.array([math.cos(theta), math.sin(theta)]), np.array([-math.sin(theta), math.cos(theta)])]

    def asymmetry(a):
        b = np.array([-a[1], a[0]])
        d = obs.outline - c
        mirrored = c + np.outer(d @ a, a) - np.outer(d @ b, b)
        return float(np.mean([abs(cv2.pointPolygonTest(poly, (float(x), float(y)), True)) for x, y in mirrored]))

    e_v = min(axes, key=asymmetry)
    e_h = np.array([e_v[1], -e_v[0]])
    v = (obs.outline - c) @ e_v
    h = (obs.outline - c) @ e_h
    span = v.max() - v.min()
    if top == "wider":
        flip = np.ptp(h[v < v.min() + 0.3 * span]) > np.ptp(h[v > v.max() - 0.3 * span])
    elif top == "closed":
        inside = lambda t: cv2.pointPolygonTest(poly, tuple(map(float, c + t * e_v)), False) >= 0
        frac = lambda lo, hi: np.mean([inside(t) for t in np.linspace(lo, hi, 15)])
        flip = frac(v.min() + 0.02, v.min() + 0.2 * span) > frac(v.max() - 0.2 * span, v.max() - 0.02)
    else:
        raise ValueError(top)
    if flip:
        e_v, e_h = -e_v, -e_h
    return GarmentFrame(c, e_h, e_v)


def shirt_frame(obs: ClothObservation) -> GarmentFrame:
    return garment_frame(obs, "wider")


def shirt_keypoints(outline: np.ndarray, frame: ShirtFrame) -> ShirtKeypoints:
    hv = frame.to_local(outline)
    h, v = hv[:, 0], hv[:, 1]
    pick = lambda score: frame.to_world(hv[np.argmin(score)])[0]
    sleeve_left = pick(h)  # outermost point of each sleeve
    sleeve_right = pick(-h)
    hem_left = pick(h + v)  # most "bottom-left" point
    hem_right = pick(-h + v)
    band = (v > v.min() + 0.08) & (v < v.min() + 0.2)
    lo, hi = h[band].min(), h[band].max()
    return ShirtKeypoints(sleeve_left, sleeve_right, hem_left, hem_right, float((lo + hi) / 2), float((hi - lo) / 2))


@dataclass
class PantsKeypoints:
    waist_left: np.ndarray
    waist_right: np.ndarray
    hem_left: np.ndarray  # outer corner of each leg's hem
    hem_right: np.ndarray
    centre_h: float  # centre line (between the waist corners), garment frame


def pants_keypoints(outline: np.ndarray, frame: GarmentFrame) -> PantsKeypoints:
    hv = frame.to_local(outline)
    h, v = hv[:, 0], hv[:, 1]
    pick = lambda score: frame.to_world(hv[np.argmin(score)])[0]
    wl, wr = pick(h - v), pick(-h - v)  # most top-left / top-right
    hl, hr = pick(h + v), pick(-h + v)  # most bottom-left / bottom-right
    centre_h = float(frame.to_local(np.array([wl, wr]))[:, 0].mean())
    return PantsKeypoints(wl, wr, hl, hr, centre_h)
