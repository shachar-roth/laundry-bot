"""The director: watches the overhead camera and tells every robot what to do.

Control style
-------------
Everything runs in one loop at CTRL_DT (10 Hz):  camera frame -> perceive ->
advance the current task -> send commands. Tasks are written as Python
generators: each `yield` means "wait for the next camera frame". That makes
multi-step behaviour read top-to-bottom like a recipe, and `parallel(...)`
runs several robots' recipes at once.

The robots are never trusted to drive accurately on their own: every base
motion is closed-loop on the camera's estimate of where the robot really is.
"""
from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Callable, Generator, Iterable

import cv2
import numpy as np

from .geometry import RobotGeometry
from .interfaces import RobotDriver
from .kinematics import HAND_DOWN, Unreachable, arm_ik, arm_ik_auto, max_height, max_reach
from .perception import (
    CameraModel,
    ClothDetector,
    ClothObservation,
    LandmarkMap,
    Pose2D,
    PoseFilter,
    RobotTracker,
    detect_markers,
    garment_frame,
    marker_corners_world,
    planar_pose_matrix,
    pants_keypoints,
    shirt_frame,
    shirt_keypoints,
)

Task = Generator[None, None, object]

CTRL_DT = 0.1


def wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def min_jerk(tau: float) -> tuple[float, float]:
    """Smooth 0->1 profile and its derivative (w.r.t. tau)."""
    tau = min(max(tau, 0.0), 1.0)
    s = 10 * tau**3 - 15 * tau**4 + 6 * tau**5
    ds = 30 * tau**2 - 60 * tau**3 + 30 * tau**4
    return s, ds


def parallel(*tasks: Task) -> Task:
    """Run several tasks side by side; returns their results in order."""
    tasks = list(tasks)
    results: list[object] = [None] * len(tasks)
    live = set(range(len(tasks)))
    while live:
        for i in sorted(live):
            try:
                next(tasks[i])
            except StopIteration as e:
                results[i] = e.value
                live.discard(i)
        if live:
            yield
    return results


class _CommandLog:
    """Passes everything through to a robot driver, remembering the last base
    speed command (for dead reckoning when no camera can see the robot)."""

    def __init__(self, driver: RobotDriver):
        self._driver = driver
        self.cmd = (0.0, 0.0, 0.0)

    def set_base_velocity(self, vx: float, vy: float, wz: float) -> None:
        self.cmd = (float(vx), float(vy), float(wz))
        self._driver.set_base_velocity(vx, vy, wz)

    def __getattr__(self, name):
        return getattr(self._driver, name)


@dataclass
class RobotState:
    driver: RobotDriver
    tip: np.ndarray  # commanded fingertip (reach r, height z), robot frame
    status: str = "idle"
    path: list[np.ndarray] | None = None

    @property
    def id(self) -> int:
        return self.driver.marker_id


@dataclass
class FoldAssignment:
    robot: RobotState
    grab: np.ndarray  # world xy of the corner to pick up
    place: np.ndarray  # world xy where it goes
    facing: float  # robot yaw while folding (faces into the towel)
    stage: Pose2D  # where to park before grasping


class FoldFailed(RuntimeError):
    pass


class Director:
    # Arm heights (fingertip above floor)
    GRASP_Z = 0.006
    HOVER_Z = 0.10
    HOLD_Z = 0.08
    PLACE_Z = 0.03
    HOME_TIP = (0.45, 0.25)
    REACH = 0.52  # base centre -> grasped corner; keeps the arm stretched out
    PEAK_REACH = 0.40  # reach at the top of a fold arc (arm tucked in to lift higher)
    MAX_LIFT = 0.45  # highest fingertip height used while folding
    # Base motion
    V_MAX = 0.25
    W_MAX = 1.0
    KP_POS = 1.5
    KP_YAW = 2.0
    STALE_LIMIT = 0.5  # s without seeing a robot's marker -> stop it
    # Front cameras: printed size of the wall markers, and how often to map them
    LANDMARK_SIZE = 0.18
    MAP_PERIOD = 0.5  # s between mapping looks per robot while the ceiling camera sees it
    SEARCH_TURN = 0.5  # rad/s, turning on the spot to look for wall markers

    def __init__(
        self,
        K: np.ndarray,
        floor_markers: dict[int, tuple[float, float, float]],
        robots: Iterable[RobotDriver],
        geometry: RobotGeometry,
        log: Callable[[str], None] = print,
    ):
        self.cam = CameraModel(K)
        self.floor_markers = floor_markers
        # Robots stay inside the rectangle spanned by the floor markers: that
        # area is known to be in camera view (the markers themselves are).
        xy = np.array([(x, y) for x, y, _ in floor_markers.values()])
        self.bounds = (xy.min(axis=0), xy.max(axis=0))
        self.work_centre = xy.mean(axis=0)
        self.g = geometry
        # Reach and lift come from the arm itself (cheap arms reach less far):
        # stand REACH from a grasp point (hand pointing down, 3 cm margin); at
        # the top of a fold arc tuck the arm in to PEAK_REACH and lift to MAX_LIFT.
        self.REACH = min(type(self).REACH, max_reach(geometry, self.GRASP_Z) - 0.03)
        self.PEAK_REACH = min(type(self).PEAK_REACH, self.REACH - 0.05)
        self.MAX_LIFT = min(type(self).MAX_LIFT, max_height(geometry, self.PEAK_REACH) - 0.03)
        self.HOME_TIP = tuple(geometry.home_tip)
        self.V_MAX = min(type(self).V_MAX, geometry.max_speed)
        self.robots = [RobotState(_CommandLog(r), np.array(self.HOME_TIP, float)) for r in robots]
        self.tracker = RobotTracker(self.cam, geometry, [r.id for r in self.robots])
        # Markers for the robots' front cameras: floor markers are known, wall
        # markers get mapped as the robots look around (see LandmarkMap)
        known = {mid: marker_corners_world(x, y, size, z=0.0012) for mid, (x, y, size) in floor_markers.items()}
        self.landmarks = LandmarkMap(self.LANDMARK_SIZE, known, ignore=[r.id for r in self.robots])
        self._front_t = {r.id: -math.inf for r in self.robots}
        self.pose_filters: dict[int, PoseFilter] = {}  # robots the ceiling camera has lost
        self.front_fixes: list[tuple[float, str, Pose2D, float, list[int]]] = []  # (t, robot, pose, rms px, marker ids)
        self.cloth_detector = ClothDetector()
        self.cloth: ClothObservation | None = None  # the item being worked on
        self.others: list[ClothObservation] = []  # other items on the floor (obstacles)
        self.first_cloth: ClothObservation | None = None
        self.frame = None  # GarmentFrame of a shirt / pants, found at first sight
        self.shirt = None  # (centre-line h, fold offset L) once a shirt is seen
        self.fold_line: tuple[np.ndarray, np.ndarray] | None = None  # for drawing
        self.keypoints: dict[str, np.ndarray] = {}
        self.wrist_corrections: list[float] = []  # how far the wrist camera moved each grasp (m)
        self.image: np.ndarray | None = None
        self.detections: dict[int, np.ndarray] = {}
        self.t = 0.0
        self.phase = "starting"
        self._log = log
        self.events: list[tuple[float, str]] = []

    # ------------------------------------------------------------------ utils
    def log(self, msg: str) -> None:
        self.events.append((self.t, msg))
        self._log(f"[t={self.t:6.1f}s] {msg}")

    def pose(self, rs: RobotState) -> Pose2D:
        return self.tracker.poses[rs.id]

    def perceive(self, image: np.ndarray, t: float) -> None:
        self.t, self.image = t, image
        self.detections = detect_markers(image)
        if not self.cam.calibrated:
            if self.cam.calibrate(self.detections, self.floor_markers):
                self.log(f"camera calibrated from floor markers (reprojection error {self.cam.reprojection_error_px:.2f} px)")
                self._fit_bounds_to_view()
            else:
                return
        self.tracker.update(self.detections, t)
        self._front_cameras(t)

    def _front_cameras(self, t: float) -> None:
        """While the ceiling camera sees a robot, map the wall markers in its
        front camera now and then. When it doesn't, find the robot from them."""
        for rs in self.robots:
            cam = getattr(rs.driver, "front_camera", None)
            if cam is None:
                continue
            tracked = self.tracker.last_seen[rs.id] == t and self.tracker.source.get(rs.id) == "overhead"
            if tracked:
                self.pose_filters.pop(rs.id, None)
                if t - self._front_t[rs.id] < self.MAP_PERIOD:
                    continue
            elif rs.id not in self.tracker.poses:
                continue  # never seen: nothing to start from
            self._front_t[rs.id] = t
            img, K, T_rc = cam()
            det = detect_markers(img)
            if tracked:
                p = self.pose(rs)
                self.landmarks.observe(det, K, planar_pose_matrix(p.x, p.y, p.yaw) @ T_rc)
                continue
            f = self.pose_filters.get(rs.id)
            if f is None:
                f = self.pose_filters[rs.id] = PoseFilter(self.tracker.poses[rs.id], self.tracker.last_seen[rs.id])
            f.predict(t, rs.driver.cmd)
            resets = f.resets
            fixes = self.landmarks.locate(det, K, T_rc, guess=f.pose)
            used = f.update(fixes)
            if f.resets > resets:
                self.log(f"{rs.driver.name}: front camera disagrees with where it should be - robot was moved? starting over from markers {fixes[0].ids}")
                used = fixes[0]
            if used is None:
                self.tracker.poses[rs.id] = f.pose  # dead reckoning only: not "seen"
                continue
            if self.tracker.source.get(rs.id) != "front camera":
                self.log(f"{rs.driver.name}: ceiling camera lost it - located by its front camera (markers {used.ids})")
            self.tracker.set(rs.id, f.pose, t, "front camera")
            self.front_fixes.append((t, rs.driver.name, f.pose, used.rms, used.ids))

    def wait(self, seconds: float) -> Task:
        for _ in range(max(1, int(round(seconds / CTRL_DT)))):
            yield

    def stop(self, rs: RobotState) -> None:
        rs.driver.set_base_velocity(0.0, 0.0, 0.0)

    def _send_world_velocity(self, rs: RobotState, v_world: np.ndarray, wz: float) -> None:
        yaw = self.pose(rs).yaw
        c, s = math.cos(yaw), math.sin(yaw)
        rs.driver.set_base_velocity(c * v_world[0] + s * v_world[1], -s * v_world[0] + c * v_world[1], wz)

    # ------------------------------------------------------------------ arm
    def set_tip(self, rs: RobotState, r: float, z: float, tilt: float | None = None) -> None:
        """tilt: hold the hand exactly this far forward of straight down (e.g. to
        keep a tool level); default: straight down where it can, else tilted."""
        q = arm_ik_auto(self.g, r, z) if tilt is None else arm_ik(self.g, r, z, HAND_DOWN + tilt)
        rs.driver.set_arm_joints(q)
        rs.tip = np.array([r, z])

    def move_arm(self, rs: RobotState, r: float, z: float, speed: float = 0.3, tilt: float | None = None) -> Task:
        start, goal = rs.tip.copy(), np.array([r, z], float)
        n = max(1, math.ceil(np.linalg.norm(goal - start) / (speed * CTRL_DT)))
        for i in range(1, n + 1):
            p = start + (goal - start) * i / n
            self.set_tip(rs, *p, tilt=tilt)
            yield
        yield from self.wait(0.3)  # let the servos catch up

    # ------------------------------------------------------------------ base
    def _fit_bounds_to_view(self, margin: float = 0.25) -> None:
        """Shrink the work area to what the camera sees at the height of the
        robots' markers (a raised marker leaves the view sooner)."""
        W, H = self.cam.K[0, 2] * 2, self.cam.K[1, 2] * 2
        corners = self.cam.pixel_to_world(np.array([[0, 0], [W, 0], [W, H], [0, H]], float), z=self.g.marker_z)[:, :2]
        lo = np.maximum(self.bounds[0], corners.min(axis=0) + margin)
        hi = np.minimum(self.bounds[1], corners.max(axis=0) - margin)
        if not np.allclose(lo, self.bounds[0]) or not np.allclose(hi, self.bounds[1]):
            self.log(f"work area limited to the camera's view: x {lo[0]:.2f}..{hi[0]:.2f}, y {lo[1]:.2f}..{hi[1]:.2f} m")
        self.bounds = (lo, hi)

    def in_bounds(self, xy: np.ndarray, margin: float = 0.0) -> bool:
        """Is xy inside the work area marked out by the floor markers?"""
        (x0, y0), (x1, y1) = self.bounds
        return x0 + margin <= xy[0] <= x1 - margin and y0 + margin <= xy[1] <= y1 - margin

    def wait_until_tracked(self, rs: RobotState, recover_after: float = 1.0, give_up_after: float = 20.0) -> Task:
        """Pause a robot no camera can place. (Its front camera usually can: see
        _front_cameras.) If it stays lost and isn't holding cloth, turn on the
        spot to look for wall markers; failing that, creep back toward the
        middle of the work area (steering by its last known heading)."""
        search_time = 2 * math.pi / self.SEARCH_TURN
        while self.tracker.age(rs.id, self.t) > self.STALE_LIMIT:
            lost_for = self.tracker.age(rs.id, self.t)
            if lost_for > give_up_after:
                self.stop(rs)
                raise FoldFailed(f"{rs.driver.name}: lost by the camera for {lost_for:.0f} s")
            searching = recover_after < lost_for < recover_after + search_time
            if searching and hasattr(rs.driver, "front_camera") and not rs.driver.holding():
                rs.status = "lost - looking around for wall markers"
                rs.driver.set_base_velocity(0.0, 0.0, self.SEARCH_TURN)
            elif lost_for > recover_after and rs.id in self.tracker.poses:
                rs.status = "lost - creeping back into view"
                last = self.tracker.poses[rs.id]
                to_centre = self.work_centre - last.xy
                v = to_centre / max(np.linalg.norm(to_centre), 1e-6) * 0.08
                c, s = math.cos(last.yaw), math.sin(last.yaw)
                rs.driver.set_base_velocity(c * v[0] + s * v[1], -s * v[0] + c * v[1], 0.0)
            else:
                self.stop(rs)
                rs.status = "lost - waiting for camera"
            yield
        if rs.status.startswith("lost"):
            self.stop(rs)
            self.log(f"{rs.driver.name}: located again ({self.tracker.source.get(rs.id)})")
            rs.status = "found"

    def drive_to(
        self, rs: RobotState, goal: Pose2D, avoid_cloth: bool = True, avoid_robots=(), pos_tol=0.008, yaw_tol=0.02, timeout=40.0,
        v_max: float | None = None,
    ) -> Task:
        """Closed-loop drive to a pose, going around the cloth (and any robots
        in avoid_robots) if needed."""
        yield from self.wait_until_tracked(rs)
        start = self.pose(rs).xy
        path = self.plan_path(start, goal.xy, avoid_robots) if avoid_cloth else [goal.xy]
        rs.path = [start] + path
        vmax = v_max or self.V_MAX
        t0 = self.t
        settled = 0
        for k, wp in enumerate(path):
            last = k == len(path) - 1
            while True:
                if self.t - t0 > timeout:
                    self.stop(rs)
                    raise FoldFailed(f"{rs.driver.name}: drive timed out")
                yield from self.wait_until_tracked(rs)
                rs.status = f"driving ({k+1}/{len(path)})"
                p = self.pose(rs)
                e = wp - p.xy
                dist = float(np.linalg.norm(e))
                yaw_err = wrap(goal.yaw - p.yaw)
                if last:
                    if dist < pos_tol and abs(yaw_err) < yaw_tol:
                        settled += 1
                        if settled >= 2:
                            break
                    else:
                        settled = 0
                    v = e * self.KP_POS
                elif dist < 0.06:
                    break
                else:
                    v = e / dist * vmax
                n = np.linalg.norm(v)
                if n > vmax:
                    v *= vmax / n
                self._send_world_velocity(rs, v, float(np.clip(self.KP_YAW * yaw_err, -self.W_MAX, self.W_MAX)))
                yield
        self.stop(rs)
        rs.path = None
        rs.status = "arrived"

    def face_point(self, rs: RobotState, target: np.ndarray, tol=0.008) -> Task:
        """Turn in place until `target` is straight ahead (the arm only reaches forward)."""
        hold = self.pose(rs).xy
        settled = 0
        for _ in range(100):
            yield from self.wait_until_tracked(rs)
            p = self.pose(rs)
            yaw_err = wrap(math.atan2(*(target - p.xy)[::-1]) - p.yaw)
            if abs(yaw_err) < tol:
                settled += 1
                if settled >= 2:
                    break
            else:
                settled = 0
            self._send_world_velocity(rs, (hold - p.xy) * self.KP_POS, float(np.clip(self.KP_YAW * yaw_err, -self.W_MAX, self.W_MAX)))
            yield
        self.stop(rs)

    # ---------------------------------------------------------- path planning
    def _all_cloths(self) -> list[ClothObservation]:
        return ([self.cloth] if self.cloth is not None else []) + list(self.others)

    @staticmethod
    def _box_of(c: ClothObservation, margin: float):
        return c.centre, c.u, c.v, c.half_long + margin, c.half_short + margin

    def _cloth_box(self, margin: float):
        return self._box_of(self.cloth, margin)

    def _robot_box(self, other: RobotState, margin: float):
        """Keep-out square around another robot (its size + ours + margin)."""
        hw = 2 * self.g.footprint_radius + margin
        return self.pose(other).xy, np.array([1.0, 0.0]), np.array([0.0, 1.0]), hw, hw

    def _inside(self, p: np.ndarray, box) -> bool:
        centre, u, v, hu, hv = box
        d = p - centre
        return abs(d @ u) < hu and abs(d @ v) < hv

    def _segment_clear(self, a: np.ndarray, b: np.ndarray, boxes) -> bool:
        n = max(2, int(np.linalg.norm(b - a) / 0.01))
        return not any(self._inside(a + (b - a) * s, box) for s in np.linspace(0, 1, n)[1:-1] for box in boxes)

    def plan_path(self, start: np.ndarray, goal: np.ndarray, avoid: list[RobotState] = ()) -> list[np.ndarray]:
        """Shortest way around the cloth (its rectangle grown by the robot's
        size) and around other robots (squares around them).

        Visibility graph over the obstacles' corners + Dijkstra. Good enough
        for a few obstacles; a home with furniture needs a real planner.
        """
        margin = self.g.footprint_radius + 0.05
        boxes = [self._box_of(c, margin) for c in self._all_cloths()] + [self._robot_box(r, 0.04) for r in avoid]
        boxes = [b for b in boxes if not self._inside(goal, b)]  # never let an obstacle hide the goal
        if not boxes:
            return [goal]
        prefix = []
        for box in boxes:
            if self._inside(start, box):  # already too close: back straight out first
                centre, u, v, hu, hv = box
                d = start - centre
                du, dv = hu - abs(d @ u), hv - abs(d @ v)
                out = start + (u * np.sign(d @ u) * (du + 0.02) if du < dv else v * np.sign(d @ v) * (dv + 0.02))
                prefix.append(out)
                start = out
        nodes = [start, goal]
        for centre, u, v, hu, hv in boxes:
            nodes += [centre + su * (hu + 0.03) * u + sv * (hv + 0.03) * v for su in (-1, 1) for sv in (-1, 1)]
        dist = {0: 0.0}
        prev: dict[int, int] = {}
        heap = [(0.0, 0)]
        while heap:
            d, i = heapq.heappop(heap)
            if i == 1:
                break
            if d > dist.get(i, math.inf):
                continue
            for j in range(len(nodes)):
                if j != i and self._segment_clear(nodes[i], nodes[j], boxes):
                    nd = d + float(np.linalg.norm(nodes[j] - nodes[i]))
                    if nd < dist.get(j, math.inf):
                        dist[j], prev[j] = nd, i
                        heapq.heappush(heap, (nd, j))
        if 1 not in prev:
            return prefix + [goal]
        path, i = [], 1
        while i != 0:
            path.append(nodes[i])
            i = prev[i]
        return prefix + path[::-1]

    def drive_all(self, moves: list[tuple[RobotState, Pose2D]]) -> Task:
        """Send robots to their poses without running into each other: in
        parallel when their routes stay apart, otherwise one at a time, each
        steering around the others."""
        gap = 2 * self.g.footprint_radius + 0.1
        def seg_dist(a0, a1, b0, b1):
            pa = [a0 + (a1 - a0) * t for t in np.linspace(0, 1, 20)]
            pb = [b0 + (b1 - b0) * t for t in np.linspace(0, 1, 20)]
            return min(np.linalg.norm(p - q) for p in pa for q in pb)
        close = any(
            seg_dist(self.pose(r1).xy, g1.xy, self.pose(r2).xy, g2.xy) < gap
            for (r1, g1), (r2, g2) in itertools.combinations(moves, 2)
        )
        if not close:
            yield from parallel(*(self.drive_to(r, g) for r, g in moves))
            return
        # one at a time: whoever's route passes nearest another robot goes last
        def worst(rg):
            r, g = rg
            return min(seg_dist(self.pose(r).xy, g.xy, self.pose(o).xy, self.pose(o).xy) for o, _ in moves if o is not r)
        for r, g in sorted(moves, key=worst, reverse=True):
            yield from self.drive_to(r, g, avoid_robots=[o for o, _ in moves if o is not r])

    # -------------------------------------------------------------- cloth
    def observe_cloth(self) -> Task:
        """Look at the towel (robots must be parked clear of it)."""
        for _ in range(5):
            yield
            obs = self.cloth_detector.detect(self.image, self.cam)
            if obs is not None:
                self.cloth = obs
                self.first_cloth = self.first_cloth or obs
                self.log(
                    f"cloth seen: {2*obs.half_long:.2f} x {2*obs.half_short:.2f} m, area {obs.area:.3f} m^2"
                )
                return obs
        raise FoldFailed("no towel in view")

    # ------------------------------------------------------------ fold plans
    # A planner looks at the cloth and returns (grab points, place points).
    # Every fold in this project is "pick these points up, put them there".

    def plan_half_fold(self, cloth: ClothObservation) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Fold a roughly rectangular item in half across its long side.

        Grab the two corners of one short edge and lay them on the opposite
        short edge. Fold toward the middle of the workspace so the result
        stays in camera view.
        """
        c, u, v = cloth.centre, cloth.u, cloth.v
        proj_u = (cloth.corners - c) @ u
        ends = {+1: cloth.corners[proj_u > 0], -1: cloth.corners[proj_u <= 0]}
        if any(len(e) != 2 for e in ends.values()):
            raise FoldFailed("could not find the item's two short edges")
        place_sign = min((+1, -1), key=lambda s: np.linalg.norm(ends[s].mean(axis=0)))
        grabs = list(ends[-place_sign])
        places = [ends[place_sign][np.argmin([abs((p - gp) @ v) for p in ends[place_sign]])] for gp in grabs]
        mid = (ends[-place_sign].mean(axis=0) + ends[place_sign].mean(axis=0)) / 2
        self.fold_line = (mid - v * (cloth.half_short + 0.08), mid + v * (cloth.half_short + 0.08))
        return grabs, places

    def plan_shirt_side_fold(self, cloth: ClothObservation, side: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Fold one side of a T-shirt (body panel + sleeve) in toward the middle.

        The fold line runs hem-to-collar at distance L from the centre line. L
        is chosen so the mirrored sleeve tip still lands inside the other fold
        line - then the second side folds cleanly over the first.
        """
        if self.shirt is None:
            frame = shirt_frame(cloth)
            k = shirt_keypoints(cloth.outline, frame)
            tips = frame.to_local(np.array([k.sleeve_left, k.sleeve_right]))[:, 0] - k.body_centre_h
            L = max(0.5 * k.body_half_width, float(np.max(np.abs(tips))) / 3 + 0.01)
            L = min(L, k.body_half_width - 0.05)
            self.frame, self.shirt = frame, (k.body_centre_h, L)
            hv = frame.to_local(cloth.outline)
            self.log(
                f"shirt found: collar points {np.round(frame.e_v, 2)}, body {2*k.body_half_width:.2f} m wide, "
                f"sleeve span {np.ptp(hv[:, 0]):.2f} m -> fold lines {L:.2f} m either side of centre"
            )
        frame, (hc, L) = self.frame, self.shirt
        k = shirt_keypoints(cloth.outline, frame)
        self.keypoints = {"sleeve L": k.sleeve_left, "sleeve R": k.sleeve_right, "hem L": k.hem_left, "hem R": k.hem_right}
        h0 = hc + side * L
        mirror = lambda p: p + 2 * (h0 - frame.to_local(p)[0, 0]) * frame.e_h
        grabs = [k.sleeve_left, k.hem_left] if side < 0 else [k.sleeve_right, k.hem_right]
        v = frame.to_local(cloth.outline)[:, 1]
        self.fold_line = tuple(frame.to_world(np.array([[h0, v.min() - 0.08], [h0, v.max() + 0.08]])))
        return grabs, [mirror(p) for p in grabs]

    def plan_frame_half_fold(self, cloth: ClothObservation) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Bottom corners up to the top, across the half-length line, in the
        garment's own frame (shirt: hem to collar; pants: hems to waist)."""
        frame = self.frame
        hv = frame.to_local(cloth.outline)
        h, v = hv[:, 0], hv[:, 1]
        v0 = (v.min() + v.max()) / 2
        # leftmost / rightmost outline points along the bottom edge (a 6 cm band:
        # works for square corners and for the rounded crease of an earlier fold)
        band = np.flatnonzero(v < v.min() + 0.06)
        bl = frame.to_world(hv[band[np.argmin(h[band])]])[0]
        br = frame.to_world(hv[band[np.argmax(h[band])]])[0]
        if np.linalg.norm(br - bl) < 0.4 * np.ptp(h):
            self.log(f"warning: bottom corners only {np.linalg.norm(br - bl):.2f} m apart")
        grabs = [bl, br]
        self.keypoints = {"bottom L": bl, "bottom R": br}
        self.fold_line = tuple(frame.to_world(np.array([[h.min() - 0.08, v0], [h.max() + 0.08, v0]])))
        return grabs, [p + 2 * (v0 - frame.to_local(p)[0, 1]) * frame.e_v for p in grabs]

    plan_shirt_half_fold = plan_frame_half_fold

    def plan_pants_leg_fold(self, cloth: ClothObservation) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Pants fold 1: lay the left leg on the right one, folding along the
        centre line. Grab the left waist corner and the left leg's outer hem."""
        if self.frame is None:
            self.frame = garment_frame(cloth, top="closed")
            hv = self.frame.to_local(cloth.outline)
            self.log(
                f"pants found: waist points {np.round(self.frame.e_v, 2)}, "
                f"{np.ptp(hv[:, 1]):.2f} m long, {np.ptp(hv[:, 0]):.2f} m wide"
            )
        frame = self.frame
        k = pants_keypoints(cloth.outline, frame)
        self.keypoints = {"waist L": k.waist_left, "waist R": k.waist_right, "hem L": k.hem_left, "hem R": k.hem_right}
        h0 = k.centre_h
        grabs = [k.waist_left, k.hem_left]
        v = frame.to_local(cloth.outline)[:, 1]
        self.fold_line = tuple(frame.to_world(np.array([[h0, v.min() - 0.08], [h0, v.max() + 0.08]])))
        return grabs, [p + 2 * (h0 - frame.to_local(p)[0, 0]) * frame.e_h for p in grabs]

    def _clearance(self, pts: np.ndarray, cloths: list[ClothObservation] | None = None) -> float:
        """Smallest distance from any of pts to any cloth (negative = on top of it)."""
        best = math.inf
        for c in self._all_cloths() if cloths is None else cloths:
            poly = c.outline.astype(np.float32).reshape(-1, 1, 2)
            best = min(best, min(-cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in pts))
        return best

    def plan_fold(self, grabs: list[np.ndarray], places: list[np.ndarray]) -> list[FoldAssignment]:
        """Decide where each robot stands and which robot takes which point.

        A robot carries its point by driving sideways relative to its arm, so
        it faces perpendicular to the carry direction - on whichever side keeps
        its base off the cloth for the whole carry.
        """
        options = []  # per grab point: both possible sides to stand on
        for gp, pp in zip(grabs, places):
            d = pp - gp
            perp = np.array([-d[1], d[0]]) / np.linalg.norm(d)
            opts = []
            for n in (perp, -perp):
                path = np.array([gp - n * self.REACH + d * s for s in np.linspace(0, 1, 8)])
                opts.append((self._clearance(path), n, path))
            options.append(opts)
        # Choose sides for all robots together: keep every base off the cloth
        # AND keep robots at least two bodies apart for the whole carry.
        gap = 2 * self.g.footprint_radius + 0.05
        def score(combo):
            clear = min(o[0] for o in combo)
            sep = min(
                (np.min(np.linalg.norm(a[2] - b[2], axis=1)) for a, b in itertools.combinations(combo, 2)), default=math.inf
            )
            return (sep >= gap, clear if sep >= gap else sep)
        combo = max(itertools.product(*options), key=score)
        if not score(combo)[0]:
            raise FoldFailed("no way to place the robots without them colliding")
        legs = []
        for gp, pp, (clearance, n, _) in zip(grabs, places, combo):
            if clearance < self.g.footprint_radius:
                self.log(f"warning: robot will pass within {clearance:.2f} m of the cloth")
            facing = math.atan2(n[1], n[0])
            stage = gp - n * self.REACH
            if not self.in_bounds(stage):
                self.log(f"warning: start position {np.round(stage, 2)} is outside the marked work area")
            legs.append((gp, pp, facing, Pose2D(stage[0], stage[1], facing)))
        robots = self.robots[: len(legs)]
        best = min(
            itertools.permutations(robots),
            key=lambda perm: sum(np.linalg.norm(self.pose(r).xy - leg[3].xy) for r, leg in zip(perm, legs)),
        )
        return [FoldAssignment(r, *leg) for r, leg in zip(best, legs)]

    # ---------------------------------------------------------- manipulation
    PILE_HOVER_Z = 0.22
    LOOK_Z = 0.12  # fingertip height while the wrist camera checks the grasp spot

    # ---------------------------------------------------------- wrist camera
    def _cam_world(self, rs: RobotState, T_rc: np.ndarray) -> np.ndarray:
        p = self.pose(rs)
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        T_wr = np.array([[c, -s, 0, p.x], [s, c, 0, p.y], [0, 0, 1, 0], [0, 0, 0, 1.0]])
        return T_wr @ T_rc

    @staticmethod
    def _to_pixel(K, T_wc, P):
        pc = np.linalg.inv(T_wc) @ np.r_[P, 1.0]
        if pc[2] <= 0.02:
            return None, None
        return (K @ (pc[:3] / pc[2]))[:2], pc[2]

    @staticmethod
    def _to_floor(K, T_wc, uv, z):
        ray = T_wc[:3, :3] @ (np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0]))
        o = T_wc[:3, 3]
        return o + ray * ((z - o[2]) / ray[2])

    def wrist_refine(self, rs: RobotState, target: np.ndarray, detector: ClothDetector, mode: str = "inside",
                     inset: float = 0.015, z_est: float = 0.006) -> Task:
        """Look at the grasp spot with the wrist camera and correct the aim:
        mode "inside" - nearest point at least `inset` inside the fabric;
        mode "corner" - nearest real corner of the fabric, then `inset` inside it.
        Returns the corrected target (world xy)."""
        cam = getattr(rs.driver, "wrist_camera", None)
        if cam is None:
            return target
        for _ in range(2):
            yield from self.wait(0.2)  # a fresh, steady image
            img, K, T_rc = cam()
            T_wc = self._cam_world(rs, T_rc)
            uv, depth = self._to_pixel(K, T_wc, np.r_[target, z_est])
            if uv is None:
                return target
            mask = detector.mask(img)
            if mask.sum() < 255 * 200:
                self.log(f"{rs.driver.name}: wrist camera sees no fabric at the grasp spot")
                return target
            px_per_m = K[0, 0] / depth
            pick = None
            if mode == "corner":
                pick = self._nearest_corner(mask, uv, inset * px_per_m, 0.08 * px_per_m)
            if pick is None:
                dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
                ys, xs = np.nonzero(dist >= inset * px_per_m)
                if not len(xs):
                    ys, xs = np.nonzero(mask)
                i = int(np.argmin((xs - uv[0]) ** 2 + (ys - uv[1]) ** 2))
                pick = np.array([xs[i], ys[i]], float)
            new = self._to_floor(K, T_wc, pick, z_est)[:2]
            shift = float(np.linalg.norm(new - target))
            self.wrist_corrections.append(round(shift, 4))
            if shift > 0.003:
                self.log(f"{rs.driver.name}: wrist camera moved the grasp {shift * 100:.1f} cm ({mode})")
            target = new
            if shift < 0.01:
                break
            yield from self.face_point(rs, target)
            yield from self.move_arm(rs, float(np.linalg.norm(target - self.pose(rs).xy)), self.LOOK_Z)
        return target

    @staticmethod
    def _nearest_corner(mask, uv, inset_px, radius_px):
        """Nearest convex corner of the fabric outline (interior angle < 135 deg),
        moved inset_px inside along its bisector."""
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        best, best_d = None, radius_px
        for cnt in contours:
            if cv2.contourArea(cnt) < 400:
                continue
            poly = cv2.approxPolyDP(cnt, max(2.0, inset_px * 0.6), True).reshape(-1, 2).astype(float)
            n = len(poly)
            if n < 3:
                continue
            for k in range(n):
                v, a, b = poly[k], poly[k - 1], poly[(k + 1) % n]
                ea, eb = (a - v) / (np.linalg.norm(a - v) + 1e-9), (b - v) / (np.linalg.norm(b - v) + 1e-9)
                if math.degrees(math.acos(np.clip(ea @ eb, -1, 1))) > 135:
                    continue
                bis = ea + eb
                if np.linalg.norm(bis) < 1e-6:
                    continue
                p = v + bis / np.linalg.norm(bis) * inset_px
                x, y = int(round(p[0])), int(round(p[1]))
                if not (0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]) or not mask[y, x]:
                    continue  # bisector points out of the fabric: not a convex corner
                d = float(np.linalg.norm(v - uv))
                if d < best_d:
                    best, best_d = p, d
        return best

    def pick(self, rs: RobotState, corner: np.ndarray, inset: float = 0.015, touch: bool = False,
             refine: str | None = "inside", detector: ClothDetector | None = None, depth: float = 0.012) -> Task:
        """Grasp near a corner. We aim `inset` metres inside the cloth: aiming at
        the exact edge risks closing on bare floor.

        touch=True (for piles): lower slowly until the fingertip touches fabric,
        then pinch only the top layer(s): fabric within `depth` of the top."""
        if self.cloth is not None and inset > 0:
            inward = self.cloth.centre - corner
            corner = corner + inward / np.linalg.norm(inward) * inset
        rs.status = "aiming"
        r = yield from self.aim_within_reach(rs, corner)
        detector = detector or self.cloth_detector
        if refine and getattr(rs.driver, "wrist_camera", None) is not None:
            rs.status = "looking (wrist camera)"
            yield from self.move_arm(rs, r, self.LOOK_Z)
            corner = yield from self.wrist_refine(rs, corner, detector, refine)
            r = yield from self.aim_within_reach(rs, corner)
        rs.status = "reaching"
        if touch:
            # The camera can't see height: it located the target as if the cloth
            # lay on the floor. When the fingertip touches fabric higher up, the
            # real point is elsewhere along the camera's line of sight - re-aim
            # there and touch again (a depth camera would make this unnecessary).
            pixel = self.cam.world_to_pixel(np.array([[corner[0], corner[1], 0.006]]))
            z = self.PILE_HOVER_Z
            yield from self.move_arm(rs, r, z)
            for attempt in range(3):
                while z > self.GRASP_Z and not rs.driver.touching():
                    z = max(self.GRASP_Z, z - 0.006)
                    self.set_tip(rs, r, z)
                    yield
                if z <= 0.02 or attempt == 2:
                    break
                seen = self.cam.pixel_to_world(pixel, z=z)[0, :2]
                if np.linalg.norm(seen - corner) < 0.015:
                    break
                self.log(f"{rs.driver.name}: touched fabric {z * 100:.0f} cm up - re-aiming {np.linalg.norm(seen - corner) * 100:.0f} cm")
                corner = seen
                z = min(self.PILE_HOVER_Z, z + 0.06)
                yield from self.move_arm(rs, rs.tip[0], z)
                r = yield from self.aim_within_reach(rs, corner)
                yield from self.move_arm(rs, r, z)
            self.last_touch_z = z
            yield from self.wait(0.2)
            rs.driver.set_gripper(True, depth=depth)
        else:
            yield from self.move_arm(rs, r, self.HOVER_Z)
            yield from self.move_arm(rs, r, self.GRASP_Z, speed=0.1)
            rs.driver.set_gripper(True)
        yield from self.wait(0.3)
        yield from self.move_arm(rs, r, self.HOLD_Z, speed=0.15)
        ok = rs.driver.holding()
        rs.status = "holding" if ok else "missed"
        if not ok:
            self.log(f"{rs.driver.name}: grasp missed at {np.round(corner, 3)} (fingertip closed at height {getattr(self, 'last_touch_z', rs.tip[1]):.3f} m)")
        return ok

    def can_reach(self, r: float) -> bool:
        """Can the fingertip get to reach r both at grasp height and at every height it passes on the way down?"""
        try:
            for z in (self.GRASP_Z, self.LOOK_Z, self.HOVER_Z, self.HOLD_Z):
                arm_ik_auto(self.g, r + 0.01, z)
            return True
        except Unreachable:
            return False

    def aim_within_reach(self, rs: RobotState, target: np.ndarray) -> Task:
        """Face `target`; if it is beyond the arm's reach (e.g. the wrist camera
        moved the corner), creep the base straight toward it first. Returns the reach."""
        yield from self.face_point(rs, target)
        for _ in range(3):
            p = self.pose(rs).xy
            d = float(np.linalg.norm(target - p))
            if self.can_reach(d):
                break
            u = (target - p) / d
            stand = target - u * self.REACH
            self.log(f"{rs.driver.name}: target {d * 100:.0f} cm away, beyond reach - moving {(d - self.REACH) * 100:.0f} cm closer")
            yield from self.drive_to(rs, Pose2D(float(stand[0]), float(stand[1]), math.atan2(u[1], u[0])), avoid_cloth=False,
                                     timeout=15.0)
            yield from self.face_point(rs, target)
        return float(np.linalg.norm(target - self.pose(rs).xy))

    def release_and_back_off(self, rs: RobotState, back: float = 0.15) -> Task:
        rs.driver.set_gripper(False)
        yield from self.wait(0.4)
        yield from self.move_arm(rs, rs.tip[0], self.HOVER_Z)
        p = self.pose(rs)
        while back > 0.02 and not self.in_bounds(p.xy - p.heading * back):
            back /= 2  # don't back out of the camera's view
        if back > 0.02:
            goal = Pose2D(*(p.xy - p.heading * back), p.yaw)
            yield from self.drive_to(rs, goal, avoid_cloth=False, pos_tol=0.02, yaw_tol=0.05)
        yield from self.move_arm(rs, *self.HOME_TIP)
        rs.status = "idle"

    def carry(self, plan: list[FoldAssignment]) -> Task:
        """Both robots drive in lock-step, lifting the edge in an arc over the cloth.

        A clean fold of length L wants the edge lifted about L/2. With the arm
        stretched out the tip only reaches ~30 cm, so near the top of the arc
        the arm pulls in (shorter reach -> more height) while the base drives
        the same distance toward the cloth: the fingertip stays on its line.
        """
        starts = [self.pose(a.robot).xy.copy() for a in plan]
        deltas = [a.place - a.grab for a in plan]
        lengths = [float(np.linalg.norm(d)) for d in deltas]
        T = max(4.0, max(lengths) / 0.08)
        peaks = [min(self.MAX_LIFT, 0.45 * ln + 0.05) for ln in lengths]
        reach = [a.robot.tip[0] for a in plan]
        tuck = [max(0.0, r - self.PEAK_REACH) for r in reach]  # how far the arm pulls in at the top
        for a in plan:
            a.robot.status = "folding"
        n = int(T / CTRL_DT)
        for k in range(1, n + 1):
            s, ds = min_jerk(k / n)
            arc, darc = math.sin(math.pi * s), math.pi * math.cos(math.pi * s) * ds / T
            for a, p0, d, r, peak, tk in zip(plan, starts, deltas, reach, peaks, tuck):
                rs = a.robot
                if self.tracker.age(rs.id, self.t) > self.STALE_LIMIT:
                    self.stop(rs)
                    continue
                p = self.pose(rs)
                facing = np.array([math.cos(a.facing), math.sin(a.facing)])
                target = p0 + s * d + facing * tk * arc  # lean in as the arm pulls in
                v = d * ds / T + facing * tk * darc + (target - p.xy) * self.KP_POS
                self._send_world_velocity(rs, v, float(np.clip(self.KP_YAW * wrap(a.facing - p.yaw), -self.W_MAX, self.W_MAX)))
                self.set_tip(rs, r - tk * arc, self.HOLD_Z + (peak - self.HOLD_Z) * arc)
            yield
        for a in plan:
            self.stop(a.robot)
        # fine-position each robot so the corner lands on its target
        yield from parallel(
            *(self.drive_to(a.robot, Pose2D(*(p0 + d), a.facing), avoid_cloth=False, pos_tol=0.01) for a, p0, d in zip(plan, starts, deltas))
        )

    # ------------------------------------------------------------- top level
    def execute_fold(self, label: str, planner, attempts: int = 2) -> Task:
        for attempt in range(1, attempts + 1):
            self.phase = f"{label}: looking"
            cloth = yield from self.observe_cloth()
            plan = self.plan_fold(*planner(cloth))
            for a in plan:
                self.log(f"{a.robot.driver.name}: grab {np.round(a.grab, 3)} -> place at {np.round(a.place, 3)}")
            self.phase = f"{label}: robots to start positions"
            yield from self.drive_all([(a.robot, a.stage) for a in plan])
            self.phase = f"{label}: grasping"
            ok = yield from parallel(*(self.pick(a.robot, a.grab, inset=0.015 * attempt, refine="corner") for a in plan))
            if all(ok):
                self.phase = f"{label}: folding"
                yield from self.carry(plan)
                self.phase = f"{label}: placing"
                yield from parallel(*(self.move_arm(a.robot, a.robot.tip[0], self.PLACE_Z, speed=0.1) for a in plan))
                yield from parallel(*(self.release_and_back_off(a.robot) for a in plan))
                self.fold_line = None
                self.keypoints = {}
                self.log(f"{label} done")
                return True
            self.log(f"{label}: grasp failed {ok} (attempt {attempt}) - letting go and re-planning")
            yield from parallel(*(self.release_and_back_off(a.robot) for a in plan))
        raise FoldFailed(f"{label} failed after {attempts} attempts")

    def _start(self) -> Task:
        while not self.cam.calibrated or len(self.tracker.poses) < len(self.robots):
            yield
        self.log("all robots located: " + ", ".join(f"{r.driver.name} at {np.round(self.pose(r).xy, 2)}" for r in self.robots))

    def _finish(self) -> Task:
        self.phase = "checking result"
        self.keypoints = {}
        final = yield from self.observe_cloth()
        self.phase = "done"
        return final

    def fold_towel(self, folds: int = 2) -> Task:
        yield from self._start()
        for i in range(folds):
            yield from self.execute_fold(f"fold {i+1}/{folds}", self.plan_half_fold)
        return (yield from self._finish())

    def fold_shirt(self) -> Task:
        """Standard retail fold: left side in, right side in, then in half."""
        yield from self._start()
        yield from self.execute_fold("fold 1/3 left side + sleeve", lambda c: self.plan_shirt_side_fold(c, -1))
        yield from self.execute_fold("fold 2/3 right side + sleeve", lambda c: self.plan_shirt_side_fold(c, +1))
        yield from self.execute_fold("fold 3/3 hem to collar", self.plan_frame_half_fold)
        return (yield from self._finish())

    def fold_pants(self) -> Task:
        """Leg over leg, then hems to waist, then in half again."""
        yield from self._start()
        yield from self.execute_fold("fold 1/3 leg over leg", self.plan_pants_leg_fold)
        yield from self.execute_fold("fold 2/3 hems to waist", self.plan_frame_half_fold)
        yield from self.execute_fold("fold 3/3 in half again", self.plan_frame_half_fold)
        return (yield from self._finish())
