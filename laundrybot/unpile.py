"""Unpiling: separate a pile of garments and spread each one flat.

    for each item, top-most first:
        drag it out of the pile to a free spot     (one robot)
        repeat while its flat area keeps growing:  (two robots)
            grab its two farthest-apart points
            lift, back away until the fabric is taut
            sweep sideways while lowering -> it lies down flat
            let go, look again

"Top-most" is guessed as the item showing the most fabric. Items are told
apart by colour here; a real product needs an instance-segmentation model in
the same place (`Unpiler.observe_items`).
"""
from __future__ import annotations

import itertools
import math

import cv2
import numpy as np

from .interfaces import ROD_GRIP_TILT, ROD_SIZE
from .director import CTRL_DT, Director, FoldFailed, Pose2D, RobotState, Task, min_jerk, parallel, wrap
from . import garment_check
from .fold_class import fold_features
from .kinematics import HAND_DOWN, Unreachable, arm_ik
from .perception import ClothDetector, ClothObservation
from .spreading import EdgeScorer, HeightMap, corner_angle, edge_features, probe_features
from .spreading import PROBE_MODEL_PATH
from .edge_net import EdgeNet, edge_patch
from .edge_net import scalars as edge_scalars


class Unpiler(Director):
    DRAG_LIFT = 0.22  # fingertip height while dragging an item out (it mostly slides)
    DRAG_SPEED = 0.15
    DRAG_PAST = 0.30  # pull the grasped point this far past the spot centre
    SPREAD_LIFT = 0.32
    TENSION_N = 0.8  # taut when the anchor robot's sideways pull rises this much
    TENSION_MIN_PULL = 0.0  # don't judge tautness before backing off this far (m)
    TENSION_SMOOTH = 1  # average the reading over this many ticks
    TENSION_SLOPE = None  # if set: taut when the pull rises faster than this per metre backed off (over ~2 cm)
    PULL_MAX = 0.6  # ... or after this far
    PULL_SPEED = 0.05
    SWEEP = 0.35  # sideways sweep while laying the item down
    MAX_SPREADS = 4
    NO_GAIN_PATIENCE = 2  # stop after this many spreads in a row that didn't help
    SPREAD_STRATEGY = "edge-learned"  # learned edge pick: +0.057 final flatness over the hand rule on 169 new garments (README)
    # also "edge-learned" (wrist survey + learned ridge scorer, slightly ahead in sim: README), "edge-net" (CNN)
    # and "edge-explore" (data collection)
    EXPLORE = 0.5  # edge-explore: chance of a random candidate instead of the hand-written pick
    # after spreading: compare with the garment's flat shape and pull out what is still folded (garment_check.py)
    FIX_FOLDS = False
    FIX_MAX = 6  # fix attempts (rod sweeps) per garment
    FIX_MIN_AREA = 0.01  # m^2 of the flat shape missing before it's worth a try
    FIX_DONE = 0.95  # stop when this much of the flat shape is laid out
    FIX_STOP_WORSE = 2  # stop after this many sweeps in a row that lowered the estimated coverage
    FIX_MIN_FIT = 0.85  # don't trust a fit leaving more of the visible fabric outside the flat shape
    EDGE_LIFT = 0.10  # fingertip height while unrolling by an edge
    EDGE_DRAG = 0.35  # how far both robots back off, drawing the fabric out flat
    EDGE_STRAIGHTEN = 0.25  # max pull along the edge to straighten it
    # edge-probe: grab an edge, lift it, pull it straight and look before
    # committing; if it looks poor, put it down and test the next one
    PROBE_MAX: int | None = None  # edges to test per spread (None: what the probe model's training chose, else 3)
    PROBE_COMMIT: float | None = None  # commit at once if predicted this much better than an average edge

    def __init__(self, K, floor_markers, robots, geometry, items: dict[str, tuple[int, int]], spots, log=print):
        super().__init__(K, floor_markers, robots, geometry, log)
        self.detectors = {n: ClothDetector(hue_range=h, min_area_px=800) for n, h in items.items()}
        self.spots = [np.asarray(s, float) for s in spots]
        self.views: dict[str, ClothObservation] = {}
        self.spot_of: dict[str, int] = {}
        self.history: dict[str, list[float]] = {}  # visible area after each step
        self.tension_traces: dict[str, list] = {}  # (backed off m, pull rise N) while pulling taut
        self.on_spread = None  # optional callback(name) after every spread attempt (evaluation)
        self.spread_log: list[dict] = []  # one entry per edge spread: strategy, features of the chosen edge...
        self.height_maps: list = []  # (name, HeightMap) from wrist surveys
        self.garment_check = None  # latest flat-shape check (for drawing)
        self.checks: list = []  # every flat-shape check: (name, GarmentCheck)
        self.fold_classifier = None  # fold features -> P(flap lies on top); see fold_class.py
        self.fold_looks: list = []  # (name, fine HeightMap) of each close look at a fold
        self.fold_oracle = None  # evaluation only: name -> GarmentCheck from the simulator's truth (eval/oracle.py)
        self.on_fix_decision = None  # callback(name, view, missing part, height map, check), for collecting data
        self.scorer: EdgeScorer | None = None
        self.edge_net: EdgeNet | None = None
        self.probe_scorer: EdgeScorer | None = None
        self.rng = np.random.default_rng(0)
        self.FORCE_PICK: int | None = None  # data collection: always take the k-th candidate
        self.on_decision = None  # data collection: called with (name, view, home, candidates, height map)

    # ------------------------------------------------------------ perception
    def observe_items(self) -> Task:
        yield
        views = {n: d.detect(self.image, self.cam, merge=True) for n, d in self.detectors.items()}
        self.views = {n: v for n, v in views.items() if v is not None}
        return self.views

    def focus(self, name: str) -> ClothObservation:
        self.cloth = self.views[name]
        self.others = [v for n, v in self.views.items() if n != name]
        return self.cloth

    def isolated(self, name: str) -> bool:
        v = self.views.get(name)
        if v is None or v.pieces > 1:
            return False
        others = [o for n, o in self.views.items() if n != name]
        return not others or self._clearance(v.outline[::3], others) > 0.03

    # --------------------------------------------------------------- helpers
    def clamp_in_bounds(self, start: np.ndarray, end: np.ndarray, margin: float = 0.1) -> np.ndarray:
        """Shorten the move start->end so it stays inside the work area."""
        for s in np.linspace(1, 0, 21):
            p = start + (end - start) * s
            if self.in_bounds(p, margin):
                return p
        return start

    def park_away(self, rs: RobotState, keep_clear: list[np.ndarray]) -> Task:
        """Move an idle robot out of the way of points another robot will pass."""
        (x0, y0), (x1, y1) = self.bounds
        parks = [np.array(p) for p in ((x0 + 0.5, y0 + 0.4), (x1 - 0.5, y0 + 0.4), (x0 + 0.5, y1 - 0.4), (x1 - 0.5, y1 - 0.4))]
        far = lambda p: min(np.linalg.norm(p - q) for q in keep_clear)
        here = self.pose(rs).xy
        if far(here) > 0.8:
            return
        best = max(parks, key=far)
        yield from self.drive_to(rs, Pose2D(best[0], best[1], self.pose(rs).yaw), pos_tol=0.05, yaw_tol=0.2)

    # ------------------------------------------------------------- drag out
    def drag_to_spot(self, name: str, spot: np.ndarray) -> Task:
        v = self.focus(name)
        pts = v.inner_points
        if pts is None or not len(pts):
            raise FoldFailed(f"{name}: no visible fabric to grab")
        grab = pts[np.argmin(np.linalg.norm(pts - spot, axis=1))]  # its edge nearest the spot
        d = spot - grab
        dirn = d / max(np.linalg.norm(d), 1e-6)
        facing = math.atan2(-dirn[1], -dirn[0])  # look back at the pile, pull by reversing
        stage = grab + dirn * self.REACH
        end = self.clamp_in_bounds(stage, spot + dirn * (self.DRAG_PAST + self.REACH))
        rs = min(self.robots, key=lambda r: np.linalg.norm(self.pose(r).xy - stage))
        other = [r for r in self.robots if r is not rs]
        self.keypoints = {f"grab {name}": grab}
        self.fold_line = (grab, end - dirn * self.REACH)
        self.log(f"{name}: {rs.driver.name} drags it from {np.round(grab, 2)} toward spot {np.round(spot, 2)}")
        yield from parallel(
            *(self.park_away(o, [stage, end, (stage + end) / 2]) for o in other),
            self.drive_to(rs, Pose2D(stage[0], stage[1], facing), avoid_robots=other),
        )
        ok = yield from self.pick(rs, grab, inset=0.0, touch=True, refine="inside", detector=self.detectors[name])
        if not ok:
            self.log(f"{name}: missed the grasp")
            yield from self.release_and_back_off(rs)
            return False
        yield from self.move_arm(rs, rs.tip[0], self.DRAG_LIFT, speed=0.2)
        rs.status = "dragging"
        yield from self.drive_to(rs, Pose2D(end[0], end[1], facing), avoid_cloth=False, pos_tol=0.03, yaw_tol=0.05, v_max=self.DRAG_SPEED)
        yield from self.move_arm(rs, rs.tip[0], self.PLACE_Z, speed=0.15)
        yield from self.release_and_back_off(rs, back=0.1)
        self.fold_line, self.keypoints = None, {}
        return True

    # --------------------------------------------------------------- spread
    def plan_spread(self, v: ClothObservation):
        """Two far-apart points on the item, robots standing beyond them on the
        line through them, and the side to sweep toward. None if nothing fits."""
        hull, inner = v.outline, v.inner_points
        if inner is None or len(inner) < 2:
            return None
        dist = np.linalg.norm(hull[:, None] - hull[None], axis=2)
        pairs = np.dstack(np.unravel_index(np.argsort(-dist, axis=None), dist.shape))[0]
        snap = lambda p: inner[np.argmin(np.linalg.norm(inner - p, axis=1))]
        longest = dist.max()
        for i, j in pairs:
            if i >= j:
                continue
            if dist[i, j] < 0.6 * longest:  # only fairly far-apart pairs are worth it
                break
            p1, p2 = snap(hull[i]), snap(hull[j])
            if np.linalg.norm(p2 - p1) < 0.15:
                continue
            u = (p2 - p1) / np.linalg.norm(p2 - p1)
            stages = [p1 - u * self.REACH, p2 + u * self.REACH]
            # room to stand plus a little to back away; the pull itself stops at the work-area edge
            room = [p1 - u * (self.REACH + 0.1), p2 + u * (self.REACH + 0.1)]
            if not all(self.in_bounds(p, 0.0) for p in room):
                continue
            if self.others and self._clearance(np.array(stages), self.others) < self.g.footprint_radius:
                continue
            w = np.array([-u[1], u[0]])
            best = None
            for sgn in (1, -1):
                ends = [p + sgn * w * self.SWEEP for p in room]
                if not all(self.in_bounds(p, 0.05) for p in ends):
                    continue
                space = self._clearance(np.array(ends), self.others) if self.others else 9.0
                if best is None or space > best[0]:
                    best = (space, sgn * w)
            if best is None:
                continue
            facings = [math.atan2(u[1], u[0]), math.atan2(-u[1], -u[0])]  # each faces the item
            return [p1, p2], [Pose2D(s[0], s[1], f) for s, f in zip(stages, facings)], best[1]
        return None

    def spread_once(self, name: str, refine: str = "inside") -> Task:
        v = self.focus(name)
        plan = self.plan_spread(v)
        if plan is None:
            self.log(f"{name}: no room to spread it")
            return False
        grabs, stages, sweep = plan
        robots = self.robots[:2]
        if sum(np.linalg.norm(self.pose(r).xy - s.xy) for r, s in zip(robots[::-1], stages)) < sum(
            np.linalg.norm(self.pose(r).xy - s.xy) for r, s in zip(robots, stages)
        ):
            robots = robots[::-1]
        self.keypoints = {"grab 1": grabs[0], "grab 2": grabs[1]}
        self.fold_line = (grabs[0], grabs[1])
        yield from self.drive_all(list(zip(robots, stages)))
        ok = yield from parallel(*(self.pick(r, g, inset=0.0, touch=True, refine=refine, detector=self.detectors[name])
                                   for r, g in zip(robots, grabs)))
        if not all(ok):
            self.log(f"{name}: spread grasp failed {ok}")
            yield from parallel(*(self.release_and_back_off(r, back=0.1) for r in robots))
            return False
        yield from parallel(*(self.move_arm(r, r.tip[0], self.SPREAD_LIFT, speed=0.2) for r in robots))

        # Pull it taut. One robot holds still (the anchor) while the other backs
        # away. Dragging cloth over the floor is felt only by the robot that
        # moves; the anchor feels a pull only once the fabric between the two
        # grippers is actually tight - that's the signal to stop.
        room = [0.0, 0.0]
        for i, r in enumerate(robots):
            p, out = self.pose(r).xy, -self.pose(r).heading
            room[i] = max((d for d in np.linspace(0, self.PULL_MAX, 19) if self.in_bounds(p + out * d, 0.05)), default=0.0)
        puller = int(np.argmax(room))
        yield from self.pull_taut(name, robots[puller], robots[1 - puller], -self.pose(robots[puller]).heading, room[puller])

        # sweep sideways while lowering: the hanging part lies down flat
        for r in robots:
            r.status = "laying down"
        p0 = [self.pose(r).xy.copy() for r in robots]
        yaws = [self.pose(r).yaw for r in robots]
        T = 4.0
        n = int(T / CTRL_DT)
        for k in range(1, n + 1):
            s, ds = min_jerk(k / n)
            for r, p, yaw in zip(robots, p0, yaws):
                target = p + sweep * self.SWEEP * s
                vel = sweep * self.SWEEP * ds / T + (target - self.pose(r).xy) * self.KP_POS
                self._send_world_velocity(r, vel, float(np.clip(self.KP_YAW * wrap(yaw - self.pose(r).yaw), -1, 1)))
                self.set_tip(r, r.tip[0], self.SPREAD_LIFT + (self.PLACE_Z - self.SPREAD_LIFT) * s)
            yield
        for r in robots:
            self.stop(r)
        yield from parallel(*(self.release_and_back_off(r, back=0.12) for r in robots))
        self.fold_line, self.keypoints = None, {}
        return True

    def pull_taut(self, name: str, puller: RobotState, anchor: RobotState, direction: np.ndarray, max_dist: float) -> Task:
        """Move `puller` along `direction` until the fabric between it and the
        still `anchor` is tight (the anchor's pull climbs steeply) or max_dist."""
        puller.status, anchor.status = "pulling taut", "anchoring"
        start = self.pose(puller).xy.copy()
        yield from self.wait(0.5)  # let the lifted cloth stop swinging
        readings = []
        for _ in range(5):
            readings.append(np.linalg.norm(anchor.driver.gripper_force()[:2]))
            yield
        base = float(np.mean(readings))
        rise, recent, trace, taut = 0.0, [], [], False
        for _ in range(int(max_dist / self.PULL_SPEED / CTRL_DT) + 10):
            recent = (recent + [np.linalg.norm(anchor.driver.gripper_force()[:2])])[-self.TENSION_SMOOTH:]
            rise = float(np.mean(recent)) - base
            moved_now = float(np.linalg.norm(self.pose(puller).xy - start))
            trace.append((round(moved_now, 3), round(rise, 2)))
            if self.TENSION_SLOPE is not None:  # taut = the pull climbs steeply as we move
                older = [t for t in trace if moved_now - t[0] >= 0.02]
                slope = (rise - older[-1][1]) / max(moved_now - older[-1][0], 1e-6) if older else 0.0
                taut = slope > self.TENSION_SLOPE
            else:
                taut = rise > self.TENSION_N and moved_now >= self.TENSION_MIN_PULL
            if taut or moved_now >= max_dist:
                break
            self._send_world_velocity(puller, direction * self.PULL_SPEED, 0.0)
            self.stop(anchor)
            yield
        self.tension_traces.setdefault(name, []).append({"base": round(base, 2), "trace": trace})
        self.stop(puller)
        self.stop(anchor)
        moved = np.linalg.norm(self.pose(puller).xy - start)
        self.log(f"{name}: {puller.driver.name} pulled {moved:.2f} m until {'taut' if taut else 'out of room'}")
        return float(moved), bool(taut)

    # ------------------------------------------------------- edge strategy
    def edge_candidates(self, v: ClothObservation, home: np.ndarray | None = None) -> list[dict]:
        """Every pair of neighbouring outline corners that could be spread by:
        two corners of one edge with most of the fabric on one side, room for
        both robots to stand and back away. Each: grabs, stages, n (from the
        edge toward the bulk; the fabric moves toward -n), the hand-written
        score, and features for the learned scorer."""
        if v.inner_points is None or len(v.inner_points) < 20:
            return []
        outline = max(v.piece_outlines or [v.outline], key=len)
        poly = cv2.approxPolyDP((outline * 1000).astype(np.float32).reshape(-1, 1, 2), 25.0, True).reshape(-1, 2) / 1000.0
        if len(poly) < 3:
            return []
        signed = 0.5 * np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1])
        corners = []
        for k in range(len(poly)):
            a, b, c = poly[k - 1], poly[k], poly[(k + 1) % len(poly)]
            ang = corner_angle(a, b, c)
            convex = np.sign((b - a)[0] * (c - b)[1] - (b - a)[1] * (c - b)[0]) == np.sign(signed)
            if convex and ang < 140:
                corners.append((b, ang))
        if len(corners) < 2:
            corners = [(poly[k], corner_angle(poly[k - 1], poly[k], poly[(k + 1) % len(poly)])) for k in range(len(poly))]
        inner = v.inner_points
        centre = inner.mean(axis=0)
        out = []
        for i, j in itertools.combinations(range(len(corners)), 2):
            (pi, ai), (pj, aj) = corners[i], corners[j]
            pi, pj = np.asarray(pi), np.asarray(pj)
            d = float(np.linalg.norm(pj - pi))
            if not 0.18 <= d <= 0.8:
                continue
            u = (pj - pi) / d
            n = np.array([-u[1], u[0]])
            if (centre - pi) @ n < 0:
                n = -n  # toward the bulk
            frac = float(np.mean((inner - pi) @ n > -0.02))
            if frac < 0.8:
                continue
            stages = self.stage_pair(pi, pj, n)
            if stages is None:
                continue
            si, sj = stages[0].xy, stages[1].xy
            ends = [si - n * self.EDGE_DRAG, sj - n * self.EDGE_DRAG]
            if not all(self.in_bounds(p, 0.05) for p in [si, sj] + ends):
                continue
            if self.others and self._clearance(np.array([si, sj] + ends), self.others) < self.g.footprint_radius:
                continue
            score = d * frac
            if home is not None:
                to_home = home - centre
                if np.linalg.norm(to_home) > 0.1:
                    score *= 1.0 + 0.6 * float(-n @ to_home) / float(np.linalg.norm(to_home))
            out.append({"grabs": [pi, pj], "stages": stages, "n": n, "score": score, "angles": (ai, aj)})
        return sorted(out, key=lambda c: -c["score"])

    def stage_pair(self, pi: np.ndarray, pj: np.ndarray, n: np.ndarray) -> list[Pose2D] | None:
        """Where two robots stand to grab pi and pj and pull toward -n: REACH behind
        each point, facing n, angled outward until their bases clear each other."""
        u = (pj - pi) / max(float(np.linalg.norm(pj - pi)), 1e-9)
        sep_min = 2 * self.g.footprint_radius + 0.06
        for theta in np.radians(np.arange(0, 61, 5)):
            ni = np.array([math.cos(theta) * n[0] + math.sin(theta) * u[0], math.cos(theta) * n[1] + math.sin(theta) * u[1]])
            nj = np.array([math.cos(theta) * n[0] - math.sin(theta) * u[0], math.cos(theta) * n[1] - math.sin(theta) * u[1]])
            si, sj = pi - ni * self.REACH, pj - nj * self.REACH
            if np.linalg.norm(si - sj) >= sep_min:
                return [Pose2D(si[0], si[1], math.atan2(ni[1], ni[0])), Pose2D(sj[0], sj[1], math.atan2(nj[1], nj[0]))]
        return None

    def plan_edge_spread(self, v: ClothObservation, home: np.ndarray | None = None):
        """The hand-written choice: the longest edge with the most fabric
        behind it, preferring to pull the fabric toward `home`. (grabs, stages, n) or None."""
        cands = self.edge_candidates(v, home)
        return None if not cands else (cands[0]["grabs"], cands[0]["stages"], cands[0]["n"])

    # ---------------------------------------------------------- wrist survey
    SURVEY_REACH, SURVEY_HAND = 0.25, math.radians(-60)  # arm high, hand tilted: wrist camera sees ~0.1-0.9 m ahead
    SURVEY_DIST = 0.45  # base centre -> garment centre

    def survey(self, name: str, v: ClothObservation) -> Task:
        """Both robots look down at the garment with their wrist cameras from
        opposite sides; their depth images make a height map of the fabric."""
        robots = [r for r in self.robots[:2] if hasattr(r.driver, "wrist_depth")]
        if not robots:
            return None
        centre = v.inner_points.mean(axis=0) if v.inner_points is not None else v.centre
        lo, hi = v.outline.min(axis=0) - 0.1, v.outline.max(axis=0) + 0.1
        hm = HeightMap(lo, hi)
        reach_out = float(np.max(np.linalg.norm(v.outline - centre, axis=1)))
        dist = max(self.SURVEY_DIST, reach_out + self.g.footprint_radius + 0.03)
        d0 = self.pose(robots[0]).xy - centre
        a0 = math.atan2(d0[1], d0[0])
        moves = []
        for k, r in enumerate(robots):
            for da in np.radians([0, 25, -25, 50, -50, 80, -80]):
                a = a0 + k * math.pi + da
                p = centre + dist * np.array([math.cos(a), math.sin(a)])
                if self.in_bounds(p, 0.05) and not (self.others and self._clearance(p[None], self.others) < self.g.footprint_radius):
                    moves.append((r, Pose2D(p[0], p[1], math.atan2(*(centre - p)[::-1]))))
                    break
        if not moves:
            return None
        self.phase = f"{name}: wrist cameras look for hidden folds"
        yield from self.drive_all(moves)
        q_look = arm_ik(self.g, self.SURVEY_REACH, self._survey_z(), self.SURVEY_HAND)
        for r, _ in moves:
            r.driver.set_arm_joints(q_look)
        yield from self.wait(1.5)
        for r, _ in moves:
            depth, K, T_rc = r.driver.wrist_depth()
            img, _, _ = r.driver.wrist_camera()
            hm.add(depth, K, self._cam_world(r, T_rc), self.detectors[name].mask(img))
        for r, _ in moves:
            self.set_tip(r, *self.HOME_TIP)
        yield from self.wait(1.0)
        self.height_maps.append((name, hm))
        return hm

    def _survey_z(self) -> float:
        z = 0.05
        for zz in np.arange(0.05, 0.6, 0.01):
            try:
                arm_ik(self.g, self.SURVEY_REACH, zz, self.SURVEY_HAND)
                z = zz
            except Unreachable:
                pass
        return z - 0.01

    @staticmethod
    def _same_edge(a, b, tol: float = 0.08) -> bool:
        a, b = np.asarray(a, float), np.asarray(b, float)
        return max(np.linalg.norm(a - b, axis=1)) < tol or max(np.linalg.norm(a - b[::-1], axis=1)) < tol

    def choose_edge(self, name: str, v: ClothObservation, home: np.ndarray, exclude=(), prefer=None) -> Task:
        """(candidate, log entry) by SPREAD_STRATEGY: 'edge' = hand-written score;
        'edge-learned' = wrist survey + learned scorer; 'edge-explore' = wrist
        survey + a random candidate half the time (to collect training data);
        'edge-probe' = order as edge-learned, then test by lifting (edge_spread_once).
        exclude: grab pairs already tested; prefer: take the candidate nearest these grabs."""
        cands = [c for c in self.edge_candidates(v, home) if not any(self._same_edge(c["grabs"], g) for g in exclude)]
        if prefer is not None and cands:
            want = np.asarray(prefer, float)

            def near(c):
                g = np.asarray(c["grabs"], float)
                return min(np.linalg.norm(g - want, axis=1).sum(), np.linalg.norm(g - want[::-1], axis=1).sum())
            cands.sort(key=near)
            cands = cands[:1]
        entry = {"strategy": self.SPREAD_STRATEGY, "candidates": len(cands)}
        self.spread_log.append(entry)
        if not cands:
            return None, entry
        hm = None
        if self.SPREAD_STRATEGY in ("edge-learned", "edge-explore", "edge-net", "edge-probe") or self.FORCE_PICK is not None:
            hm = yield from self.survey(name, v)
        for c in cands:
            c["features"] = edge_features(c["grabs"][0], c["grabs"][1], c["n"], v.inner_points, v.outline, v.area,
                                          v.pieces, home, c["angles"], hm)
            c["features"]["hand_score"] = c["score"]
            for kind in ("towel", "shirt", "pants"):  # garment type (from its shape on a real robot)
                c["features"][f"is_{kind}"] = float(name == kind)
        if self.on_decision:
            self.on_decision(name, v, home, cands, hm)
        pick = 0
        if prefer is not None:
            pass
        elif self.FORCE_PICK is not None:
            pick = min(self.FORCE_PICK, len(cands) - 1)
        elif self.SPREAD_STRATEGY == "edge-net":
            self.edge_net = self.edge_net or EdgeNet.load()
            if self.edge_net is not None and hm is not None:
                pieces = v.piece_outlines or [v.outline]
                ex = hm.excess()
                preds = [self.edge_net.predict(edge_patch(c["grabs"][0], c["grabs"][1], c["n"], pieces, hm.lo, hm.res, ex),
                                               edge_scalars(c["features"])) for c in cands]
                pick = int(np.argmax(preds))
                entry["predicted"] = round(preds[pick], 4)
        elif self.SPREAD_STRATEGY in ("edge-learned", "edge-probe"):
            self.scorer = self.scorer or EdgeScorer.load()
            if self.scorer is not None:
                preds = [self.scorer.predict(c["features"]) for c in cands]
                pick = int(np.argmax(preds))
                entry["predicted"] = round(preds[pick], 4)
        elif self.SPREAD_STRATEGY == "edge-explore" and self.rng.random() < self.EXPLORE:
            pick = int(self.rng.integers(min(len(cands), 12)))
        entry.update(pick=pick, features=cands[pick]["features"], surveyed=hm is not None)
        return cands[pick], entry

    def grasp_edge(self, name: str, cand: dict) -> Task:
        """Grab both ends of the edge, lift it, pull it straight. (robots, pulled, taut) or None."""
        grabs, stages = cand["grabs"], cand["stages"]
        robots = self.robots[:2]
        if sum(np.linalg.norm(self.pose(r).xy - s.xy) for r, s in zip(robots[::-1], stages)) < sum(
            np.linalg.norm(self.pose(r).xy - s.xy) for r, s in zip(robots, stages)
        ):
            robots = robots[::-1]
        self.keypoints = {"edge 1": grabs[0], "edge 2": grabs[1]}
        self.fold_line = (grabs[0], grabs[1])
        yield from self.drive_all(list(zip(robots, stages)))
        ok = yield from parallel(*(self.pick(r, g, inset=0.0, touch=True, refine="corner", detector=self.detectors[name])
                                   for r, g in zip(robots, grabs)))
        if not all(ok):
            self.log(f"{name}: edge grasp failed {ok}")
            yield from parallel(*(self.release_and_back_off(r, back=0.1) for r in robots))
            self.fold_line, self.keypoints = None, {}
            return None
        yield from parallel(*(self.move_arm(r, r.tip[0], self.EDGE_LIFT, speed=0.2) for r in robots))
        # straighten the edge: one robot pulls along it, away from the other
        u = self.pose(robots[1]).xy - self.pose(robots[0]).xy
        u /= max(np.linalg.norm(u), 1e-6)
        pulled, taut = yield from self.pull_taut(name, robots[1], robots[0], u, self.EDGE_STRAIGHTEN)
        return robots, pulled, taut

    def probe_edge(self, name: str, before: ClothObservation, cand: dict, robots, pulled: float, taut: bool) -> Task:
        """Look at the garment while the edge is held up: the fabric's pull on
        each gripper and the ceiling camera's view (see probe_features)."""
        yield from self.wait(0.5)  # let it settle
        forces = []
        for _ in range(5):
            forces.append(np.stack([np.asarray(r.driver.gripper_force(), float) for r in robots]))
            yield
        views = yield from self.observe_items()
        tips = [self.pose(r).xy + self.pose(r).heading * r.tip[0] for r in robots]
        return probe_features(before, views.get(name), cand["grabs"], cand["n"], tips, np.mean(forces, axis=0), pulled, taut)

    def lay_down_edge(self, robots) -> Task:
        """Put a tested edge back down gently and step away."""
        yield from parallel(*(self.move_arm(r, r.tip[0], self.PLACE_Z, speed=0.1) for r in robots))
        yield from parallel(*(self.release_and_back_off(r, back=0.1) for r in robots))
        self.fold_line, self.keypoints = None, {}

    def drag_edge(self, robots, n: np.ndarray, dist: float | None = None) -> Task:
        """Unroll: both back away from the bulk together, drawing the fabric out flat."""
        for r in robots:
            r.status = "unrolling"
        p0 = [self.pose(r).xy.copy() for r in robots]
        yaws = [self.pose(r).yaw for r in robots]
        want = self.EDGE_DRAG if dist is None else dist
        dist = min(want, *[max((dd for dd in np.linspace(0, want, 15)
                                           if self.in_bounds(p - n * dd, 0.05)), default=0.0) for p in p0])
        T = max(3.0, dist / 0.08)
        steps = int(T / CTRL_DT)
        for k in range(1, steps + 1):
            s, ds = min_jerk(k / steps)
            for r, p, yaw in zip(robots, p0, yaws):
                target = p - n * dist * s
                vel = -n * dist * ds / T + (target - self.pose(r).xy) * self.KP_POS
                self._send_world_velocity(r, vel, float(np.clip(self.KP_YAW * wrap(yaw - self.pose(r).yaw), -1, 1)))
                self.set_tip(r, r.tip[0], self.EDGE_LIFT + (self.PLACE_Z - self.EDGE_LIFT) * max(0.0, (s - 0.7) / 0.3))
            yield
        for r in robots:
            self.stop(r)
        yield from parallel(*(self.release_and_back_off(r, back=0.08) for r in robots))
        self.fold_line, self.keypoints = None, {}

    def edge_spread_once(self, name: str) -> Task:
        """One spread by an edge. With edge-probe and a probe model, up to
        PROBE_MAX edges are tested first (grab, lift, pull straight, look):
        the first that looks good enough is used; otherwise the best tested one
        is grabbed again and used."""
        v = self.focus(name)
        home = self.spots[self.spot_of[name]] if name in self.spot_of else self.work_centre
        probing = self.SPREAD_STRATEGY == "edge-probe"
        if probing:
            self.probe_scorer = self.probe_scorer or EdgeScorer.load(PROBE_MODEL_PATH)
            probing = self.probe_scorer is not None
        chosen = self.probe_scorer.info.get("chosen", {}) if probing else {}
        K = self.PROBE_MAX if self.PROBE_MAX is not None else int(chosen.get("K", 3))
        commit = self.PROBE_COMMIT if self.PROBE_COMMIT is not None else float(chosen.get("commit", 0.0))
        tried, best = [], None  # best: (predicted, grabs)
        for k in range(K if probing else 1):
            cand, entry = yield from self.choose_edge(name, v, home, exclude=tried)
            if cand is None:
                break
            got = yield from self.grasp_edge(name, cand)
            if got is None:
                return False
            robots, pulled, taut = got
            entry["probe"] = yield from self.probe_edge(name, v, cand, robots, pulled, taut)
            if not probing:
                yield from self.drag_edge(robots, cand["n"])
                return True
            pred = self.probe_scorer.predict({**cand["features"], **entry["probe"]})
            entry.update(probe_predicted=round(pred, 4), probe_rank=k)
            self.log(f"{name}: tested edge {k + 1}: predicted {pred:+.3f}")
            if pred >= commit or (k == K - 1 and (best is None or pred >= best[0])):
                yield from self.drag_edge(robots, cand["n"])
                return True
            if best is None or pred > best[0]:
                best = (pred, cand["grabs"])
            entry["rejected"] = True
            tried.append(cand["grabs"])
            yield from self.lay_down_edge(robots)
            yield from self.observe_items()
            if name not in self.views:
                return False
            v = self.focus(name)
        if best is None:
            if not tried:
                self.log(f"{name}: no edge to spread by")
            return False
        # none was good enough: go back to the best one tested
        cand, entry = yield from self.choose_edge(name, v, home, prefer=best[1])
        if cand is None:
            return False
        entry["probe_return"] = True
        got = yield from self.grasp_edge(name, cand)
        if got is None:
            return False
        yield from self.drag_edge(got[0], cand["n"])
        return True

    def flatten(self, name: str) -> Task:
        views = yield from self.observe_items()
        best = views[name].area
        self.history[name].append(best)
        misses = stale = 0
        for i in range(self.MAX_SPREADS + 2):
            self.phase = f"{name}: spreading it flat ({i + 1})"
            edge = self.SPREAD_STRATEGY.startswith("edge")
            ok = yield from (self.edge_spread_once(name) if edge else self.spread_once(name))
            views = yield from self.observe_items()
            if self.on_spread:
                self.on_spread(name)
            area = views[name].area if name in views else 0.0
            self.history[name].append(area)
            self.log(f"{name}: visible area {best:.3f} -> {area:.3f} m^2")
            if not ok:  # missed a grasp or no room: look again and retry, a couple of times
                misses += 1
                if misses > 2:
                    break
                continue
            if area < best * 1.05:
                stale += 1
            else:
                best, stale = area, 0
            if stale >= self.NO_GAIN_PATIENCE or i + 1 - misses >= self.MAX_SPREADS:
                break
        if self.FIX_FOLDS:
            yield from self.fix_folds(name)

    # -------------------------------------------------- what's still folded
    def fix_folds(self, name: str) -> Task:
        """Compare the garment with its flat shape and fix the parts still folded
        (see garment_check.py), the biggest first.

        From above the robot can't be sure whether a flap lies on top or is tucked
        under, so it takes a close look and asks the fold classifier, then tries
        the move for the likelier case (rod sweep / pulling the garment off the
        flap), and the other one if that didn't lay it out. A move that works is
        repeated on that part; one that can't start (no room, out of reach) hands
        over to the next straight away. No undo: after FIX_STOP_WORSE moves in a
        row that made it look worse, it stops."""
        tried: dict[str, list[tuple[str, float | None]]] = {}  # garment part -> [(move, estimated gain)]
        last, worse, pending = None, 0, None  # pending: (part, move) waiting for its gain
        for attempt in range(self.FIX_MAX):
            views = yield from self.observe_items()
            if name not in views:
                return
            v = self.focus(name)
            self.phase = f"{name}: checking against its flat shape"
            chk = self.fold_oracle(name) if self.fold_oracle else garment_check.check(name, v.piece_outlines or [v.outline])
            self.garment_check = chk
            self.checks.append((name, chk))
            self.log(chk.summary())
            if pending is not None:
                gain = chk.coverage - last
                tried[pending[0]][-1] = (pending[1], gain)
                worse = worse + 1 if gain < -0.01 else 0
                pending = None
            last = chk.coverage
            if chk.coverage >= self.FIX_DONE:
                return
            if worse >= self.FIX_STOP_WORSE:
                self.log(f"{name}: the last {worse} moves made it worse - leaving it")
                return
            if chk.fit < self.FIX_MIN_FIT:
                self.log(f"{name}: doesn't match its flat shape well enough ({chk.fit:.0%} inside) to say what's folded")
                return
            todo = [m for m in chk.missing if m.area >= self.FIX_MIN_AREA and self._fix_moves_left(tried.get(m.part, []))]
            if not todo:
                return
            m = todo[0]
            hm = yield from self.survey(name, v)
            v = self.focus(name)
            seen_back, _ = self.doubled_extent(v, m, hm, 0.4)
            back = max(seen_back, min(m.depth, 0.3))
            known = m.on_top is not None  # the oracle knows the side: no need to look
            close = (yield from self.look_at_fold(name, m, back)) if self.FOLD_LOOK and not known else None
            feats = fold_features(v, m, close, back) if close is not None else {}
            p_top = float(m.on_top) if known else \
                self.fold_classifier(feats) if self.fold_classifier is not None and feats else None
            if self.on_fix_decision:
                self.on_fix_decision(name, v, m, hm, chk, close, feats)
            history = tried.setdefault(m.part, [])
            for move in self._fix_moves_left(history, p_top):
                area0 = v.area
                entry = {"strategy": "fix", "mode": move, "part": m.part, "est_coverage": round(chk.coverage, 3),
                         "fit": round(chk.fit, 3), "missing_m2": round(m.area, 4), "depth": round(m.depth, 3),
                         "attempt": attempt + 1, "p_on_top": None if p_top is None else round(float(p_top), 3)}
                if move == "tuck":
                    done = yield from self.tuck_pull(name, v, m, hm, entry)
                elif move in self.LAB_MOVES:
                    done = yield from getattr(self, self.LAB_MOVES[move])(name, v, m, hm, entry)
                else:
                    done = yield from self.rod_sweep(name, v, m, hm, move.split("-")[1], entry)
                entry["done"] = bool(done)
                self.spread_log.append(entry)
                history.append((move, None))
                views = yield from self.observe_items()
                if self.on_spread:
                    self.on_spread(name)
                area = views[name].area if name in views else 0.0
                self.history[name].append(area)
                self.log(f"{name}: {move} on the {m.part}" + ("" if done else " couldn't start") +
                         f": visible area {area0:.3f} -> {area:.3f} m^2")
                if done:
                    pending = (m.part, move)
                    break
                history[-1] = (move, 0.0)  # couldn't start: don't try it here again, go on to the next move

    # fix moves for one fold, by the likelier case: rod sweep over the lower layer for a flap
    # on top, pulling the garment off the flap for a tucked one (each the other's fallback)
    FIX_MOVES = ("rod-over", "tuck")
    FIX_MOVES_TUCKED = ("tuck", "rod-under")
    FIX_REPEAT_GAIN = 0.03  # a move that raised the estimated coverage this much is tried again
    FIX_REPEAT_MAX = 3

    def fix_order(self, p_top: float | None) -> tuple:
        """Moves for one fold, by the classifier's belief that the flap lies on top."""
        if p_top is None:
            return self.FIX_MOVES
        return self.FIX_MOVES if p_top >= 0.5 else self.FIX_MOVES_TUCKED

    def _fix_moves_left(self, history: list, p_top: float | None = None) -> list[str]:
        """Moves still worth trying on a part: the last one again if it worked, else untried ones."""
        if history and history[-1][1] is not None and history[-1][1] >= self.FIX_REPEAT_GAIN \
                and sum(1 for mv, _ in history if mv == history[-1][0]) < self.FIX_REPEAT_MAX:
            return [history[-1][0]]
        done = {mv for mv, _ in history}
        order = self.fix_order(p_top) if p_top is not None or not history else self._order_used(history)
        return [mv for mv in order if mv not in done]

    def _order_used(self, history: list) -> tuple:
        """The order this part was being fixed in (its first move tells which)."""
        return self.FIX_MOVES_TUCKED if history[0][0] in self.FIX_MOVES_TUCKED[:1] else self.FIX_MOVES

    FOLD_LOOK = True  # take a close look at each fold before fixing it (for the fold classifier)
    FOLD_LOOK_R, FOLD_LOOK_Z = 0.24, 0.18  # robot stands this far from the spot; fingertip height (camera ~0.3 m up)
    FOLD_LOOK_PAST = 0.08  # fingertip this far beyond the spot

    def look_at_fold(self, name: str, m, back: float) -> Task:
        """A close look at a fold: one robot holds its wrist camera ~30 cm above the
        doubled part, from the empty side of the fold, and makes a fine (4 mm)
        height map of it from two depth images. None if it can't get there."""
        u, c = m.direction, m.crease
        p = c - u * (0.55 * back)
        stand = None
        for da in np.radians([0, 30, -30, 60, -60, 90, -90]):
            ca, sa = math.cos(da), math.sin(da)
            w = np.array([ca * u[0] - sa * u[1], sa * u[0] + ca * u[1]])
            q = p + w * self.FOLD_LOOK_R
            if self.in_bounds(q, 0.05):
                stand = (q, w)
                break
        if stand is None:
            return None
        rs = min(self.robots[:2], key=lambda r: np.linalg.norm(self.pose(r).xy - stand[0]))
        if not hasattr(rs.driver, "wrist_depth"):
            return None
        self.phase = f"{name}: a close look at the {m.part} fold"
        yield from self.drive_all([(rs, Pose2D(float(stand[0][0]), float(stand[0][1]), math.atan2(-stand[1][1], -stand[1][0])))])
        # the camera sits behind the finger: reach past the spot so the finger doesn't hide it
        r = float(np.linalg.norm(p - self.pose(rs).xy)) + self.FOLD_LOOK_PAST
        r = r if self.can_reach(r) else self.FOLD_LOOK_R + self.FOLD_LOOK_PAST
        try:
            yield from self.move_arm(rs, r, self.FOLD_LOOK_Z, speed=0.2)
        except Unreachable:
            return None
        yield from self.wait(1.0)
        hm = HeightMap(p - 0.32, p + 0.32, res=0.004)
        for _ in range(2):
            depth, K, T_rc = rs.driver.wrist_depth()
            img, _, _ = rs.driver.wrist_camera()
            hm.add(depth, K, self._cam_world(rs, T_rc), self.detectors[name].mask(img), step=1)
            yield from self.wait(0.3)
        yield from self.move_arm(rs, *self.HOME_TIP)
        self.fold_looks.append((name, hm))
        return hm

    TUCK_MIN_BEHIND = 0.05  # the edge grabbed must be at least this far behind the flap's hidden edge
    TUCK_MIN_ALIGN = 0.7  # ... and face the fold within ~45 degrees
    TUCK_MAX_FLAP = 0.25  # longest flap assumed (pull = twice that + 5 cm)

    def tuck_pull(self, name: str, v: ClothObservation, m, hm, entry: dict) -> Task:
        """Unfold a flap tucked underneath by pulling the garment off it.

        Both robots take the edge on the far side of the garment (away from the
        fold) and draw the garment away by twice the flap's length: the top layer
        slides over the flap, which floor friction holds in place, so the fold
        rolls back to the flap's end and is gone. The garment ends up flat, moved
        over."""
        u, c = m.direction, m.crease
        seen_back, seen = self.doubled_extent(v, m, hm, self.TUCK_MAX_FLAP)
        back = min(max(seen_back, m.depth), self.TUCK_MAX_FLAP)
        entry.update(back=round(back, 3), seen_back=round(seen_back, 3), doubled_seen=seen)
        home = self.spots[self.spot_of[name]] if name in self.spot_of else self.work_centre
        best = None
        for cand in self.edge_candidates(v, home):
            g = np.asarray(cand["grabs"])
            behind = float(np.min((c - g) @ u))  # how far behind the fold line, along -u
            align = float(cand["n"] @ u)  # n points from the edge into the garment: want it toward the fold
            if align < self.TUCK_MIN_ALIGN or behind < back + self.TUCK_MIN_BEHIND:
                continue
            score = align + 0.5 * behind
            if best is None or score > best[0]:
                best = (score, cand)
        if best is None:
            self.log(f"{name}: no edge behind the {m.part} fold to pull the garment off it by")
            return False
        cand = best[1]
        entry.update(align=round(float(cand["n"] @ u), 3))
        self.phase = f"{name}: pulling it off the tucked {m.part}"
        got = yield from self.grasp_edge(name, cand)
        if got is None:
            return False
        robots, _, _ = got
        dist = 2 * back + 0.05
        entry["pull"] = round(dist, 3)
        yield from self.drag_edge(robots, cand["n"], dist)
        return True

    # ---------------------------------------------- moves that need the oracle's full picture
    # The move lab (scripts/move_lab.py) looks for moves that work when recognition is
    # perfect: these take where every point of the garment is and where it belongs
    # (MissingPart.hints, from eval/oracle.py). Recognition comes later.
    LAB_MOVES = {"peel": "peel", "peel1": "peel_one", "tuck-any": "tuck_any", "place": "place_move"}
    LAB_OVERSHOOT = 0.03  # lay carried points this much past where they belong: the edge hanging below lays out flat
    LAB_SEP = 0.2  # two grab points at least this far apart, else one robot does it
    LAB_PINCH = 0.004  # pinch depth: the top layer alone (a fold's two layers lie ~8 mm apart in the sim)

    @staticmethod
    def _spread_pair(idx: np.ndarray, xy: np.ndarray, along: np.ndarray, sep: float) -> list[int]:
        """Of the points idx, the two farthest apart along `along`; [] if closer than sep."""
        a = xy[idx] @ along
        i, j = int(idx[int(np.argmin(a))]), int(idx[int(np.argmax(a))])
        return [i, j] if np.linalg.norm(xy[i] - xy[j]) >= sep else []

    def place_points(self, name: str, grabs: np.ndarray, places: np.ndarray, label: str) -> Task:
        """The fold primitive, for any points: pinch each (top layer only), carry it
        over in an arc and lay it at its place. One robot per point."""
        try:
            plan = self.plan_fold(list(grabs), list(places))
        except FoldFailed as e:
            self.log(f"{name}: {label}: {e}")
            return False
        self.phase = f"{name}: {label}"
        self.keypoints = {f"grab {k + 1}": g for k, g in enumerate(grabs)} | {f"place {k + 1}": p for k, p in enumerate(places)}
        yield from self.drive_all([(a.robot, a.stage) for a in plan])
        ok = yield from parallel(*(self.pick(a.robot, a.grab, inset=0.0, touch=True, refine=None, detector=self.detectors[name],
                                             depth=self.LAB_PINCH)
                                   for a in plan))
        if not all(ok):
            self.log(f"{name}: {label}: grasp failed {ok}")
            yield from parallel(*(self.release_and_back_off(a.robot, back=0.1) for a in plan))
            self.keypoints = {}
            return False
        yield from self.carry(plan)
        yield from parallel(*(self.move_arm(a.robot, a.robot.tip[0], self.PLACE_Z, speed=0.1) for a in plan))
        yield from parallel(*(self.release_and_back_off(a.robot) for a in plan))
        self.keypoints = {}
        return True

    def _carry_points(self, name: str, m, ok: np.ndarray, goal: np.ndarray, entry: dict, label: str, robots: int) -> Task:
        """Carry the most misplaced fabric among the points `ok` to where it belongs:
        two spots far apart along the crease, or the single worst one. A spot is
        the middle of a mesh triangle of the top layer lying flat, so the fingertip
        comes down on that layer (beside a curled-up edge it finds the one below)."""
        h = m.hints
        xy, tris = h["xy"], h["tris"]
        cand = ok[tris].all(axis=1)
        if (cand & h["tri_flat"]).any():
            cand &= h["tri_flat"]
        cxy, cgoal = xy[tris].mean(axis=1), goal[tris].mean(axis=1)
        disp = np.linalg.norm(cgoal - cxy, axis=1)
        if not cand.any() or disp[cand].max() < 0.03:
            self.log(f"{name}: {label}: nothing to carry")
            return False
        idx = np.flatnonzero(cand & (disp >= 0.6 * disp[cand].max()))
        along = np.array([-m.direction[1], m.direction[0]])
        pts = self._spread_pair(idx, cxy, along, self.LAB_SEP) if robots >= 2 else []
        if not pts:
            pts = [int(idx[int(np.argmax(disp[idx]))])]

        def targets(k):
            g, pl = cxy[k], cgoal[k]
            d = pl - g
            return g, pl + d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9) * self.LAB_OVERSHOOT

        grabs, places = targets(pts)
        entry.update(points=len(pts), carry=round(float(disp[pts].mean()), 3),
                     grabs=np.round(grabs, 3).tolist(), places=np.round(places, 3).tolist())
        done = yield from self.place_points(name, grabs, places, label)
        if not done and len(pts) == 2:  # no room for two robots: the worse spot alone
            k = [pts[int(np.argmax(disp[pts]))]]
            grabs, places = targets(k)
            entry.update(points=1, carry=round(float(disp[k[0]]), 3), grabs=np.round(grabs, 3).tolist(),
                         places=np.round(places, 3).tolist())
            done = yield from self.place_points(name, grabs, places, label)
        return done

    def peel(self, name: str, v: ClothObservation, m, hm, entry: dict, robots: int = 2) -> Task:
        """Unfold a flap lying on top the way it was folded, backwards: pinch the
        flap's far points (top layer) and lay them back where they belong, across
        the crease. Any flap size: it is the fold primitive run in reverse."""
        if m.hints is None:
            self.log(f"{name}: peel needs the oracle's picture")
            return False
        h = m.hints
        region = h.get("moved", h["flap"])  # the flap and what's out of place with it
        return (yield from self._carry_points(name, m, region & h["top"], h["goal"], entry, f"peeling the {m.part} back", robots))

    def peel_one(self, name: str, v: ClothObservation, m, hm, entry: dict) -> Task:
        return (yield from self.peel(name, v, m, hm, entry, robots=1))

    def place_move(self, name: str, v: ClothObservation, m, hm, entry: dict) -> Task:
        """Put the most misplaced fabric on top where it belongs in the flat garment
        (fitted to the whole body), fold or not."""
        if m.hints is None:
            return False
        h = m.hints
        return (yield from self._carry_points(name, m, h["top"], h["goal_all"], entry, "putting it where it belongs", 2))

    def tuck_any(self, name: str, v: ClothObservation, m, hm, entry: dict) -> Task:
        """The tuck pull without needing a straight edge: pinch the body (top layer)
        far behind the tucked flap, at any two points, and draw the garment off the
        flap by twice its length."""
        if m.hints is None:
            return False
        h = m.hints
        u, c = m.direction, m.crease
        back = min(m.depth, self.TUCK_MAX_FLAP)
        tris = h["tris"]
        cxy = h["xy"][tris].mean(axis=1)  # spots: middles of top-layer triangles lying flat (see _carry_points)
        behind = (c - cxy) @ u
        ok = (h["body"] & h["top"])[tris].all(axis=1) & (behind >= back + self.TUCK_MIN_BEHIND)
        if (ok & h["tri_flat"]).any():
            ok &= h["tri_flat"]
        if not ok.any():
            self.log(f"{name}: no body fabric far enough behind the tucked {m.part} to pull by")
            return False
        idx = np.flatnonzero(ok & (behind >= behind[ok].max() - 0.12))  # the far end of the body
        along = np.array([-u[1], u[0]])
        pts = self._spread_pair(idx, cxy, along, self.LAB_SEP)
        grabs = cxy[pts] if pts else None
        stages = self.stage_pair(grabs[0], grabs[1], u) if pts else None
        robots = self.robots[:2]
        if stages is not None and not all(self.in_bounds(st.xy, 0.05) for st in stages):
            stages = None
        if stages is None:  # one robot, at the farthest point
            k = int(idx[int(np.argmax(behind[idx]))])
            grabs = cxy[[k]]
            st = grabs[0] - u * self.REACH
            stages = [Pose2D(st[0], st[1], math.atan2(u[1], u[0]))]
            robots = [min(robots, key=lambda r: np.linalg.norm(self.pose(r).xy - st))]
        elif sum(np.linalg.norm(self.pose(r).xy - st.xy) for r, st in zip(robots[::-1], stages)) < \
                sum(np.linalg.norm(self.pose(r).xy - st.xy) for r, st in zip(robots, stages)):
            robots = robots[::-1]
        dist = 2 * back + 0.05
        entry.update(back=round(back, 3), points=len(grabs), pull=round(dist, 3), grabs=np.round(grabs, 3).tolist())
        self.phase = f"{name}: pulling it off the tucked {m.part} (any grip)"
        self.keypoints = {f"grab {k + 1}": g for k, g in enumerate(grabs)}
        yield from self.drive_all(list(zip(robots, stages)))
        ok = yield from parallel(*(self.pick(r, g, inset=0.0, touch=True, refine=None, detector=self.detectors[name],
                                             depth=self.LAB_PINCH)
                                   for r, g in zip(robots, grabs)))
        if not all(ok):
            self.log(f"{name}: grasp failed {ok}")
            yield from parallel(*(self.release_and_back_off(r, back=0.1) for r in robots))
            self.keypoints = {}
            return False
        yield from parallel(*(self.move_arm(r, r.tip[0], self.EDGE_LIFT, speed=0.2) for r in robots))
        yield from self.drag_edge(robots, u, dist)
        self.keypoints = {}
        return True

    # rod bottom above the floor, in fabric layers: "over" slides on the lower layer, under a
    # flap folded on top; "under" slides along the floor, under a flap tucked beneath
    ROD_LEVELS = {"over": 1.2, "under": 0.5}  # "over": 1.6 mm clear of the lower layer, still meets the flap's edge
    ROD_THICK = ROD_SIZE[2]
    LAYER = 0.008  # one layer of fabric (the wrist height map's step at a fold)
    ROD_SPEED = 0.05
    TOOL_TIME = 4.0  # taking the rod from / returning it to its clip

    ROD_REACH = (0.26, 0.44)  # fingertip reach range with the rod held level, at floor height and hovering

    def rod_reach(self, r: float, z: float) -> bool:
        """Can the arm hold the rod level at reach r, both at height z and hovering above?"""
        try:
            for zz in (z, self.HOVER_Z):
                for rr in (r - 0.005, r + 0.005):  # with a margin on both sides: the reach has an inner limit too
                    arm_ik(self.g, rr, zz, HAND_DOWN + ROD_GRIP_TILT)
            return True
        except Unreachable:
            return False

    def doubled_extent(self, v: ClothObservation, m, hm, limit: float) -> tuple[float, bool]:
        """How far back from the fold line (against m.direction) the fabric stays
        doubled, from the wrist height map; (distance, seen in the map)."""
        poly = v.outline.astype(np.float32).reshape(-1, 1, 2)
        inside = lambda p: cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), True)  # + inside, metres
        far = max(0.04, min(m.depth, limit))
        s = np.arange(0.03, far + 1e-9, 0.01)
        line = m.crease[None] - np.outer(s, m.direction)
        ex = hm.sample(line) if hm is not None else np.full(len(s), np.nan)
        thick = np.isfinite(ex) & (ex > 0.005) & np.array([inside(p) > 0.01 for p in line])
        if thick.any():
            return float(s[int(np.max(np.nonzero(thick)[0]))]), True
        return float(min(m.depth, far)), False

    def rod_sweep(self, name: str, v: ClothObservation, m, hm, level: str, entry: dict) -> Task:
        """Lay a fold out flat with the rod.

        The robot stands on the empty side of the fold, facing the garment, the rod
        held crosswise. It puts the rod down just past where the doubled fabric
        ends (its free edge), at the height of the layer to slide under, and
        backs away slowly: the rod catches the folded layer's edge and carries it
        back over the fold line, to where it belongs."""
        u, c = m.direction, m.crease
        rod_z = self.ROD_LEVELS[level] * self.LAYER + self.ROD_THICK / 2
        lead = 0.02  # put the rod down this far past the free edge
        clear = self.g.base_half_length + 0.01  # base front stays 1 cm beyond the fold line
        max_back = max((b for b in np.arange(0.03, 0.4, 0.01) if self.rod_reach(b + lead + clear, rod_z)), default=0.0)
        seen_back, seen = self.doubled_extent(v, m, hm, max_back + 0.1)
        # a flap reaches as far back as the part it should cover reaches forward; the height map
        # can miss the far end (thin, flattened), so start at least there - for a flap on top,
        # sliding over the single layer before meeting its edge does no harm
        back = max(seen_back, min(m.depth, max_back))
        entry.update(back=round(back, 3), seen_back=round(seen_back, 3), doubled_seen=seen)
        if seen_back > max_back + 0.005:
            self.log(f"{name}: the free edge of the {m.part} fold is out of the rod's reach ({seen_back:.2f} m behind the fold)")
            return False
        start = c - u * (back + lead)
        stand = back + lead + clear
        length = back + lead + max(back, min(m.depth, 0.35)) + 0.05  # to a little past where the flap's edge belongs
        p0 = start + u * stand
        room = max((d for d in np.linspace(0, length, 15) if self.in_bounds(p0 + u * d, 0.05)), default=-1.0)
        if room < length * 0.6:
            self.log(f"{name}: no room to sweep the {m.part} fold")
            return False
        rs = min(self.robots[:2], key=lambda r: np.linalg.norm(self.pose(r).xy - p0))
        self.phase = f"{name}: smoothing the {m.part} with the rod ({level} the lower layer)"
        self.fold_line = (start, start + u * length)
        self.keypoints = {"rod": start}
        yield from self.drive_all([(rs, Pose2D(float(p0[0]), float(p0[1]), math.atan2(-u[1], -u[0])))])
        try:
            rs.driver.hold_tool("rod")
        except NotImplementedError:
            self.log("this robot has no rod")
            self.fold_line, self.keypoints = None, {}
            return False
        rs.status = "taking the rod"
        yield from self.wait(self.TOOL_TIME)
        # reach out over the start (the base drove only roughly there), then lower slowly
        r = float(np.linalg.norm(start - self.pose(rs).xy))
        if not self.rod_reach(r, rod_z):
            r = float(np.clip(r, self.ROD_REACH[0], self.ROD_REACH[1]))
        rs.status = "rod sweep"
        try:
            yield from self.move_arm(rs, rs.tip[0], self.HOVER_Z, speed=0.15)
            yield from self.move_arm(rs, r, self.HOVER_Z, speed=0.15, tilt=ROD_GRIP_TILT)
            yield from self.move_arm(rs, r, rod_z, speed=0.02, tilt=ROD_GRIP_TILT)
        except Unreachable as e:  # can't hold the rod level there: put it back, the move didn't start
            self.log(f"{name}: can't hold the rod there ({e})")
            yield from self.move_arm(rs, *self.HOME_TIP)
            rs.driver.hold_tool(None)
            yield from self.wait(self.TOOL_TIME)
            rs.status = "idle"
            self.fold_line, self.keypoints = None, {}
            return False
        dist = min(room, length)
        q0, yaw = self.pose(rs).xy.copy(), self.pose(rs).yaw
        T = max(3.0, dist / self.ROD_SPEED)
        steps = int(T / CTRL_DT)
        for k in range(1, steps + 1):
            sk, ds = min_jerk(k / steps)
            vel = u * dist * ds / T + (q0 + u * dist * sk - self.pose(rs).xy) * self.KP_POS
            self._send_world_velocity(rs, vel, float(np.clip(self.KP_YAW * wrap(yaw - self.pose(rs).yaw), -1, 1)))
            yield
        self.stop(rs)
        yield from self.move_arm(rs, rs.tip[0], self.HOVER_Z, speed=0.05, tilt=ROD_GRIP_TILT)  # lift straight up, slowly
        yield from self.move_arm(rs, *self.HOME_TIP)
        rs.driver.hold_tool(None)
        rs.status = "putting the rod back"
        yield from self.wait(self.TOOL_TIME)
        rs.status = "idle"
        entry.update(swept=round(dist, 3), level=level)
        self.fold_line, self.keypoints = None, {}
        return True

    # -------------------------------------------------------------- top level
    def unpile(self) -> Task:
        yield from self._start()
        views = yield from self.observe_items()
        self.log("pile: visible fabric " + ", ".join(f"{n} {v.area:.3f} m^2 ({v.pieces} piece(s))" for n, v in views.items()))
        remaining = [n for n in self.detectors]
        free = list(range(len(self.spots)))
        while remaining:
            views = yield from self.observe_items()
            seen = [n for n in remaining if n in views]
            if not seen:
                raise FoldFailed(f"can't see {remaining}")
            name = max(seen, key=lambda n: views[n].area)  # most visible = probably on top
            self.history[name] = []
            spot_i = min(free, key=lambda i: np.linalg.norm(self.spots[i] - views[name].centre))
            free.remove(spot_i)
            self.spot_of[name] = spot_i
            spot = self.spots[spot_i]
            for attempt in range(3):
                self.phase = f"{name}: pulling it out of the pile"
                yield from self.drag_to_spot(name, spot)
                views = yield from self.observe_items()
                if self.isolated(name):
                    break
                self.log(f"{name}: still touching another item (attempt {attempt + 1})")
            yield from self.flatten(name)
            remaining.remove(name)
        self.phase = "done"
        self.cloth, self.others = None, []
        return (yield from self.observe_items())
