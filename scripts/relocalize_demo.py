#!/usr/bin/env python
"""Can a robot find itself with its own front camera when the ceiling camera
loses it?

1. map:    each robot turns once on the spot; the director maps the wall
           markers its front camera sees (the director is never told where
           they are).
2. blind:  robot r0's marker is blacked out in the ceiling camera's image (as
           if hidden under lifted cloth) and r0 drives to three goals using its
           front camera alone.
3. kidnap: r0, still unseen from above, is picked up and put down elsewhere.

    python scripts/relocalize_demo.py --out output/relocalize

Writes summary.json and pictures (front view with the markers it used; the
ceiling view with the blacked-out robot).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from laundrybot.director import CTRL_DT, Director, FoldFailed  # noqa: E402
from laundrybot.perception import Pose2D, detect_markers, marker_corners_local, marker_corners_world  # noqa: E402
from laundrybot.sim.scene import wall_landmarks  # noqa: E402
from laundrybot.sim.world import SimCamera, SimWorld  # noqa: E402
from run_fold_demo import make_scene  # noqa: E402


def wall_corners(x, y, z, yaw, size):
    right, up = np.array([-math.sin(yaw), math.cos(yaw), 0.0]), np.array([0.0, 0.0, 1.0])
    L = marker_corners_local(size)
    return np.array([x, y, z]) + L[:, :1] * right + L[:, 1:] * up


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "relocalize")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    spec = make_scene(args.seed, "towel", fast=True)
    world = SimWorld(spec, seed=args.seed)
    camera = SimCamera(world)
    d = Director(camera.K, spec.floor_markers, world.robots, spec.geometry)
    r0, r1 = d.robots
    sim0 = world.robots[0]
    g = spec.geometry
    blind = {"on": False}

    def capture():
        img = camera.capture()
        if blind["on"] and d.cam.calibrated:  # black out r0's marker (and mast top) in the ceiling view
            p = sim0.true_pose()
            c = p.xy + g.marker_offset_x * p.heading
            quad = marker_corners_world(c[0], c[1], g.marker_size * 1.8, p.yaw, g.marker_z)
            img = img.copy()
            cv2.fillPoly(img, [d.cam.world_to_pixel(quad).astype(np.int32)], (40, 40, 40))
        return img

    log: dict = {"blind_errors": [], "goals": [], "kidnap": None, "trace": []}

    def err(rs, sim):
        est, tp = d.pose(rs), sim.true_pose()
        return math.hypot(est.x - tp.x, est.y - tp.y), abs(math.degrees(math.remainder(est.yaw - tp.yaw, 2 * math.pi)))

    def task():
        yield from d._start()
        d.phase = "mapping wall markers"
        # each robot looks around (one turn on the spot) at two places, tracked
        # from above; in normal work the map keeps growing the same way
        for spots in ([None, None], [Pose2D(-0.9, 0.6, 0.0), Pose2D(0.9, 0.6, math.pi)]):
            if spots[0] is not None:
                from laundrybot.director import parallel
                yield from parallel(*(d.drive_to(rs, p) for rs, p in zip(d.robots, spots)))
            for rs in d.robots:
                rs.driver.set_base_velocity(0.0, 0.0, 0.6)
            yield from d.wait(2 * math.pi / 0.6 + 0.5)
            for rs in d.robots:
                d.stop(rs)
            yield from d.wait(0.5)
        d.log(f"mapped wall markers: {sorted(set(d.landmarks.corners()) - set(d.landmarks.known))}")

        d.phase = "r0 hidden from the ceiling camera"
        blind["on"] = True
        goals = [Pose2D(-1.3, 0.4, 0.0), Pose2D(-0.5, -1.0, -math.pi / 2), Pose2D(-1.2, -0.5, math.pi / 2)]
        for goal in goals:
            note = None
            try:
                yield from d.drive_to(r0, goal)
            except FoldFailed as e:
                note = str(e)
            yield from d.wait(0.5)
            tp = sim0.true_pose()
            log["goals"].append({"goal": [goal.x, goal.y, round(math.degrees(goal.yaw))],
                                 "true_error_mm": round(1000 * math.hypot(tp.x - goal.x, tp.y - goal.y), 1),
                                 "true_yaw_error_deg": round(abs(math.degrees(math.remainder(tp.yaw - goal.yaw, 2 * math.pi))), 2),
                                 "source": d.tracker.source.get(r0.id), "failed": note})
        cv2.imwrite(str(args.out / "ceiling_view_r0_hidden.png"), capture()[:, :, ::-1])

        d.phase = "r0 kidnapped"
        d.stop(r0)
        m, data = world.model, world.data
        target, tp = (-0.7, 0.55, -2.4), sim0.true_pose()  # joints are relative to the spawn pose
        data.qpos[sim0._jx] += target[0] - tp.x
        data.qpos[sim0._jy] += target[1] - tp.y
        data.qpos[sim0._jyaw] += math.remainder(target[2] - tp.yaw, 2 * math.pi)
        mujoco.mj_forward(m, data)
        t_k = d.t
        for _ in range(int(1.0 / CTRL_DT)):  # it doesn't know yet
            yield
        try:
            yield from d.wait_until_tracked(r0)  # dead reckoning goes stale -> it looks around
        except FoldFailed as e:
            d.log(str(e))
        yield from d.wait(1.0)
        e = err(r0, sim0)
        fixes = [f for f in d.front_fixes if f[0] > t_k and f[1] == r0.driver.name]
        log["kidnap"] = {"moved_to": [-0.7, 0.55, round(math.degrees(-2.4))],
                         "seconds_to_first_fix": round(fixes[0][0] - t_k, 2) if fixes else None,
                         "seconds_to_relocate": round(d.t - t_k, 1), "resets": d.pose_filters[r0.id].resets if r0.id in d.pose_filters else None,
                         "error_after_mm": round(1000 * e[0], 1), "yaw_error_after_deg": round(e[1], 2)}
        img, K, T_rc = r0.driver.front_camera()
        det = detect_markers(img)
        vis = img.copy()
        for mid, c in det.items():
            col = (0, 200, 0) if mid in d.landmarks.corners() else (200, 0, 0)
            cv2.polylines(vis, [c.astype(np.int32)], True, col, 2)
            cv2.putText(vis, str(mid), tuple(c[0].astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imwrite(str(args.out / "front_view_after_kidnap.png"), vis[:, :, ::-1])
        blind["on"] = False
        yield from d.wait(1.0)

    t, wall0 = task(), time.time()
    while world.time < 200:
        world.step(CTRL_DT)
        d.perceive(capture(), world.time)
        if blind["on"] and d.tracker.age(r0.id, d.t) < 1e-6 and d.tracker.source.get(r0.id) == "front camera":
            log["blind_errors"].append(err(r0, sim0))
        if blind["on"] and round(world.time / CTRL_DT) % 5 == 0:
            est, tp = d.pose(r0), sim0.true_pose()
            log["trace"].append(f"{world.time:6.1f}s est ({est.x:+.3f} {est.y:+.3f} {math.degrees(est.yaw):+6.1f}) "
                                f"true ({tp.x:+.3f} {tp.y:+.3f} {math.degrees(math.remainder(tp.yaw, 2 * math.pi)):+6.1f}) "
                                f"seen {d.tracker.age(r0.id, d.t):.1f}s ago, {r0.status}")
        try:
            next(t)
        except StopIteration:
            break

    truth = {mid: wall_corners(*v) for mid, v in wall_landmarks(spec).items()}
    mapped = {mid: c for mid, c in d.landmarks.corners().items() if mid in truth}
    map_err = {mid: round(1000 * float(np.linalg.norm(c - truth[mid], axis=1).mean()), 1) for mid, c in mapped.items()}
    be = np.array(log["blind_errors"]) if log["blind_errors"] else np.zeros((0, 2))
    summary = {
        "wall_markers": len(truth), "mapped": len(mapped),
        "map_error_mm": {"per_marker": map_err, "mean": round(float(np.mean(list(map_err.values()))), 1) if map_err else None},
        "blind_drive": {"front_camera_fixes": len(be),
                        "position_error_mm": {"mean": round(1000 * float(be[:, 0].mean()), 1), "max": round(1000 * float(be[:, 0].max()), 1)} if len(be) else None,
                        "heading_error_deg": {"mean": round(float(be[:, 1].mean()), 2), "max": round(float(be[:, 1].max()), 2)} if len(be) else None,
                        "goals": log["goals"]},
        "kidnap": log["kidnap"],
        "trace_r0_hidden": log["trace"],
        "sim_seconds": round(world.time, 1), "wall_seconds": round(time.time() - wall0, 1),
        "events": [f"{tt:6.1f}s {m}" for tt, m in d.events],
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
