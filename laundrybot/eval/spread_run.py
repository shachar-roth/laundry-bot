"""One flattening trial: crumple one garment (Newton cloth), let the robots try
to spread it flat with a strategy, measure true flat coverage after each try.

    python -m laundrybot.eval.spread_run --item shirt --seed 3 --strategy edge --out results/
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

from ..director import CTRL_DT, FoldFailed  # noqa: E402
from ..metrics import covered_area  # noqa: E402
from ..newtonsim.cloth import NewtonCloth, load_or_build_pile  # noqa: E402
from ..sim.hybrid import HybridWorld  # noqa: E402
from ..sim.pile import CRUMPLE_CENTRE, HUE_RANGES, crumple_scene  # noqa: E402
from ..sim.world import SimCamera, SimWorld  # noqa: E402
from ..unpile import Unpiler  # noqa: E402
from ..viz import draw_overlay  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", required=True, choices=list(HUE_RANGES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--strategy", default="edge-learned",
                    choices=["diagonal", "edge", "edge-learned", "edge-explore", "edge-net", "edge-probe",
                             "edge-learned-fix", "edge-learned-more", "edge-learned-more-fix", "fix-only",
                             "edge-learned-fix-oracle", "edge-learned-more-fix-oracle", "fix-only-oracle"],
                    help="-fix: then check against the flat shape and pull out what's still folded; "
                         "-more: the same number of extra tries spent on more spreads (the control for -fix); "
                         "-more-fix: the extra spreads, then the fold fixes; "
                         "fix-only: no spreading, only the fold fixes (for start states with known folds); "
                         "-oracle: the fold fixes told what is folded, and which side, by the simulator (eval/oracle.py)")
    ap.add_argument("--probe-model", type=Path, default=None, help="edge-probe: probe scorer file (default: the one in the package)")
    ap.add_argument("--probe-max", type=int, default=None, help="edge-probe: edges to test per spread")
    ap.add_argument("--probe-commit", type=float, default=None, help="edge-probe: commit threshold")
    ap.add_argument("--model", type=Path, default=None, help="edge-learned: scorer file (default: the one in the package)")
    ap.add_argument("--spreads", type=int, default=6)
    ap.add_argument("--max-time", type=float, default=400.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prepare", action="store_true", help="only build (and cache) the crumpled garment")
    ap.add_argument("--start-state", type=Path, default=None, help="start from saved cloth positions (.npz) instead of the crumple")
    ap.add_argument("--save-states", type=Path, default=None, help="save the cloth after every spread here (for branching)")
    ap.add_argument("--force-pick", type=int, default=None, help="always spread by the k-th candidate (hand-score order)")
    ap.add_argument("--tag", default=None, help="file name stem (default item_sSEED_strategy)")
    ap.add_argument("--max-attempts", type=int, default=None, help="stop after this many spread attempts (grasp failures count)")
    ap.add_argument("--dump-decision", type=Path, default=None,
                    help="save what the robots saw at the first edge choice (height map, outline, candidates) to this .npz")
    ap.add_argument("--decision-only", action="store_true", help="stop right after the first edge choice (with --dump-decision)")
    ap.add_argument("--dump-fix", type=Path, default=None,
                    help="save what the robots measured at the first fold-fix decision (height maps, fold features) to this .npz")
    ap.add_argument("--fix-decision-only", action="store_true", help="stop right after the first fold-fix decision")
    ap.add_argument("--fold-model", type=Path, default=None, help="fold classifier (default: the package's, if any)")
    ap.add_argument("--no-fold-model", action="store_true", help="don't use a fold classifier (fixed move order)")
    ap.add_argument("--fix-order", default=None, help="fixed order of fold-fix moves, e.g. tuck,rod-over,rod-under (no classifier)")
    ap.add_argument("--moves", default=None,
                    help="the only fold-fix moves to use, in this order, whatever the side (e.g. peel or tuck-any): the move lab")
    ap.add_argument("--fix-max", type=int, default=None, help="at most this many fold-fix moves")
    ap.add_argument("--settle", type=float, default=0.0,
                    help="let the cloth settle this many seconds (robots idle) before the start is measured: planted folds move at first")
    ap.add_argument("--no-images", action="store_true")
    ap.add_argument("--video", action="store_true", help="also record <tag>.mp4: the ceiling camera, 15x real time")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"{args.item}_s{args.seed}_{args.strategy}"
    wp.config.quiet = True

    spec = crumple_scene(args.item, args.seed)
    flat_world = SimWorld(spec, seed=args.seed)
    rest = [flat_world.vertex_positions()]
    tris = [flat_world.garment_triangles(0)]
    flat = covered_area(rest[0][:, :2], tris[0])
    cloth = NewtonCloth(rest, tris, device="cuda" if wp.is_cuda_available() else "cpu", names=[args.item])
    world = HybridWorld(spec, cloth, seed=args.seed)
    if args.start_state is not None:
        cloth.set_positions(np.load(args.start_state)["positions"])
    else:
        load_or_build_pile(cloth, spec.dropper_vertices, args.seed, args.out.parent / "_crumples", log=lambda *_: None,
                           centre=CRUMPLE_CENTRE, tag=f"_{args.item}")
    if args.prepare:
        return
    while world.time < args.settle:
        world.step(CTRL_DT)
    args.max_time += args.settle
    world.sync_cloth()
    coverage = lambda: round(covered_area(world.vertex_positions()[:, :2], tris[0]) / flat, 3)
    trace = [coverage()]

    camera = SimCamera(world)
    d = Unpiler(camera.K, spec.floor_markers, world.robots, spec.geometry, {args.item: HUE_RANGES[args.item]}, [CRUMPLE_CENTRE],
                log=lambda m: None)
    d.TENSION_SMOOTH, d.TENSION_SLOPE = 3, 150.0  # Newton cloth (see run_unpile_demo.py)
    strategy = args.strategy[:-len("-oracle")] if args.strategy.endswith("-oracle") else args.strategy
    d.SPREAD_STRATEGY, d.MAX_SPREADS = strategy, args.spreads
    if strategy.endswith("-more-fix"):  # spread longer first, then fix what's left
        d.SPREAD_STRATEGY, d.FIX_FOLDS = strategy[:-9], True
        d.MAX_SPREADS, d.NO_GAIN_PATIENCE = args.spreads + d.FIX_MAX, d.NO_GAIN_PATIENCE + d.FIX_MAX
    elif strategy.endswith("-fix"):
        d.SPREAD_STRATEGY, d.FIX_FOLDS = strategy[:-4], True
    elif strategy == "fix-only":
        d.SPREAD_STRATEGY, d.FIX_FOLDS = "edge-learned", True
    elif strategy.endswith("-more"):  # as many extra attempts as -fix may take, and as much patience
        d.SPREAD_STRATEGY = strategy[:-5]
        d.MAX_SPREADS, d.NO_GAIN_PATIENCE = args.spreads + d.FIX_MAX, d.NO_GAIN_PATIENCE + d.FIX_MAX
    d.rng = np.random.default_rng(1000 + args.seed * 7 + len(args.item))
    d.FORCE_PICK = args.force_pick
    if args.probe_model is not None:
        from ..spreading import EdgeScorer

        d.probe_scorer = EdgeScorer.load(args.probe_model)
    if args.probe_max is not None:
        d.PROBE_MAX = args.probe_max
    if args.probe_commit is not None:
        d.PROBE_COMMIT = args.probe_commit
    if args.model is not None:
        from ..spreading import EdgeScorer

        if args.strategy == "edge-net":
            from ..edge_net import EdgeNet

            d.edge_net = EdgeNet.load(args.model)
        else:
            d.scorer = EdgeScorer.load(args.model)

    def on_spread(name):
        trace.append(coverage())
        if d.SPREAD_STRATEGY.startswith("edge") and d.spread_log and "gain" not in d.spread_log[-1]:
            e = d.spread_log[-1]
            e.update(before=trace[-2], after=trace[-1], gain=round(trace[-1] - trace[-2], 4), attempt=len(trace) - 1)
        if args.save_states is not None:
            args.save_states.mkdir(parents=True, exist_ok=True)
            np.savez(args.save_states / f"{tag}_after{len(trace) - 1}.npz", positions=cloth.positions(), coverage=trace[-1])

    d.on_spread = on_spread
    decided = []

    def on_decision(name, v, home, cands, hm):
        if decided or args.dump_decision is None:
            return
        decided.append(True)
        args.dump_decision.parent.mkdir(parents=True, exist_ok=True)
        pieces = v.piece_outlines or [v.outline]
        np.savez_compressed(
            args.dump_decision, coverage=trace[-1], home=home, area=v.area, n_pieces=v.pieces,
            outline=np.concatenate(pieces), piece_len=np.array([len(p) for p in pieces]),
            inner=v.inner_points if v.inner_points is not None else np.zeros((0, 2)),
            hm_lo=hm.lo if hm else np.zeros(2), hm_res=hm.res if hm else 0.0,
            hm_height=hm.height if hm else np.zeros((0, 0)), hm_excess=hm.excess() if hm else np.zeros((0, 0)),
            grabs=np.array([c["grabs"] for c in cands], float).reshape(-1, 2, 2),
            normals=np.array([c["n"] for c in cands], float).reshape(-1, 2),
            scores=np.array([c["score"] for c in cands], float),
            features=json.dumps([c["features"] for c in cands]),
        )

    d.on_decision = on_decision
    if args.fix_order:
        d.FIX_MOVES, args.no_fold_model = tuple(args.fix_order.split(",")), True
    if args.moves:
        d.FIX_MOVES = d.FIX_MOVES_TUCKED = tuple(args.moves.split(","))
        args.no_fold_model = True
    if args.fix_max is not None:
        d.FIX_MAX = args.fix_max
    if not args.no_fold_model:
        from ..fold_class import MODEL_PATH, FoldClassifier

        d.fold_classifier = FoldClassifier.load(args.fold_model or MODEL_PATH)
    fix_decided = []

    def on_fix_decision(name, v, m, hm, chk, close, feats):
        if fix_decided or args.dump_fix is None:
            fix_decided.append(True)
            return
        fix_decided.append(True)
        args.dump_fix.parent.mkdir(parents=True, exist_ok=True)
        pieces = v.piece_outlines or [v.outline]
        grid = lambda h, k: getattr(h, k) if h is not None else np.zeros((0, 0))
        np.savez_compressed(
            args.dump_fix, coverage=trace[-1], est_coverage=chk.coverage, fit=chk.fit, part=m.part, area=m.area,
            crease=m.crease, direction=m.direction, depth=m.depth, crease_ends=np.array(m.crease_ends, float).reshape(-1, 2),
            outline=np.concatenate(pieces), features=json.dumps(feats),
            hm_lo=grid(hm, "lo"), hm_res=hm.res if hm else 0.0, hm_height=grid(hm, "height"),
            close_lo=grid(close, "lo"), close_res=close.res if close else 0.0, close_height=grid(close, "height"),
        )

    d.on_fix_decision = on_fix_decision
    if args.strategy.endswith("-oracle"):
        from .oracle import oracle_check

        g0 = spec.garments[0]
        d.fold_oracle = lambda name: oracle_check(name, world.vertex_positions(), rest[0], tris[0], g0.centre, g0.yaw, coverage())

    def task():
        yield from d._start()
        d.history[args.item] = []
        if strategy == "fix-only":
            yield from d.fix_folds(args.item)
        else:
            yield from d.flatten(args.item)

    t, wall0, error = task(), time.time(), None
    before = None
    clock = time.perf_counter
    spent = dict(physics=0.0, render=0.0, perceive=0.0, brain=0.0)  # wall seconds, to see what limits a run
    video, next_frame = None, 0.0
    VIDEO_EVERY = 0.5  # sim seconds per frame; played at 30 fps = 15x real time
    LABEL = {"edge": "hand rule", "edge-learned": "learned pick", "edge-probe": "test then commit",
             "edge-learned-fix": "learned + fix folds", "edge-learned-more": "learned + more spreads",
             "edge-learned-more-fix": "more spreads + fix folds", "fix-only": "rod fix",
             "edge-learned-more-fix-oracle": "more spreads + fix folds (oracle)", "edge-learned-fix-oracle": "learned + fix folds (oracle)",
             "fix-only-oracle": "fold fix (oracle)"}.get(args.strategy, args.strategy)

    def video_frame(frame):
        img = cv2.resize(draw_overlay(d, frame)[:, :, ::-1], (960, 720), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (0, 0), (960, 64), (0, 0, 0), -1)
        cv2.putText(img, f"{LABEL}   {args.item} seed {args.seed}   t = {world.time:5.0f} s   flat {coverage():.2f}", (12, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
        last = next((m for _, m in reversed(d.events) if "wrist camera moved" not in m), "")
        cv2.putText(img, last[:90], (12, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 220, 255), 1, cv2.LINE_AA)
        video.write(img)

    while world.time < args.max_time:
        c0 = clock()
        world.step(CTRL_DT)
        c1 = clock()
        frame = camera.capture()
        c2 = clock()
        d.perceive(frame, world.time)
        c3 = clock()
        spent["physics"] += c1 - c0
        spent["render"] += c2 - c1
        spent["perceive"] += c3 - c2
        if before is None and d.cam.calibrated:
            before = frame
        if args.video and d.cam.calibrated and world.time >= next_frame:
            if video is None:
                video = cv2.VideoWriter(str(args.out / f"{tag}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 720))
            video_frame(frame)
            next_frame = world.time + VIDEO_EVERY
        try:
            c4 = clock()
            next(t)
            spent["brain"] += clock() - c4
        except StopIteration:
            break
        except FoldFailed as e:
            error = str(e)
            break
        if args.max_attempts and len(trace) - 1 >= args.max_attempts:
            break
        if args.decision_only and decided:
            break
        if args.fix_decision_only and fix_decided:
            break
    if video is not None:
        last = camera.capture()
        for _ in range(60):  # hold the final state for 2 s
            video_frame(last)
        video.release()
    if not args.no_images and before is not None:
        after = draw_overlay(d, camera.capture())
        crop = lambda img: cv2.resize(img[160:1280, 400:1520], (420, 420))
        cv2.imwrite(str(args.out / f"{tag}.png"), np.hstack([crop(before), crop(after)])[:, :, ::-1])
    res = {
        "item": args.item, "seed": args.seed, "strategy": args.strategy, "error": error, "tag": tag,
        "start_state": args.start_state.name if args.start_state else None, "force_pick": args.force_pick,
        "coverage_trace": trace, "start": trace[0], "final": trace[-1], "best": max(trace),
        "gain": round(trace[-1] - trace[0], 3), "spread_attempts": len(trace) - 1,
        "sim_seconds": round(world.time, 1), "wall_seconds": round(time.time() - wall0, 1),
        "wall_breakdown": {k: round(v, 1) for k, v in spent.items()},
        "wrist_corrections_cm": [round(100 * x, 1) for x in d.wrist_corrections],
        "samples": d.spread_log,
        "checks": [{"coverage": round(c.coverage, 3), "fit": round(c.fit, 3), "hem_match": round(c.hem_match, 3),
                    "missing": [[m.part, round(m.area, 4)] for m in c.missing]} for _, c in d.checks],
        "events": [f"{tt:6.1f}s {m}" for tt, m in d.events],
    }
    (args.out / f"{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("events", "samples")}))
    if d.height_maps and not args.no_images:  # first wrist survey, for looking at
        ex = d.height_maps[0][1].excess()
        img = cv2.applyColorMap((np.nan_to_num(np.clip(ex / 0.03, 0, 1)) * 255).astype(np.uint8).T[::-1], cv2.COLORMAP_VIRIDIS)
        img[np.isnan(ex).T[::-1]] = 0
        cv2.imwrite(str(args.out / f"{tag}_heightmap.png"), cv2.resize(img, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST))


if __name__ == "__main__":
    main()
