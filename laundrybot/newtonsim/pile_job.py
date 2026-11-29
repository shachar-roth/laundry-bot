"""Phase 1: build the 3-garment pile in Newton (real cloth-cloth contact) for
several material/friction variants, and compare with the MuJoCo pile.

    python -m laundrybot.newtonsim.pile_job --out results/ --seed 0

Writes: comparison.png (MuJoCo pile + every Newton variant, top view),
pile_<variant>.png (top + side view), newton_pile.mp4 (one variant, while the
pile is built), summary.json (coverage, height, timing, stability).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

from ..metrics import covered_area  # noqa: E402
from ..sim.pile import ITEMS, PILE_CENTRE, load_or_build_pile, pile_scene  # noqa: E402
from ..sim.world import SimCamera, SimWorld  # noqa: E402
from . import pile as npile  # noqa: E402


class Renderer:
    """Top view (cropped around the pile) + side view of cloth positions, via the MuJoCo scene."""

    def __init__(self, seed: int, crop_px: int = 760):
        self.world = SimWorld(pile_scene(seed))
        self.top = SimCamera(self.world)
        self.side = mujoco.Renderer(self.world.model, 480, 640)
        cam = self.world.model.camera("overhead")
        fy = self.top.K[1, 1]
        h = cam.pos[2]
        cx = int(self.top.K[0, 2] + PILE_CENTRE[0] / h * fy)
        cy = int(self.top.K[1, 2] - PILE_CENTRE[1] / h * fy)
        c = crop_px // 2
        self.crop = (slice(max(0, cy - c), cy + c), slice(max(0, cx - c), cx + c))

    def render(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.world.set_vertex_positions(positions)
        top = self.top.capture()[self.crop]
        self.side.update_scene(self.world.data, camera="view")
        return top, self.side.render()


def label(img: np.ndarray, text: str) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(img, text, (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def edge_stretch(P: np.ndarray, R: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Length / rest length of every triangle edge (real fabric stays within a few %)."""
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    return np.linalg.norm(P[e[:, 0]] - P[e[:, 1]], axis=1) / np.linalg.norm(R[e[:, 0]] - R[e[:, 1]], axis=1)


def measure(pos: np.ndarray, slices, tris, flat, rest) -> dict:
    out = {"finite": bool(np.isfinite(pos).all()), "pile_height_m": round(float(pos[:, 2].max()), 3),
           "min_z_m": round(float(pos[:, 2].min()), 4)}
    for k, (sl, T, f, R) in enumerate(zip(slices, tris, flat, rest)):
        P = pos[sl]
        st = edge_stretch(P, R, T)
        out[ITEMS[k]] = {"coverage_of_flat": round(covered_area(P[:, :2], T) / f, 3),
                         "mean_height_m": round(float(P[:, 2].mean()), 4),
                         "stretch_p95": round(float(np.percentile(st, 95)), 3), "stretch_max": round(float(st.max()), 3)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frictions", type=float, nargs="+", default=[0.8])
    ap.add_argument("--contact-ke", type=float, nargs="+", default=[1e3, 1e4], help="floor contact stiffness values to try")
    ap.add_argument("--time-scale", type=float, default=1.0, help="<1 shortens the drop schedule (quick tests)")
    ap.add_argument("--device", default="cuda" if wp.is_cuda_available() else "cpu")
    ap.add_argument("--video-variant", default="stretch3e4-bend1e-2")
    ap.add_argument("--variants", nargs="*", help="material names to run (default: all)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wp.config.quiet = True
    wp.config.cuda_output = "cubin"
    wp.init()

    spec = pile_scene(args.seed)
    flat_world = SimWorld(spec)
    slices = flat_world.garment_slices
    rest = [flat_world.vertex_positions()[sl] for sl in slices]
    tris = [flat_world.garment_triangles(k) for k in range(len(slices))]
    flat = [covered_area(P[:, :2], T) for P, T in zip(rest, tris)]
    local_slices = [slice(sl.start, sl.stop) for sl in slices]
    renderer = Renderer(args.seed)
    summary = {"seed": args.seed, "device": str(wp.get_device(args.device)), "flat_area_m2": dict(zip(ITEMS, [round(f, 3) for f in flat]))}
    tiles = []

    # --- MuJoCo pile (garments pass through each other), for comparison
    t0 = time.time()
    mj = SimWorld(spec)
    load_or_build_pile(mj, args.seed, args.out / "_pile_cache", log=lambda *_: None)
    summary["mujoco"] = {"wall_seconds": round(time.time() - t0, 1), **measure(mj.vertex_positions(), local_slices, tris, flat, rest)}
    top, side = renderer.render(mj.vertex_positions())
    cv2.imwrite(str(args.out / "pile_mujoco.png"), np.hstack([cv2.resize(top, (480, 480)), side])[:, :, ::-1])
    tiles.append(label(cv2.resize(top, (420, 420)), "MuJoCo (no cloth-cloth)"))

    # --- Newton piles
    variants = [v for v in npile.VARIANTS if not args.variants or v.name in args.variants]
    video, summary["newton"] = [], {}
    setups = [(mu, ke) for mu in args.frictions for ke in args.contact_ke]
    for mu, ke in setups:
        tag = f"mu{mu}_ke{ke:g}"
        t0 = time.time()
        pile = npile.build(rest, tris, spec.dropper_vertices, variants, args.device, friction=mu, contact_ke=ke)
        runner = npile.Runner(pile)
        setup = time.time() - t0
        vid_i = next((i for i, v in enumerate(variants) if v.name == args.video_variant), 0)
        record = (mu, ke) == setups[-1]
        frames = []

        def on_frame(r, n=[0]):
            n[0] += 1
            if record and n[0] % 6 == 0:  # 10 frames per simulated second
                frames.append(r.positions()[pile.ranges[vid_i][0][0]:pile.ranges[vid_i][-1][1]] - pile.offsets[vid_i])

        t1 = time.time()
        npile.build_pile(runner, args.seed, args.time_scale, on_frame)
        wp.synchronize()
        sim_wall = time.time() - t1
        pos = runner.positions()
        for vi, v in enumerate(variants):
            P = pos[pile.ranges[vi][0][0]:pile.ranges[vi][-1][1]] - pile.offsets[vi]
            key = f"{v.name}_{tag}"
            summary["newton"][key] = measure(P, local_slices, tris, flat, rest)
            top, side = renderer.render(P)
            cv2.imwrite(str(args.out / f"pile_{key}.png"), np.hstack([cv2.resize(top, (480, 480)), side])[:, :, ::-1])
            tiles.append(label(cv2.resize(top, (420, 420)), f"{v.name} {tag}"))
        summary["newton"][f"_timing_{tag}"] = {
            "piles": len(variants), "particles": int(pile.model.particle_count), "setup_seconds": round(setup, 1),
            "sim_seconds": round(runner.t, 1), "wall_seconds": round(sim_wall, 1),
            "wall_per_sim_second_per_pile": round(sim_wall / max(runner.t, 1e-6) / len(variants), 3),
        }
        if record:
            video = frames
        print(json.dumps(summary["newton"][f"_timing_{tag}"]), flush=True)

    # --- comparison sheet and video
    cols = 4
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(args.out / "comparison.png"), np.vstack(rows)[:, :, ::-1])
    if video:
        import imageio.v2 as imageio

        with imageio.get_writer(args.out / "newton_pile.mp4", fps=20, macro_block_size=8, quality=7) as w:
            for P in video:
                top, side = renderer.render(P)
                w.append_data(np.hstack([cv2.resize(top, (480, 480)), side[:, 80:560]]))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
