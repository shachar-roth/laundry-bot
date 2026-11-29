#!/usr/bin/env python
"""Fill Warp's kernel cache ahead of time, on a machine WITHOUT a GPU
(e.g. while GitHub builds the image), so GPU machines skip compiling.

    WARP_CACHE_PATH=/opt/warp-cache python scripts/cloud/warp_precompile.py --arch 86 89 120

How: set up a small Newton cloth scene on the CPU and run one frame - that
makes Newton define every kernel and type-specialised variant it will use -
then compile every registered Warp module for the given GPU generations
(86 = RTX 30/A-series, 89 = RTX 40/Ada/L40S, 120 = RTX 50/Blackwell) into
the normal cache as CUBIN (GPU-specific code; our GPU runs ask Warp for CUBIN
so it loads without the driver re-compiling anything).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import warp as wp  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=int, nargs="+", required=True)
    ap.add_argument("--modules-from", help="only compile modules listed in this file: one name per line, or a Warp log "
                    "with 'Module <name> ... load on device' lines (e.g. from a GPU run)")
    args = ap.parse_args()
    wanted = None
    if args.modules_from:
        import re

        text = Path(args.modules_from).read_text()
        wanted = set(re.findall(r"Module (\S+) \S+ load on device 'cuda", text)) or {
            l.strip() for l in text.splitlines() if l.strip() and not l.startswith("#")
        }

    wp.config.quiet = True
    wp.config.cuda_output = "cubin"  # must match what GPU runs use (see newton_cloth_bench.py)
    wp.init()
    t0 = time.time()
    import newton  # noqa: F401
    from newton_cloth_bench import build

    import newton as nt

    model = build(piles=2, device="cpu")
    solver = nt.solvers.SolverVBD(model=model, iterations=10, particle_enable_self_contact=True,
                                  particle_self_contact_margin=0.01, particle_self_contact_gap=0.005)
    s0, s1 = model.state(), model.state()
    pipeline = nt.CollisionPipeline(model)
    contacts = pipeline.contacts()
    for _ in range(2):  # one frame's worth of substeps registers every variant used
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, model.control(), contacts, 1.0 / 600)
        s0, s1 = s1, s0
    scene_s = time.time() - t0

    from warp._src.context import user_modules

    ok, skipped = 0, []
    t1 = time.time()
    for name, module in list(user_modules.items()):
        if wanted is not None and name not in wanted:
            continue
        try:
            wp.compile_aot_module(module, arch=args.arch, use_ptx=False)  # CUBIN only
            ok += 1
        except Exception as e:  # modules with nothing compilable for the GPU, etc.
            skipped.append(f"{name}: {str(e).splitlines()[0][:100]}")
    print(json.dumps({
        "cache_dir": str(wp.config.kernel_cache_dir),
        "archs": args.arch,
        "modules_wanted": None if wanted is None else len(wanted),
        "modules_compiled": ok,
        "modules_skipped": len(skipped),
        "skipped_examples": skipped[:5],
        "scene_setup_seconds": round(scene_s, 1),
        "compile_seconds": round(time.time() - t1, 1),
    }))


if __name__ == "__main__":
    main()
