"""How much does a rod touching the cloth slow the Newton cloth step? (GPU)"""
import os
import time

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np  # noqa: E402
import warp as wp  # noqa: E402

from laundrybot.newtonsim.cloth import NewtonCloth  # noqa: E402
from laundrybot.sim.pile import crumple_scene  # noqa: E402
from laundrybot.sim.world import SimWorld  # noqa: E402

wp.config.quiet = True
sp = crumple_scene("towel", 0)
w = SimWorld(sp, seed=0)
rest, tris = [w.vertex_positions()], [w.garment_triangles(0)]


def bench(c, n=100):
    wp.synchronize()
    t = time.time()
    for _ in range(n):
        c.frame()
    wp.synchronize()
    return (time.time() - t) / n * 1000


for slots in (0, 4):
    c = NewtonCloth(rest, tris, device="cuda", names=["towel"], tool_slots=slots)
    ctr = c.positions().mean(0)
    for _ in range(20):
        c.frame()
    out = {"parked": bench(c)}
    if slots:
        for label, z in (("rod in cloth", 0.011), ("rod 5 cm above", 0.06)):
            def frame_with_rod(c=c, z=z):
                c.set_tool_pose("r0", (ctr[0], ctr[1], z), (0, 0, 0, 1), (0.05, 0, 0))
            wp.synchronize()
            t = time.time()
            for _ in range(100):
                frame_with_rod()
                c.frame()
            wp.synchronize()
            out[label] = (time.time() - t) / 100 * 1000
        t = time.time()
        for _ in range(100):
            c.set_tool_pose("r0", (ctr[0], ctr[1], 0.06), (0, 0, 0, 1))
        wp.synchronize()
        out["set_tool_pose only"] = (time.time() - t) / 100 * 1000
    print(f"tool_slots={slots}: " + ", ".join(f"{k} {v:.1f} ms/frame" for k, v in out.items()), flush=True)
