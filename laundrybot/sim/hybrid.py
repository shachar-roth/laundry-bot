"""Hybrid simulator: MuJoCo for robots, markers and cameras; Newton for cloth.

Same Camera and RobotDriver interfaces as SimWorld, so the director runs
unchanged. Every frame (0.02 s): MuJoCo steps the robots, held cloth points
are moved to the fingertips, Newton steps the cloth. MuJoCo's own cloth is
only a picture: its collisions are switched off and its vertices are set from
Newton before anything is drawn.

Simplification: robot bodies don't push Newton's cloth (the robots avoid
cloth anyway); a fingertip only affects the cloth it is holding.
"""
from __future__ import annotations

import os

import numpy as np

from .world import SimRobot, SimWorld


class HybridRobot(SimRobot):
    """A robot whose gripper holds Newton cloth instead of MuJoCo cloth."""

    tool: str | None = None
    _tool_prev = None

    def hold_tool(self, tool: str | None) -> None:
        """Take the rod from its clip (instant here; the director waits as for a real
        robot) or put it back. The cloth sim gets a rod body that follows the fingertip."""
        if tool not in (None, "rod"):
            raise ValueError(f"unknown tool {tool!r}")
        if tool and self._closed:
            self.set_gripper(False)
        self.tool, self._tool_prev = tool, None
        m = self.world.model
        rod = self._rod_geom = m.geom(f"{self.name}_rod").id
        m.geom_rgba[rod, 3] = 1.0 if tool else 0.0
        m.geom_rgba[self._tip_geom, 3] = 0.0 if tool else 1.0
        if tool:
            self._place_tool()
        else:
            self.world.cloth.park_tool(self.name)

    def _place_tool(self) -> None:
        import mujoco

        d = self.world.data
        g = self._rod_geom
        pos = d.geom_xpos[g].copy()
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, d.geom_xmat[g])
        w, x, y, z = q
        dt = self.world.cloth.frame_dt
        vel = (0.0, 0.0, 0.0) if self._tool_prev is None else tuple((pos - self._tool_prev) / dt)
        self._tool_prev = pos
        self.world.cloth.set_tool_pose(self.name, pos, (x, y, z, w), vel)

    def set_gripper(self, closed: bool, depth: float | None = None) -> None:
        cloth = self.world.cloth
        if closed and self.tool:
            return  # the hand is busy with the tool
        if closed and not self._closed:
            idx, tip, verts = self._pinch_selection(depth)
            if os.environ.get("LB_DEBUG_PINCH"):
                print(f"[pinch] {self.name} tip z {tip[2]:.4f} depth {depth} took {len(idx)} points, z "
                      f"{verts[idx, 2].min(initial=0):.4f}..{verts[idx, 2].max(initial=0):.4f}, ids {sorted(idx.tolist())[:20]}", flush=True)
            self._grip_offsets = verts[idx] - tip  # keep each point where it was relative to the tip
            cloth.hold(self.name, idx, verts[idx])
        elif not closed:
            cloth.release(self.name)
        self._closed = closed
        self.world.model.geom_rgba[self._tip_geom] = (0.9, 0.15, 0.15, 1) if closed else (0.2, 0.9, 0.2, 1)

    def holding(self) -> bool:
        return self.name in self.world.cloth.holds

    def gripper_force(self) -> np.ndarray:
        return self.world.cloth.tension(self.name)

    def _follow_tip(self) -> None:
        if self.tool:
            self._place_tool()
        if self.name in self.world.cloth.holds:
            tip = self.world.data.xpos[self._tip_body]
            self.world.cloth.move(self.name, tip + self._grip_offsets)


class HybridWorld(SimWorld):
    robot_class = HybridRobot

    def __init__(self, spec, cloth, seed: int = 0):
        self.cloth = cloth  # before super().__init__, which creates the robots
        super().__init__(spec, seed)
        m = self.model
        self.frame_steps = int(round(cloth.frame_dt / m.opt.timestep))
        assert abs(self.frame_steps * m.opt.timestep - cloth.frame_dt) < 1e-9, "Newton frame must be whole MuJoCo steps"
        m.flex_contype[:] = 0  # MuJoCo's cloth is a picture only: it must not push robots
        m.flex_conaffinity[:] = 0
        self.sync_cloth()

    def vertex_positions(self) -> np.ndarray:
        return self.cloth.positions()

    def sync_cloth(self) -> None:
        """Copy Newton's cloth into MuJoCo's, for drawing."""
        SimWorld.set_vertex_positions(self, self.cloth.positions())

    def step(self, duration: float) -> None:
        import mujoco

        frames = max(1, int(round(duration / self.cloth.frame_dt)))
        for _ in range(frames):
            for _ in range(self.frame_steps):
                for r in self.robots:
                    r._apply()
                mujoco.mj_step(self.model, self.data)
            for r in self.robots:
                r._follow_tip()
            self.cloth.frame()
        self.sync_cloth()
