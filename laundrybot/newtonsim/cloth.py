"""All garments of one scene as Newton cloth (GPU, real cloth-cloth contact),
with "holds": groups of vertices that follow a target exactly (a robot's
fingertip, or the dropper hand that builds the pile).

Vertex numbering matches the MuJoCo scene (garment 0's vertices first, then
garment 1's...), so positions can be copied straight into MuJoCo for drawing.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import warp as wp

import newton

from ..sim.pile import ITEMS, PILE_CENTRE, drop_order
from .pile import DEFAULT_CONTACT_KE, DEFAULT_MATERIAL, DENSITY, Material


class NewtonCloth:
    def __init__(self, rest: list[np.ndarray], tris: list[np.ndarray], device: str, material: Material = DEFAULT_MATERIAL,
                 friction: float = 0.8, contact_ke: float = DEFAULT_CONTACT_KE, fps: float = 50.0, substeps: int = 10,
                 radius: float = 0.004, names: list[str] | None = None, tool_slots: int = 4,
                 rod_half: tuple = (0.015, 0.2, 0.003), rod_mu: float = 0.4):
        assert substeps % 2 == 0  # even, so the state buffers end up where they started
        wp.config.cuda_output = "cubin"
        builder = newton.ModelBuilder()
        builder.add_ground_plane()
        # rods (one per robot that may take one): kinematic boxes the fabric collides with, parked
        # out of the way until a robot holds one (set_tool_pose). Bodies can't be added after
        # finalize, so a few slots are made up front.
        self.tool_bodies = [
            builder.add_body(xform=wp.transform(wp.vec3(*self._parked(i)), wp.quat_identity()), is_kinematic=True,
                             label=f"rod{i}")
            for i in range(tool_slots)
        ]
        for b in self.tool_bodies:
            builder.add_shape_box(b, hx=rod_half[0], hy=rod_half[1], hz=rod_half[2],
                                  cfg=newton.ModelBuilder.ShapeConfig(mu=rod_mu))
        self.tool_slot: dict[str, int] = {}  # key -> index into tool_bodies
        self.starts = []
        names = names or ITEMS[: len(rest)]
        for k, (P, T) in enumerate(zip(rest, tris)):
            self.starts.append(builder.particle_count)
            builder.add_cloth_mesh(
                pos=wp.vec3(0.0, 0.0, 0.0), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
                vertices=[wp.vec3(*map(float, p)) for p in P], indices=[int(i) for i in T.ravel()],
                density=DENSITY[names[k]], tri_ke=material.tri_ke, tri_ka=material.tri_ka, tri_kd=material.tri_kd,
                edge_ke=material.edge_ke, edge_kd=material.edge_kd, particle_radius=radius,
            )
        builder.color(include_bending=True)
        m = builder.finalize(device=device)
        m.soft_contact_ke, m.soft_contact_kd, m.soft_contact_mu = contact_ke, 1.0e1, friction
        self.model, self.material = m, material
        self.solver = newton.solvers.SolverVBD(
            model=m, iterations=10, particle_enable_self_contact=True,
            particle_self_contact_margin=0.01, particle_self_contact_gap=0.005,
        )
        self.s0, self.s1 = m.state(), m.state()
        self.control = m.control()
        self.pipeline = newton.CollisionPipeline(m)
        self.contacts = self.pipeline.contacts()
        self.frame_dt, self.substeps = 1.0 / fps, substeps
        self.mass0 = m.particle_mass.numpy().copy()
        # every triangle edge once, with its rest length (for the tension estimate)
        T = np.concatenate([t + s for t, s in zip(tris, self.starts)])
        e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
        self.edges = np.unique(e, axis=0)
        R = np.concatenate(rest)
        self.rest_len = np.linalg.norm(R[self.edges[:, 0]] - R[self.edges[:, 1]], axis=1)
        self.holds: dict[str, np.ndarray] = {}  # key -> vertex ids
        self.targets: dict[str, np.ndarray] = {}  # key -> target positions (n, 3)
        self.graph = None
        if wp.get_device(m.device).is_cuda:
            with wp.ScopedCapture(device=m.device) as cap:
                self._simulate()
            self.graph = cap.graph

    # ------------------------------------------------------------ stepping
    def _simulate(self):
        dt = self.frame_dt / self.substeps
        for _ in range(self.substeps):
            self.s0.clear_forces()
            self.pipeline.collide(self.s0, self.contacts)
            self.solver.step(self.s0, self.s1, self.control, self.contacts, dt)
            self.s0, self.s1 = self.s1, self.s0

    def frame(self) -> None:
        if self.holds:
            q = self.s0.particle_q.numpy()
            for key, idx in self.holds.items():
                q[idx] = self.targets[key]
            self.s0.particle_q.assign(q)
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self._simulate()

    def positions(self) -> np.ndarray:
        return self.s0.particle_q.numpy()

    def set_positions(self, P: np.ndarray) -> None:
        self.s0.particle_q.assign(np.asarray(P, dtype=np.float32))
        self.s0.particle_qd.zero_()

    # --------------------------------------------------------------- tools
    @staticmethod
    def _parked(i: int) -> tuple:
        return (50.0 + i, 50.0, 2.0)

    def set_tool_pose(self, key: str, pos, quat_xyzw, vel=(0.0, 0.0, 0.0)) -> None:
        """Place `key`'s rod (pos: its centre). vel (m/s) lets the contact see it moving."""
        if key not in self.tool_slot:
            if len(self.tool_slot) >= len(self.tool_bodies):
                raise RuntimeError("no free rod slot: make NewtonCloth with more tool_slots")
            self.tool_slot[key] = len(self.tool_slot)
        self._write_body(self.tool_bodies[self.tool_slot[key]], [*pos, *quat_xyzw], [*vel, 0.0, 0.0, 0.0])

    def park_tool(self, key: str) -> None:
        i = self.tool_slot.get(key)
        if i is not None:
            self._write_body(self.tool_bodies[i], [*self._parked(i), 0.0, 0.0, 0.0, 1.0], [0.0] * 6)

    def tool_pose(self, key: str) -> np.ndarray | None:
        i = self.tool_slot.get(key)
        return None if i is None else self.s0.body_q.numpy()[self.tool_bodies[i]].copy()

    def _write_body(self, b: int, q, qd) -> None:
        for st in (self.s0, self.s1):
            a = st.body_q.numpy()
            a[b] = q
            st.body_q.assign(a)
            v = st.body_qd.numpy()
            v[b] = qd
            st.body_qd.assign(v)

    # --------------------------------------------------------------- holds
    def _set_kinematic(self, idx: np.ndarray, kinematic: bool) -> None:
        m = self.model
        flags, mass, inv = m.particle_flags.numpy(), m.particle_mass.numpy(), m.particle_inv_mass.numpy()
        active = int(newton.ParticleFlags.ACTIVE)
        if kinematic:
            flags[idx] &= ~active
            mass[idx] = inv[idx] = 0.0
        else:
            flags[idx] |= active
            mass[idx] = self.mass0[idx]
            inv[idx] = 1.0 / mass[idx]
        m.particle_flags.assign(flags)
        m.particle_mass.assign(mass)
        m.particle_inv_mass.assign(inv)

    def hold(self, key: str, idx, targets) -> None:
        idx = np.asarray(idx, dtype=int)
        if key in self.holds:
            self.release(key)
        if len(idx) == 0:
            return
        self._set_kinematic(idx, True)
        self.holds[key] = idx
        self.targets[key] = np.asarray(targets, dtype=np.float32).reshape(len(idx), 3)

    def move(self, key: str, targets) -> None:
        if key in self.holds:
            self.targets[key] = np.asarray(targets, dtype=np.float32).reshape(len(self.holds[key]), 3)

    def release(self, key: str) -> None:
        idx = self.holds.pop(key, None)
        self.targets.pop(key, None)
        if idx is None:
            return
        self._set_kinematic(idx, False)
        qd = self.s0.particle_qd.numpy()
        qd[idx] = 0.0
        self.s0.particle_qd.assign(qd)

    def tension(self, key: str) -> np.ndarray:
        """Estimated pull (N, world frame) of the cloth on a hold: stretch of the
        fabric right next to it x stretch stiffness. Held points report no force
        in the solver, so this stands in for a force sensor."""
        idx = self.holds.get(key)
        if idx is None:
            return np.zeros(3)
        q = self.positions()
        held = np.zeros(len(q), bool)
        held[idx] = True
        a, b = self.edges[:, 0], self.edges[:, 1]
        cross = held[a] ^ held[b]  # edges from a held vertex to a free one
        h = np.where(held[a[cross]], a[cross], b[cross])
        f = np.where(held[a[cross]], b[cross], a[cross])
        d = q[f] - q[h]
        length = np.linalg.norm(d, axis=1)
        ext = np.maximum(length - self.rest_len[cross], 0.0)  # cloth pulls, never pushes
        unit = d / np.maximum(length, 1e-9)[:, None]
        return (unit * (self.material.tri_ke * ext)[:, None]).sum(axis=0) if len(d) else np.zeros(3)


def build_pile(cloth: NewtonCloth, dropper_vertices: dict[int, int], seed: int, centre=PILE_CENTRE) -> None:
    """The MuJoCo pile's drop schedule (laundrybot.sim.pile.build_pile), on
    Newton cloth. With a single garment this just crumples it at `centre`."""
    rng = np.random.default_rng(seed + 2000)
    centre = np.asarray(centre, float)
    pos = {"t": None}

    def move(target, seconds):
        start = pos["t"].copy()
        n = max(1, int(seconds / cloth.frame_dt))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            pos["t"] = start + (np.asarray(target) - start) * s
            cloth.move("dropper", pos["t"][None])
            cloth.frame()

    def wait(seconds):
        for _ in range(max(1, int(seconds / cloth.frame_dt))):
            cloth.frame()

    for k in [k for k in drop_order(seed) if k < len(cloth.starts)]:
        v = cloth.starts[k] + dropper_vertices[k]
        pos["t"] = cloth.positions()[v].copy()
        cloth.hold("dropper", [v], pos["t"][None])
        move([pos["t"][0], pos["t"][1], 1.1], 1.2)
        off = rng.uniform(-0.15, 0.15, 2)
        move([centre[0] + off[0], centre[1] + off[1], 1.1], 1.6)
        move([centre[0] + off[0], centre[1] + off[1], 0.3 + rng.uniform(0, 0.2)], 0.8)
        cloth.release("dropper")
        wait(1.0)
    wait(1.5)


def load_or_build_pile(cloth: NewtonCloth, dropper_vertices: dict[int, int], seed: int, cache_dir: Path, log=print,
                       centre=PILE_CENTRE, tag: str = "") -> None:
    path = cache_dir / f"newton_pile{tag}_seed{seed}.npz"
    if path.exists():
        P = np.load(path)["positions"]
        if P.shape == cloth.positions().shape:
            cloth.set_positions(P)
            log(f"pile: loaded from {path.name}")
            return
    build_pile(cloth, dropper_vertices, seed, centre)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez(path, positions=cloth.positions())
    log(f"pile: built on Newton and saved to {path.name}")
