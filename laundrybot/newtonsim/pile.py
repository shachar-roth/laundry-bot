"""A pile of garments in Newton, built exactly like the MuJoCo pile
(same meshes, same held vertices, same drop order, offsets and timing), but
with real garment-on-garment contact. Several material variants are simulated
side by side in one model (far apart, so they don't interact).

Rendering goes through the MuJoCo scene: Newton's vertex positions are copied
into the MuJoCo cloth just for drawing (SimWorld.set_vertex_positions).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

import newton

from ..sim.pile import ITEMS, PILE_CENTRE, drop_order

# areal density, kg/m^2: towel 0.15 kg, shirt 0.18 kg, pants 0.35 kg (as in the MuJoCo garments)
DENSITY = {"towel": 0.43, "shirt": 0.43, "pants": 0.80}


@dataclass
class Material:
    name: str
    tri_ke: float = 1.0e3  # stretch stiffness
    tri_ka: float = 1.0e3  # area stiffness
    tri_kd: float = 1.0e1  # stretch damping
    edge_ke: float = 1.0e-2  # bending stiffness
    edge_kd: float = 0.0


# Chosen after round 2 (2026-11-29): fabric stays within ~0.5% of its rest
# shape and no point sinks into the floor (with floor contact stiffness 1e4).
DEFAULT_MATERIAL = Material("default", tri_ke=1e4, tri_ka=1e4, edge_ke=1e-2)
DEFAULT_CONTACT_KE = 1.0e4

# Round 1 (2026-11-29) showed stretch stiffness 1e3 is far too soft: a held
# vertex pulls out a long spike. Round 2 sweeps the realistic range.
VARIANTS = [
    Material("stretch1e4-bend1e-2", tri_ke=1e4, tri_ka=1e4, edge_ke=1e-2),
    Material("stretch1e4-bend1e-1", tri_ke=1e4, tri_ka=1e4, edge_ke=1e-1),
    Material("stretch3e4-bend1e-2", tri_ke=3e4, tri_ka=3e4, edge_ke=1e-2),
    Material("stretch3e4-bend1e-1", tri_ke=3e4, tri_ka=3e4, edge_ke=1e-1),
    Material("stretch1e5-bend1e-2", tri_ke=1e5, tri_ka=1e5, edge_ke=1e-2),
    Material("stretch1e5-bend1e-1", tri_ke=1e5, tri_ka=1e5, edge_ke=1e-1),
]


@dataclass
class NewtonPile:
    model: newton.Model
    offsets: list[np.ndarray]  # per variant
    ranges: list[list[tuple[int, int]]]  # per variant, per garment: particle [start, end)
    held_local: dict[int, int]  # garment -> held vertex (local index)
    mass0: np.ndarray = field(default=None)


def build(rest: list[np.ndarray], tris: list[np.ndarray], held_local: dict[int, int], variants: list[Material],
          device: str, friction: float, spacing: float = 5.0, radius: float = 0.004,
          contact_ke: float = 1.0e3) -> NewtonPile:
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    cols = max(1, math.ceil(math.sqrt(len(variants))))
    offsets, ranges = [], []
    for vi, mat in enumerate(variants):
        off = np.array([(vi % cols) * spacing, (vi // cols) * spacing, 0.0])
        offsets.append(off)
        rr = []
        for k, (P, T) in enumerate(zip(rest, tris)):
            start = builder.particle_count
            builder.add_cloth_mesh(
                pos=wp.vec3(*off), rot=wp.quat_identity(), scale=1.0, vel=wp.vec3(0.0, 0.0, 0.0),
                vertices=[wp.vec3(*map(float, p)) for p in P], indices=[int(i) for i in T.ravel()],
                density=DENSITY[ITEMS[k]], tri_ke=mat.tri_ke, tri_ka=mat.tri_ka, tri_kd=mat.tri_kd,
                edge_ke=mat.edge_ke, edge_kd=mat.edge_kd, particle_radius=radius,
            )
            rr.append((start, builder.particle_count))
        ranges.append(rr)
    builder.color(include_bending=True)
    model = builder.finalize(device=device)
    model.soft_contact_ke = contact_ke
    model.soft_contact_kd = 1.0e1
    model.soft_contact_mu = friction
    pile = NewtonPile(model, offsets, ranges, held_local)
    pile.mass0 = model.particle_mass.numpy().copy()
    return pile


class Runner:
    """Steps the model frame by frame; can hold one vertex per garment and move it."""

    def __init__(self, pile: NewtonPile, substeps: int = 10, fps: int = 60):
        self.p = pile
        m = pile.model
        self.solver = newton.solvers.SolverVBD(
            model=m, iterations=10, particle_enable_self_contact=True,  # cloth touches cloth, any garment
            particle_self_contact_margin=0.01, particle_self_contact_gap=0.005,
        )
        self.s0, self.s1 = m.state(), m.state()
        self.control = m.control()
        self.pipeline = newton.CollisionPipeline(m)
        self.contacts = self.pipeline.contacts()
        assert substeps % 2 == 0  # even, so the state buffers end up where they started
        self.substeps, self.frame_dt = substeps, 1.0 / fps
        self.t = 0.0
        self.graph = None
        if wp.get_device(m.device).is_cuda:
            with wp.ScopedCapture(device=m.device) as cap:
                self._simulate()
            self.graph = cap.graph
        self.held: dict[int, np.ndarray] = {}  # garment -> target position (pile coords)

    def _simulate(self):
        dt = self.frame_dt / self.substeps
        for _ in range(self.substeps):
            self.s0.clear_forces()
            self.pipeline.collide(self.s0, self.contacts)
            self.solver.step(self.s0, self.s1, self.control, self.contacts, dt)
            self.s0, self.s1 = self.s1, self.s0

    def _particles(self, k: int) -> list[int]:
        return [rr[k][0] + self.p.held_local[k] for rr in self.p.ranges]

    def _set_held(self, k: int, held: bool) -> None:
        m = self.p.model
        flags, mass, inv = m.particle_flags.numpy(), m.particle_mass.numpy(), m.particle_inv_mass.numpy()
        for i in self._particles(k):
            if held:
                flags[i] &= ~int(newton.ParticleFlags.ACTIVE)
                mass[i] = inv[i] = 0.0
            else:
                flags[i] |= int(newton.ParticleFlags.ACTIVE)
                mass[i] = self.p.mass0[i]
                inv[i] = 1.0 / mass[i]
        m.particle_flags.assign(flags)
        m.particle_mass.assign(mass)
        m.particle_inv_mass.assign(inv)

    def grab(self, k: int) -> np.ndarray:
        q = self.s0.particle_q.numpy()
        i0 = self._particles(k)[0]
        self.held[k] = q[i0] - self.p.offsets[0]
        self._set_held(k, True)
        return self.held[k]

    def release(self, k: int) -> None:
        self._set_held(k, False)
        qd = self.s0.particle_qd.numpy()
        qd[self._particles(k)] = 0.0
        self.s0.particle_qd.assign(qd)
        self.held.pop(k, None)

    def frame(self) -> None:
        if self.held:
            q = self.s0.particle_q.numpy()
            for k, target in self.held.items():
                for i, off in zip(self._particles(k), self.p.offsets):
                    q[i] = target + off
            self.s0.particle_q.assign(q)
        if self.graph is not None:
            wp.capture_launch(self.graph)
        else:
            self._simulate()
        self.t += self.frame_dt

    def positions(self) -> np.ndarray:
        return self.s0.particle_q.numpy()


def build_pile(runner: Runner, seed: int, time_scale: float = 1.0, on_frame=None) -> None:
    """The MuJoCo pile's drop schedule (laundrybot.sim.pile.build_pile), replayed."""
    rng = np.random.default_rng(seed + 2000)

    def move(k, target, seconds):
        start = runner.held[k].copy()
        n = max(1, int(seconds * time_scale / runner.frame_dt))
        for i in range(1, n + 1):
            s = i / n
            s = s * s * (3 - 2 * s)
            runner.held[k] = start + (np.asarray(target) - start) * s
            runner.frame()
            if on_frame:
                on_frame(runner)

    def wait(seconds):
        for _ in range(max(1, int(seconds * time_scale / runner.frame_dt))):
            runner.frame()
            if on_frame:
                on_frame(runner)

    for k in drop_order(seed):
        p = runner.grab(k)
        move(k, [p[0], p[1], 1.1], 1.2)
        off = rng.uniform(-0.15, 0.15, 2)
        move(k, [PILE_CENTRE[0] + off[0], PILE_CENTRE[1] + off[1], 1.1], 1.6)
        move(k, [PILE_CENTRE[0] + off[0], PILE_CENTRE[1] + off[1], 0.3 + rng.uniform(0, 0.2)], 0.8)
        runner.release(k)
        wait(1.0)
    wait(1.5)
