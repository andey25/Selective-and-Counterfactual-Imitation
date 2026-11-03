"""pymunk world for FrictionPush2D: walls, disk, kinematic pusher and floor friction.

The pymunk space is rebuilt from a ``BodyState`` at the start of every control step, so no hidden
solver state (cached contacts, warm-start impulses on joints) survives between control steps. The
next ``BodyState`` is therefore a pure function of ``(BodyState, target, mu)``, which makes
``set_state`` exact. Physics-twin relabeling relies on this.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pymunk

from scs.config import EnvConfig

# Push-T wall geometry: segments through (5, 5) and (506, 506), radius 2.
WALL_MARGIN = 5.0
WALL_RADIUS = 2.0


@dataclass(frozen=True, eq=False)
class BodyState:
    """Complete simulator state of both bodies (px, px/s, rad, rad/s)."""

    pusher_pos: np.ndarray
    pusher_vel: np.ndarray
    disk_pos: np.ndarray
    disk_vel: np.ndarray
    disk_angle: float = 0.0
    disk_ang_vel: float = 0.0

    def as_vector(self) -> np.ndarray:
        return np.concatenate(
            [
                self.pusher_pos,
                self.pusher_vel,
                self.disk_pos,
                self.disk_vel,
                [self.disk_angle, self.disk_ang_vel],
            ]
        )


def wall_bounds(cfg: EnvConfig) -> tuple[float, float]:
    """Low/high coordinate of the wall center lines."""
    return WALL_MARGIN, cfg.arena_size - WALL_MARGIN - 1.0


def friction_limits(cfg: EnvConfig, mu: float) -> tuple[float, float]:
    """Max floor-friction force (Coulomb, mu*m*g) and torque (uniform disk, 2/3*mu*m*g*r)."""
    force = mu * cfg.m_disk * cfg.g
    return force, 2.0 / 3.0 * force * cfg.r_disk


def _build_space(
    cfg: EnvConfig, mu: float, state: BodyState
) -> tuple[pymunk.Space, pymunk.Body, pymunk.Body]:
    space = pymunk.Space()
    space.gravity = (0.0, 0.0)
    space.damping = 1.0  # 1.0 = no viscous damping; all slowdown comes from the friction joints

    lo, hi = wall_bounds(cfg)
    corners = [(lo, lo), (hi, lo), (hi, hi), (lo, hi)]
    for a, b in zip(corners, corners[1:] + corners[:1], strict=True):
        wall = pymunk.Segment(space.static_body, a, b, WALL_RADIUS)
        wall.friction = cfg.contact_friction
        wall.elasticity = cfg.elasticity
        space.add(wall)

    disk = pymunk.Body(cfg.m_disk, pymunk.moment_for_circle(cfg.m_disk, 0.0, cfg.r_disk))
    disk.position = tuple(state.disk_pos)
    disk.velocity = tuple(state.disk_vel)
    disk.angle = state.disk_angle
    disk.angular_velocity = state.disk_ang_vel
    disk_shape = pymunk.Circle(disk, cfg.r_disk)

    pusher = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
    pusher.position = tuple(state.pusher_pos)
    pusher.velocity = tuple(state.pusher_vel)
    pusher_shape = pymunk.Circle(pusher, cfg.r_pusher)

    for shape in (disk_shape, pusher_shape):
        shape.friction = cfg.contact_friction
        shape.elasticity = cfg.elasticity
    space.add(disk, disk_shape, pusher, pusher_shape)

    max_force, max_torque = friction_limits(cfg, mu)
    pivot = pymunk.PivotJoint(space.static_body, disk, (0.0, 0.0), (0.0, 0.0))
    pivot.max_bias = 0.0
    pivot.max_force = max_force
    space.add(pivot)
    if cfg.rotational_friction:
        gear = pymunk.GearJoint(space.static_body, disk, 0.0, 1.0)
        gear.max_bias = 0.0
        gear.max_force = max_torque
        space.add(gear)
    return space, disk, pusher


def simulate(
    cfg: EnvConfig, mu: float, state: BodyState, target: np.ndarray, n_substeps: int | None = None
) -> BodyState:
    """Advance one control step (``cfg.substeps`` physics steps), pusher PD-tracking ``target``."""
    space, disk, pusher = _build_space(cfg, mu, state)
    tx, ty = float(target[0]), float(target[1])
    for _ in range(cfg.substeps if n_substeps is None else n_substeps):
        (px, py), (vx, vy) = pusher.position, pusher.velocity
        vx += (cfg.k_p * (tx - px) - cfg.k_v * vx) * cfg.dt
        vy += (cfg.k_p * (ty - py) - cfg.k_v * vy) * cfg.dt
        pusher.velocity = (vx, vy)
        space.step(cfg.dt)
    return BodyState(
        pusher_pos=np.array(pusher.position, dtype=np.float64),
        pusher_vel=np.array(pusher.velocity, dtype=np.float64),
        disk_pos=np.array(disk.position, dtype=np.float64),
        disk_vel=np.array(disk.velocity, dtype=np.float64),
        disk_angle=float(disk.angle),
        disk_ang_vel=float(disk.angular_velocity),
    )
