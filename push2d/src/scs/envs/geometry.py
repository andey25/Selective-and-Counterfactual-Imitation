"""Push-line geometry shared by the probe, the environment and the expert."""

from __future__ import annotations

import numpy as np

from scs.config import EnvConfig


def push_direction(disk_pos: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    """Unit vector from the disk to the goal (+x if the disk is exactly on the goal)."""
    d = np.asarray(cfg.goal) - disk_pos
    n = float(np.hypot(d[0], d[1]))
    return d / n if n > 0.0 else np.array([1.0, 0.0])


def contact_point(disk_pos: np.ndarray, u: np.ndarray, cfg: EnvConfig) -> np.ndarray:
    """Pusher position that touches the back of the disk when pushing along ``u``."""
    return disk_pos - (cfg.r_disk + cfg.r_pusher) * u


def retreat_point(
    pusher_pos: np.ndarray, disk_pos: np.ndarray, retreat_dist: float, cfg: EnvConfig
) -> np.ndarray:
    """Point ``retreat_dist`` beyond contact, on the pusher's side of the disk.

    Uses the disk->pusher direction rather than the disk->goal direction, which flips when the
    disk slides past the goal and would send the pusher through the disk.
    """
    d = pusher_pos - disk_pos
    n = float(np.hypot(d[0], d[1]))
    away = d / n if n > 0.0 else -push_direction(disk_pos, cfg)
    return disk_pos + (cfg.r_disk + cfg.r_pusher + retreat_dist) * away


def in_contact(pusher_pos: np.ndarray, disk_pos: np.ndarray, cfg: EnvConfig) -> bool:
    """Surface gap below ``release_gap``; independent of the push direction (flips at the goal)."""
    dist = float(np.linalg.norm(pusher_pos - disk_pos))
    return dist < cfg.r_disk + cfg.r_pusher + cfg.release_gap
