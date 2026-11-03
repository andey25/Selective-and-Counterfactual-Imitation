"""RGB rendering: debug GIFs now, image observations later (SPEC Section 11)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np

from scs.config import EnvConfig
from scs.envs.physics import BodyState, wall_bounds

BACKGROUND = (245, 245, 240)
WALL = (90, 90, 90)
GOAL = (60, 160, 60)
PUSHER = (70, 70, 80)
TARGET = (200, 120, 0)
TEXT = (20, 20, 20)


def _pt(p: np.ndarray) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))


def render_frame(
    cfg: EnvConfig,
    bodies: BodyState,
    color_rgb: Sequence[float],
    size: int | None = None,
    target: np.ndarray | None = None,
    text: str | None = None,
) -> np.ndarray:
    """Top-down RGB frame (uint8, HxWx3). Image rows follow the pymunk y axis."""
    n = int(cfg.arena_size)
    img = np.full((n, n, 3), BACKGROUND, dtype=np.uint8)
    lo, hi = (int(round(v)) for v in wall_bounds(cfg))
    cv2.rectangle(img, (lo, lo), (hi, hi), WALL, 4)

    goal = np.asarray(cfg.goal)
    cv2.circle(img, _pt(goal), int(cfg.success_tol), GOAL, 2, cv2.LINE_AA)
    cv2.drawMarker(img, _pt(goal), GOAL, cv2.MARKER_CROSS, 16, 2)

    disk_color = tuple(int(round(255 * c)) for c in color_rgb)
    cv2.circle(img, _pt(bodies.disk_pos), int(cfg.r_disk), disk_color, -1, cv2.LINE_AA)
    cv2.circle(img, _pt(bodies.pusher_pos), int(cfg.r_pusher), PUSHER, -1, cv2.LINE_AA)
    if target is not None:
        cv2.drawMarker(img, _pt(target), TARGET, cv2.MARKER_TILTED_CROSS, 12, 2)
    if text:
        for i, line in enumerate(text.split("\n")):
            cv2.putText(
                img, line, (12, 28 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT, 1, cv2.LINE_AA
            )
    if size is not None and size != n:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    return img


def save_gif(frames: Sequence[np.ndarray], path: str | Path, fps: int = 20) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(path, np.stack(frames), duration=1000.0 / fps, loop=0)
