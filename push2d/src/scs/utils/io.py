"""Paths and file helpers for datasets and runs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from scs.config import Config

DEFAULT_PAIR_FRAC = 0.10


def dataset_dir(cfg: Config) -> Path:
    """``data/<condition>[_pf<pair_frac>]/seed<k>``; suffix only for a non-default pair_frac."""
    name = cfg.condition.name
    if cfg.env.task_mode != "release":
        name = f"{cfg.env.task_mode}__{name}"
    if cfg.data.pair_frac != DEFAULT_PAIR_FRAC:
        name += f"_pf{cfg.data.pair_frac:g}"
    return cfg.abs_path(cfg.data_dir) / name / f"seed{cfg.seed}"


def save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=False))


def load_json(path: Path) -> Any:
    return json.loads(path.read_text())
