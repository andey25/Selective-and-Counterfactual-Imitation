"""Datasets as device tensors plus per-stream batch samplers (SPEC Sections 5.3, 6.3).

The whole dataset (tens of thousands of small state vectors) fits on the GPU, so batches are draws
from ``torch.Generator`` streams instead of a DataLoader. Each stream (BC, nuisance pairs, physics
pairs) has its own generator derived from the run seed, so the BC batches depend only on the seed
and the pool, never on which losses a method turns on.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from scs.config import Config
from scs.data.generate import SOURCES
from scs.methods.registry import MethodSpec
from scs.utils.io import load_json, load_npz
from scs.utils.normalization import NormStats
from scs.utils.seeding import torch_generator


@dataclass(frozen=True)
class Normalizer:
    obs: NormStats
    act: NormStats  # per chunk entry, shape [K, 2]
    mu: NormStats

    def to_dict(self) -> dict:
        return {"obs": self.obs.to_dict(), "act": self.act.to_dict(), "mu": self.mu.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> Normalizer:
        return cls(*(NormStats.from_dict(d[k]) for k in ("obs", "act", "mu")))

    def tensors(self, device: str | torch.device) -> dict[str, torch.Tensor]:
        def t(x: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(x, dtype=torch.float32, device=device)

        return {
            "obs_mean": t(self.obs.mean),
            "obs_std": t(self.obs.std),
            "act_mean": t(self.act.mean),
            "act_std": t(self.act.std),
            "mu_mean": t(self.mu.mean),
            "mu_std": t(self.mu.std),
        }


@dataclass
class TensorSet:
    """Named, equally long device tensors."""

    data: dict[str, torch.Tensor]

    def __len__(self) -> int:
        return len(next(iter(self.data.values())))

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.data[key]

    def take(self, idx: torch.Tensor) -> dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.data.items()}


@dataclass
class TrainData:
    pool: TensorSet  # obs, mu, act, mask (normalized)
    nuisance: TensorSet | None  # obs0, obsn, mu
    physics: TensorSet | None  # obs0, obsp, mu0, mup, act0, actp, mask0, maskp
    norm: Normalizer


def load_normalizer(ds_dir: Path, cfg: Config) -> Normalizer:
    """Obs/act stats from norm_stats.json; mu stats fit on the base samples of the pool."""
    stats = load_json(ds_dir / "norm_stats.json")
    pool = load_npz(ds_dir / "bc_pool.npz")
    base_mu = pool["mu"][pool["source"] == SOURCES.index("base")]
    return Normalizer(
        obs=NormStats.from_dict(stats["obs"]),
        act=NormStats.from_dict(stats["act"]),
        mu=NormStats.fit(base_mu[:, None]),
    )


def load_train_data(
    ds_dir: Path, cfg: Config, spec: MethodSpec, device: str | torch.device
) -> TrainData:
    """Load one (condition, seed) dataset onto ``device``, normalized, restricted per method."""
    norm = load_normalizer(ds_dir, cfg)
    t = norm.tensors(device)

    def obs(x: np.ndarray) -> torch.Tensor:
        return (torch.as_tensor(x, dtype=torch.float32, device=device) - t["obs_mean"]) / t[
            "obs_std"
        ]

    def act(x: np.ndarray) -> torch.Tensor:
        return (torch.as_tensor(x, dtype=torch.float32, device=device) - t["act_mean"]) / t[
            "act_std"
        ]

    def mu(x: np.ndarray) -> torch.Tensor:
        return ((torch.as_tensor(x, dtype=torch.float32, device=device) - t["mu_mean"]) / t[
            "mu_std"
        ]).reshape(-1)

    def mask(x: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(x, dtype=torch.bool, device=device)

    pool = load_npz(ds_dir / "bc_pool.npz")
    keep = np.ones(len(pool["obs"]), dtype=bool)
    if not spec.use_twin_samples:
        keep = pool["source"] == SOURCES.index("base")
    elif not cfg.train.pool_physics_twins:
        keep = np.isin(pool["source"], [SOURCES.index("base"), SOURCES.index("nuisance_twin")])
    pool_set = TensorSet(
        {
            "obs": obs(pool["obs"][keep]),
            "mu": mu(pool["mu"][keep]),
            "act": act(pool["act_chunk"][keep]),
            "mask": mask(pool["chunk_mask"][keep]),
        }
    )

    episodes = load_npz(ds_dir / "episodes.npz")
    mu_values = np.asarray(list(cfg.env.mu_levels.values()))
    nuisance = physics = None
    nuis = load_npz(ds_dir / "nuisance_pairs.npz")
    if nuis:
        nuisance = TensorSet(
            {
                "obs0": obs(nuis["obs0"]),
                "obsn": obs(nuis["obsn"]),
                "mu": mu(mu_values[episodes["mu_id"][nuis["episode_id"]]]),
            }
        )
    phys = load_npz(ds_dir / "physics_pairs.npz")
    if phys:
        n = len(phys["obs0"])
        if "mu0" in phys:
            mu0, mup = phys["mu0"], phys["mup"]
        else:  # 2-level data written before per-pair frictions were stored
            low, high = sorted(cfg.env.mu_levels[m] for m in cfg.condition.mu_levels)
            mu0, mup = np.full(n, low), np.full(n, high)
        physics = TensorSet(
            {
                "obs0": obs(phys["obs0"]),
                "obsp": obs(phys["obsp"]),
                "mu0": mu(mu0),
                "mup": mu(mup),
                "act0": act(phys["act0"]),
                "actp": act(phys["actp"]),
                "mask0": mask(phys["mask0"]),
                "maskp": mask(phys["maskp"]),
            }
        )
    return TrainData(pool_set, nuisance, physics, norm)


class BatchStream:
    """Uniform index batches (with replacement) from the named stream ``(seed, "batches", name)``."""

    def __init__(self, seed: int, name: str, n: int, batch_size: int, device: str | torch.device):
        self.n, self.batch_size, self.device = n, batch_size, torch.device(device)
        self.gen = torch_generator(seed, "batches", name, device=self.device.type)

    def __call__(self) -> torch.Tensor:
        return torch.randint(
            self.n, (self.batch_size,), generator=self.gen, device=self.device
        )
