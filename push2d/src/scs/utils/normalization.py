"""Observation/action normalization (the only place units are rescaled; SPEC Section 5.3)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MIN_STD = 1e-6


@dataclass(frozen=True)
class NormStats:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray, axis: int = 0) -> NormStats:
        """Per-feature stats. Features with std < 1e-6 get std = 1, so they are only centered."""
        x = np.asarray(x, dtype=np.float64)
        std = x.std(axis=axis)
        return cls(mean=x.mean(axis=axis), std=np.where(std < MIN_STD, 1.0, std))

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def denormalize(self, x: np.ndarray) -> np.ndarray:
        return x * self.std + self.mean

    def to_dict(self) -> dict[str, list]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict[str, list]) -> NormStats:
        return cls(mean=np.asarray(d["mean"]), std=np.asarray(d["std"]))
