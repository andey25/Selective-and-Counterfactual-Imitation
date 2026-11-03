"""Factor (friction, color) sampling with a controllable color-friction correlation (SPEC Section 4)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from scs.config import ConditionConfig


@dataclass(frozen=True)
class FactorSpec:
    mu_levels: list[str]  # e.g. ["mu_low", "mu_high"], ordered by friction
    colors: list[str]  # e.g. ["red", "green"]
    # None = independent; else P(colors[0] | mu[0]) = P(colors[1] | mu[-1]) = rho, and any middle
    # level (C3) gets either color with probability 0.5.
    rho: float | None
    fixed_mu: str | None = None  # C0 only

    def __post_init__(self) -> None:
        if self.rho is not None and (len(self.mu_levels) < 2 or len(self.colors) != 2):
            raise ValueError("rho needs at least two mu levels and exactly two colors")

    @classmethod
    def from_condition(cls, cond: ConditionConfig) -> FactorSpec:
        return cls(list(cond.mu_levels), list(cond.colors), cond.rho, cond.fixed_mu)

    def reversed(self) -> FactorSpec:
        """Same marginals, correlation flipped: P(colors[1] | mu[0]) = rho."""
        if self.rho is None:
            raise ValueError("reversing needs a correlated spec")
        return replace(self, rho=1.0 - self.rho)

    def sample(self, rng: np.random.Generator, n: int) -> tuple[list[str], list[str]]:
        """Draw ``n`` (mu, color) name pairs."""
        if self.fixed_mu is not None:
            mu_idx = np.zeros(n, dtype=int)
            mu_names = [self.fixed_mu]
        else:
            mu_idx = rng.integers(len(self.mu_levels), size=n)
            mu_names = self.mu_levels
        if self.rho is None:
            color_idx = rng.integers(len(self.colors), size=n)
        else:
            u = rng.random(n)
            target = np.where(mu_idx == 0, 0, 1)
            color_idx = np.where(u < self.rho, target, 1 - target)
            middle = (mu_idx > 0) & (mu_idx < len(self.mu_levels) - 1)
            color_idx = np.where(middle, (u >= 0.5).astype(int), color_idx)
        return [mu_names[i] for i in mu_idx], [self.colors[i] for i in color_idx]


def correlation_stats(mus: list[str], colors: list[str], spec: FactorSpec) -> dict[str, Any]:
    """Color-friction association of a sample: phi coefficient and P(color | mu) for the 2x2 case;
    P(colors[0] | mu) per level otherwise."""
    if len(spec.colors) == 2 and len(spec.mu_levels) > 2 and mus:
        m, c = np.array(mus), np.array(colors) == spec.colors[0]
        return {
            "phi": None,
            "p_c0_given_mu": {
                x: float(c[m == x].mean()) if np.any(m == x) else None for x in spec.mu_levels
            },
        }
    if len(spec.mu_levels) != 2 or len(spec.colors) != 2 or not mus:
        return {"phi": None, "p_c0_given_mu0": None, "p_c1_given_mu1": None}
    m = np.array([x == spec.mu_levels[0] for x in mus])
    c = np.array([x == spec.colors[0] for x in colors])
    n11, n10 = np.sum(m & c), np.sum(m & ~c)
    n01, n00 = np.sum(~m & c), np.sum(~m & ~c)
    denom = np.sqrt(float((n11 + n10) * (n01 + n00) * (n11 + n01) * (n10 + n00)))
    return {
        "phi": float((n11 * n00 - n10 * n01) / denom) if denom > 0 else None,
        "p_c0_given_mu0": float(n11 / max(n11 + n10, 1)),
        "p_c1_given_mu1": float(n00 / max(n01 + n00, 1)),
    }
