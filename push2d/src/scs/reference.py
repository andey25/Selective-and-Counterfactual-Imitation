"""Ideal-policy reference: best possible mu_low vs mu_high classification from the observation.

The noise-free probes of the two frictions are fixed points ``‖Δ‖`` apart, and the probe noise is
i.i.d. Gaussian per reading. With ``s = ‖Δ‖ / sigma_read`` the probe log-likelihood ratio is
N(±s²/2, s²), so:

- probe only:     accuracy = Φ(s/2) on every split;
- probe + color, knowing the training ρ (prior log-odds c = log(ρ / (1 − ρ)) toward the friction
  that goes with the color): accuracy = q Φ(s/2 + c/s) + (1 − q) Φ(s/2 − c/s), where
  q = P(color agrees with friction) on the split: ρ on id, 0.5 on balanced, 1 − ρ on reversed.

These bound how well friction can be read, not success rates.
"""

from __future__ import annotations

import math

import numpy as np

from scs.config import Config, load_config
from scs.envs import FrictionPush2D

REFERENCE_CONDITIONS = ("c1", "c2_rho07", "c2_rho09")
SPLIT_AGREE = {
    "id": lambda rho: rho,
    "balanced": lambda rho: 0.5,
    "reversed": lambda rho: 1.0 - rho,
}


def phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def probe_templates(cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    """Noise-free probes (identical for every seed) under mu_low and mu_high."""
    env = FrictionPush2D(cfg.env)
    out = []
    for mu in ("mu_low", "mu_high"):
        env.reset(seed=0, options={"mu": mu, "color": "red"})
        out.append(env.episode.probe_true)
    return out[0], out[1]


def bayes_accuracy(dist: float, sigma: float, rho: float, agree: float) -> dict[str, float]:
    if sigma == 0:
        return {"probe_only": 1.0, "probe_color": 1.0}
    s = dist / sigma
    c = math.log(rho / (1.0 - rho))
    return {
        "probe_only": phi(s / 2),
        "probe_color": agree * phi(s / 2 + c / s) + (1 - agree) * phi(s / 2 - c / s),
    }


def condition_splits(rho: float | None) -> tuple[str, ...]:
    return ("balanced",) if rho is None else tuple(SPLIT_AGREE)


def reference_rows(cfg: Config, sigma: float | None = None) -> list[dict]:
    """Analytic rows (condition, split, probe_only, probe_color) at ``sigma`` (default: config)."""
    sigma = cfg.env.sigma_read if sigma is None else sigma
    low, high = probe_templates(cfg)
    dist = float(np.linalg.norm(high - low))
    rows = []
    for name in REFERENCE_CONDITIONS:
        rho = load_config([f"condition={name}"]).condition.rho
        for split in condition_splits(rho):
            r = 0.5 if rho is None else rho
            acc = bayes_accuracy(dist, sigma, r, SPLIT_AGREE[split](r))
            rows.append({"sigma_read": sigma, "condition": name, "rho": rho, "split": split, **acc})
    return rows
