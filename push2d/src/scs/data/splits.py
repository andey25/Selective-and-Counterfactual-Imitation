"""Evaluation splits (SPEC Section 7.1), in two phases: ``test`` and ``val``.

Within a phase, every split uses the same initial-state seeds (fixed, shared by all methods and run
seeds), so splits differ only in their factors. ``val`` has the same split types as ``test`` but
its own seed and factor streams, so its initial states are disjoint from the test episodes. All
tuning (λ weights, ``sigma_read``) uses ``val`` only.
"""

from __future__ import annotations

from scs.config import Config, ConditionConfig
from scs.data.factors import FactorSpec
from scs.utils.seeding import derive_seed, np_rng

EVAL_SEED = 7_000_007
UNSEEN_COLOR = "blue"
PHASES = ("test", "val")


def split_names(cond: ConditionConfig) -> list[str]:
    if cond.fixed_mu is not None:
        return ["id", "unseen_color"]
    if cond.rho is None:  # C1: id, balanced and reversed coincide
        return ["balanced", "unseen_color", "interp", "extrap"]
    return ["id", "unseen_color", "balanced", "reversed", "interp", "extrap"]


def split_spec(cond: ConditionConfig, name: str) -> FactorSpec:
    train = FactorSpec.from_condition(cond)
    if name == "id":
        return train
    if name == "balanced":
        return FactorSpec(list(cond.mu_levels), list(cond.colors), None)
    if name == "reversed":
        return train.reversed()
    if name == "interp":
        levels = list(cond.interp_levels)
        fixed = levels[0] if len(levels) == 1 else None
        return FactorSpec(levels, list(cond.colors), None, fixed_mu=fixed)
    if name == "extrap":
        return FactorSpec(["mu_xlow", "mu_xhigh"], list(cond.colors), None)
    raise ValueError(f"unknown split {name!r}")


def _stream(phase: str, *keys: str) -> tuple[str, ...]:
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, got {phase!r}")
    return keys if phase == "test" else ("val", *keys)


def episode_seeds(n: int, phase: str = "test") -> list[int]:
    return [derive_seed(EVAL_SEED, *_stream(phase, "episode"), i) for i in range(n)]


def split_episodes(cfg: Config, name: str, phase: str = "test") -> list[tuple[int, str, str]]:
    """(env seed, mu name, color name) for each of the split's ``n_eval_episodes`` episodes."""
    n = cfg.data.n_eval_episodes
    rng = np_rng(EVAL_SEED, *_stream(phase, "split_factors", name))
    if name == "unseen_color":
        mus, _ = split_spec(cfg.condition, "id").sample(rng, n)
        colors = [UNSEEN_COLOR] * n
    else:
        mus, colors = split_spec(cfg.condition, name).sample(rng, n)
    seeds = episode_seeds(n, phase)
    return [(seeds[i], mus[i], colors[i]) for i in range(n)]
