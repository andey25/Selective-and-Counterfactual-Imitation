import numpy as np
import pytest

from scs.config import load_config
from scs.data.factors import FactorSpec, correlation_stats

N = 10_000


def spec_for(condition: str) -> FactorSpec:
    return FactorSpec.from_condition(load_config([f"condition={condition}"]).condition)


@pytest.mark.parametrize("condition,rho", [("c2_rho07", 0.7), ("c2_rho09", 0.9)])
def test_correlated_conditional_matches_rho(condition, rho):
    spec = spec_for(condition)
    mus, colors = spec.sample(np.random.default_rng(0), N)
    stats = correlation_stats(mus, colors, spec)
    assert abs(stats["p_c0_given_mu0"] - rho) < 0.02
    assert abs(stats["p_c1_given_mu1"] - rho) < 0.02
    assert abs(np.mean([m == spec.mu_levels[0] for m in mus]) - 0.5) < 0.02


def test_reversed_flips_the_correlation():
    spec = spec_for("c2_rho09").reversed()
    mus, colors = spec.sample(np.random.default_rng(1), N)
    assert abs(correlation_stats(mus, colors, spec)["p_c0_given_mu0"] - 0.1) < 0.02


def test_independent_condition():
    spec = spec_for("c1")
    mus, colors = spec.sample(np.random.default_rng(2), N)
    stats = correlation_stats(mus, colors, spec)
    assert abs(stats["phi"]) < 0.03
    assert abs(stats["p_c0_given_mu0"] - 0.5) < 0.02


def test_fixed_mu_condition():
    spec = spec_for("c0")
    mus, colors = spec.sample(np.random.default_rng(3), 1000)
    assert set(mus) == {"mu_mid"}
    assert set(colors) == {"red", "green"}


def test_val_episodes_are_disjoint_from_test():
    from scs.data.splits import episode_seeds, split_episodes

    test, val = set(episode_seeds(200, "test")), set(episode_seeds(200, "val"))
    assert len(test) == len(val) == 200 and not test & val
    cfg = load_config(["condition=c2_rho09"])
    for split in ("id", "reversed"):
        a, b = split_episodes(cfg, split, "test"), split_episodes(cfg, split, "val")
        assert [e[1:] for e in a] != [e[1:] for e in b]  # factors drawn from separate streams
    assert {c for _, _, c in split_episodes(cfg, "unseen_color", "val")} == {"blue"}


def test_three_level_rule():
    spec = spec_for("c3_rho09")
    mus, colors = spec.sample(np.random.default_rng(5), 3 * N)
    p = correlation_stats(mus, colors, spec)["p_c0_given_mu"]
    assert abs(p["mu_low"] - 0.9) < 0.02 and abs(p["mu_high"] - 0.1) < 0.02
    assert abs(p["mu_mid"] - 0.5) < 0.02
    assert all(abs(np.mean([m == x for m in mus]) - 1 / 3) < 0.02 for x in spec.mu_levels)
    rev = spec.reversed()
    mus, colors = rev.sample(np.random.default_rng(6), 3 * N)
    p = correlation_stats(mus, colors, rev)["p_c0_given_mu"]
    assert abs(p["mu_low"] - 0.1) < 0.02 and abs(p["mu_high"] - 0.9) < 0.02
    assert abs(p["mu_mid"] - 0.5) < 0.02


def test_two_level_sampling_unchanged():
    """The C3 generalization keeps the original 2-level draw: agree = u < rho."""
    spec = spec_for("c2_rho09")
    mus, colors = spec.sample(np.random.default_rng(7), 1000)
    rng = np.random.default_rng(7)
    mu_idx = rng.integers(2, size=1000)
    agree = rng.random(1000) < 0.9
    color_idx = np.where(agree, mu_idx, 1 - mu_idx)
    assert mus == [spec.mu_levels[i] for i in mu_idx]
    assert colors == [spec.colors[i] for i in color_idx]


def test_c3_interp_split():
    from scs.data.splits import split_episodes, split_names

    cfg = load_config(["condition=c3_rho09"])
    assert split_names(cfg.condition) == [
        "id", "unseen_color", "balanced", "reversed", "interp", "extrap"
    ]  # fmt: skip
    assert {m for _, m, _ in split_episodes(cfg, "interp")} == {"mu_lowmid", "mu_midhigh"}
    c2 = load_config(["condition=c2_rho09"])
    assert {m for _, m, _ in split_episodes(c2, "interp")} == {"mu_mid"}


def test_same_stream_gives_same_mu_sequence_across_rho():
    a, _ = spec_for("c1").sample(np.random.default_rng(4), 500)
    b, _ = spec_for("c2_rho09").sample(np.random.default_rng(4), 500)
    assert a == b
