import numpy as np
import pytest

from scs.config import load_config
from scs.data.generate import (
    SOURCES,
    generate_dataset,
    nuisance_twin,
    relabel_pairs,
)
from scs.envs import FrictionPush2D
from scs.envs.friction_push import obs_layout
from scs.experts import chunks_from_targets, expert_act, expert_chunk, rollout_expert

CFG = load_config(["condition=c1"])
LAY = obs_layout(CFG.env)
K = CFG.data.chunk_len
NON_PROBE = np.ones(LAY["released"].stop, dtype=bool)
NON_PROBE[LAY["probe_context"]] = False


def rollout(seed, mu, color="red"):
    return rollout_expert(FrictionPush2D(CFG.env), seed, mu, color, CFG.expert)


@pytest.mark.parametrize("mu", ["mu_low", "mu_high"])
def test_nuisance_twin_resimulation_gives_identical_actions(mu):
    red, green = rollout(5, mu, "red"), rollout(5, mu, "green")
    np.testing.assert_array_equal(red.targets, green.targets)
    twin, pairs = nuisance_twin(CFG, red, 0, "green")
    np.testing.assert_array_equal(twin["obs"], green.obs)
    np.testing.assert_array_equal(pairs["act0"], twin["act_chunk"])


@pytest.mark.parametrize("mu", ["mu_low", "mu_high"])
def test_mid_episode_relabel_under_same_friction_matches_rollout(mu):
    traj = rollout(7, mu)
    targets, mask = chunks_from_targets(traj.targets, K)
    for t in range(len(traj.states)):
        cf_targets, cf_mask = expert_chunk(traj.states[t], traj.mu, CFG.env, CFG.expert, K)
        np.testing.assert_array_equal(cf_mask, mask[t])
        np.testing.assert_array_equal(cf_targets, targets[t])


def test_set_state_restores_flags_and_counters():
    traj = rollout(8, "mu_low")
    env = FrictionPush2D(CFG.env)
    released_t = next(t for t, s in enumerate(traj.states) if s.released)
    for t in (released_t - 1, released_t, len(traj.states) - 2):
        env.reset(seed=99, options={"mu": "mu_high", "color": "green"})
        env.set_mu(traj.mu)
        env.set_state(traj.states[t])
        s = env.get_state()
        assert (s.t, s.touched, s.released, s.rest_count) == (
            traj.states[t].t,
            traj.states[t].touched,
            traj.states[t].released,
            traj.states[t].rest_count,
        )
        for k in range(t, len(traj.targets)):
            target = expert_act(env.get_state(), env.mu, CFG.env, CFG.expert)
            np.testing.assert_array_equal(target, traj.targets[k])
            _, _, terminated, truncated, _ = env.step(target)
        assert terminated and not truncated


def test_chunk_padding_and_mask():
    traj = rollout(9, "mu_high")
    last = len(traj.targets) - 1
    targets, mask = expert_chunk(traj.states[last], traj.mu, CFG.env, CFG.expert, K)
    assert mask.tolist() == [True] + [False] * (K - 1)
    np.testing.assert_array_equal(targets, np.repeat(traj.targets[last][None], K, axis=0))
    c_targets, c_mask = chunks_from_targets(traj.targets, K)
    assert c_mask[last - 2].tolist() == [True] * 3 + [False] * (K - 3)
    pad = np.repeat(traj.targets[[last]], K - 3, axis=0)
    np.testing.assert_array_equal(c_targets[last - 2, 3:], pad)


def test_physics_twin_shares_noise():
    low, high = rollout(11, "mu_low"), rollout(11, "mu_high")
    np.testing.assert_array_equal(low.episode.noise.probe_eps, high.episode.noise.probe_eps)
    np.testing.assert_array_equal(low.episode.noise.vel_eps, high.episode.noise.vel_eps)
    np.testing.assert_array_equal(low.episode.start.as_vector(), high.episode.start.as_vector())


@pytest.mark.parametrize("origin", ["mu_low", "mu_high"])
def test_physics_pairs_differ_only_in_probe_and_labels(origin):
    traj = rollout(12, origin)
    cf = rollout(12, "mu_high" if origin == "mu_low" else "mu_low")
    p = relabel_pairs(CFG, traj, cf)
    assert 0 < p["n_kept"] <= p["n_relabeled"] == len(traj.states)
    np.testing.assert_array_equal(p["obs_fact"][:, NON_PROBE], p["obs_cf"][:, NON_PROBE])
    np.testing.assert_array_equal(p["obs_fact"], traj.obs[p["t"]])
    # Counterfactual probe = other friction's true probe + the anchor's reading noise,
    # i.e. exactly what the physics twin observed.
    probe = LAY["probe_context"]
    expected = np.broadcast_to(cf.obs[0, probe], p["obs_cf"][:, probe].shape)
    np.testing.assert_array_equal(p["obs_cf"][:, probe], expected)
    first = np.linalg.norm(p["act_cf"][:, 0] - p["act_fact"][:, 0], axis=-1)
    assert np.all(first > CFG.data.resp_threshold)


def test_generate_small_dataset():
    cfg = load_config(["condition=c1", "data.n_base_episodes=16", "data.pair_frac=0.25"])
    ds = generate_dataset(cfg, n_workers=2)
    pool, m = ds.bc_pool, ds.meta
    assert m["n_anchors"] == 4 and m["expert_success"] == 1.0
    n = len(pool["obs"])
    assert all(len(v) == n for v in pool.values())
    assert set(np.unique(pool["source"])) == set(range(len(SOURCES)))
    pp = ds.physics_pairs
    assert np.all(np.isin(pp["episode_id"], np.flatnonzero(ds.episodes["is_anchor"])))
    # Side 0 is always mu_low: its probe ends farther along (the disk slides farther).
    lo, hi = pp["obs0"][:, LAY["probe_context"]], pp["obsp"][:, LAY["probe_context"]]
    eps = ds.episodes["probe_eps"][pp["episode_id"]]
    assert np.all((lo - eps)[:, -1] > (hi - eps)[:, -1])
    kept = m["physics_pairs_kept"]
    assert kept["mu_low"]["kept"] + kept["mu_high"]["kept"] == len(pp["t"])
    assert np.all(pp["mu0"] == cfg.env.mu_levels["mu_low"])
    assert np.all(pp["mup"] == cfg.env.mu_levels["mu_high"])
    # Stored noise reproduces the observed probe of every base episode.
    _check_probe_noise(cfg, ds)


def test_generate_three_level_dataset():
    cfg = load_config(["condition=c3_rho05", "data.n_base_episodes=24", "data.pair_frac=0.25"])
    ds = generate_dataset(cfg, n_workers=2)
    pp, m = ds.physics_pairs, ds.meta
    assert m["n_anchors"] == 6 and m["expert_success"] == 1.0
    # Two physics twin trajectories per anchor.
    twin_traj = ds.bc_pool["source"] == SOURCES.index("physics_twin_traj")
    assert len(np.unique(ds.bc_pool["episode_id"][twin_traj])) == 6
    mu = cfg.env.mu_levels
    types = {(a, b) for a, b in zip(pp["mu0"].tolist(), pp["mup"].tolist(), strict=True)}
    assert types == {
        (mu["mu_low"], mu["mu_mid"]),
        (mu["mu_mid"], mu["mu_high"]),
        (mu["mu_low"], mu["mu_high"]),
    }
    assert np.all(pp["mu0"] < pp["mup"])
    # Side 0 has the lower friction: its probe ends farther along.
    lo, hi = pp["obs0"][:, LAY["probe_context"]], pp["obsp"][:, LAY["probe_context"]]
    eps = ds.episodes["probe_eps"][pp["episode_id"]]
    assert np.all((lo - eps)[:, -1] > (hi - eps)[:, -1])
    by_type = m["physics_pairs_kept_by_type"]
    assert set(by_type) == {"mu_low-mu_mid", "mu_mid-mu_high", "mu_low-mu_high"}
    assert sum(c["kept"] for c in by_type.values()) == len(pp["t"])
    by_source = m["physics_pairs_kept"]
    assert sum(by_source[x]["kept"] for x in cfg.condition.mu_levels) == len(pp["t"])


def test_timed_pairs_cover_both_friction_trajectories():
    cfg = load_config(
        [
            "env=timed_arrival",
            "condition=c2_rho09",
            "data.n_base_episodes=24",
            "data.pair_frac=0.25",
        ]
    )
    ds = generate_dataset(cfg, n_workers=2)
    kept = ds.meta["physics_pairs_kept"]
    assert ds.meta["expert_success"] == 1.0
    assert kept["mu_low"]["kept"] > 0
    assert kept["mu_high"]["kept"] > 0
    assert kept["total"]["frac"] > 0.35


def _check_probe_noise(cfg, ds):
    env = FrictionPush2D(cfg.env)
    obs, _ = env.reset(seed=int(ds.episodes["seed"][3]), options={"mu": "mu_low", "color": "red"})
    np.testing.assert_allclose(
        obs[LAY["probe_context"]] - env.episode.probe_true, ds.episodes["probe_eps"][3], atol=1e-3
    )
