import numpy as np
import pytest

from scs.config import load_config
from scs.envs import BodyState, EnvState, FrictionPush2D
from scs.envs.geometry import contact_point
from scs.experts import expert_act, run_expert_episode, timed_push_lead
from scs.experts.scripted import push_lead

CFG = load_config()
ENV, EXPERT = CFG.env, CFG.expert
MU_NAMES = list(ENV.mu_levels)


def _state(disk, disk_vel, pusher, released=False) -> EnvState:
    return EnvState(
        bodies=BodyState(
            pusher_pos=np.asarray(pusher, float),
            pusher_vel=np.zeros(2),
            disk_pos=np.asarray(disk, float),
            disk_vel=np.asarray(disk_vel, float),
        ),
        touched=True,
        released=released,
    )


def test_expert_act_is_pure():
    env = FrictionPush2D(ENV)
    env.reset(seed=4, options={"mu": "mu_low", "color": "red"})
    for _ in range(12):
        s = env.get_state()
        before = s.bodies.as_vector().copy()
        a1 = expert_act(s, env.mu, ENV, EXPERT)
        a2 = expert_act(s, env.mu, ENV, EXPERT)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(s.bodies.as_vector(), before)
        env.step(a1)


@pytest.mark.parametrize("mu_name", MU_NAMES)
def test_expert_succeeds_on_fixed_seeds(mu_name):
    env = FrictionPush2D(ENV)
    for seed in range(20):
        r = run_expert_episode(env, seed, mu_name, "green", EXPERT)
        assert r.success and not r.truncated, (seed, r)


def test_approach_is_speed_limited():
    """After a slippery probe the disk is ~23 px ahead; the target must stay within one lead."""
    env = FrictionPush2D(ENV)
    env.reset(seed=0, options={"mu": "mu_low", "color": "red"})
    s = env.get_state()
    target = expert_act(s, env.mu, ENV, EXPERT)
    assert np.linalg.norm(target - s.pusher_pos) <= push_lead(env.mu, ENV, EXPERT) + 1e-9


def test_cruise_speed_cap_binds_only_at_xlow():
    leads = {name: push_lead(mu, ENV, EXPERT) for name, mu in ENV.mu_levels.items()}
    assert leads["mu_xlow"] < EXPERT.push_lead
    assert all(leads[n] == EXPERT.push_lead for n in MU_NAMES if n != "mu_xlow")


def test_released_holds_retreat_point_on_pusher_side():
    disk, pusher = np.array([300.0, 256.0]), np.array([250.0, 256.0])
    a = expert_act(_state(disk, [50.0, 0.0], pusher, released=True), 0.5, ENV, EXPERT)
    behind = disk - (ENV.r_disk + ENV.r_pusher + EXPERT.retreat_dist) * np.array([1.0, 0.0])
    np.testing.assert_allclose(a, behind)


@pytest.mark.parametrize("mu_name", MU_NAMES)
def test_disk_past_goal_releases_without_flip(mu_name):
    """Disk just past the goal, still touching, not latched: release backwards, never re-push."""
    u0 = np.array([1.0, 0.0])
    disk = np.asarray(ENV.goal) + 0.5 * u0
    pusher = contact_point(disk, u0, ENV) - 1.0 * u0
    s = _state(disk, 40.0 * u0, pusher, released=False)
    a = expert_act(s, ENV.mu_levels[mu_name], ENV, EXPERT)
    assert np.dot(a - pusher, u0) < 0.0


def test_timed_expert_succeeds_and_arrives_in_window():
    cfg = load_config(["env=timed_arrival"])
    env = FrictionPush2D(cfg.env)
    for mu_name in ("mu_low", "mu_high"):
        for seed in range(20):
            result = run_expert_episode(env, seed, mu_name, "red", cfg.expert)
            assert result.success and not result.truncated
            assert abs(result.steps - cfg.env.target_steps) <= cfg.env.target_window


def test_timed_wrong_friction_plan_fails():
    cfg = load_config(["env=timed_arrival"])
    env = FrictionPush2D(cfg.env)
    low, high = cfg.env.mu_levels["mu_low"], cfg.env.mu_levels["mu_high"]
    mismatched = [
        run_expert_episode(env, seed, "mu_low", "red", cfg.expert, assumed_mu=high)
        for seed in range(20)
    ] + [
        run_expert_episode(env, seed, "mu_high", "red", cfg.expert, assumed_mu=low)
        for seed in range(20)
    ]
    assert np.mean([r.success for r in mismatched]) < 0.35


def test_timed_lead_depends_on_friction_before_release():
    cfg = load_config(["env=timed_arrival"])
    env = FrictionPush2D(cfg.env)
    env.reset(seed=3, options={"mu": "mu_low", "color": "red"})
    state = env.get_state()
    d_rem = float(np.linalg.norm(np.asarray(cfg.env.goal) - state.disk_pos))
    low = timed_push_lead(state, d_rem, cfg.env.mu_levels["mu_low"], cfg.env, cfg.expert)
    high = timed_push_lead(state, d_rem, cfg.env.mu_levels["mu_high"], cfg.env, cfg.expert)
    assert abs(low - high) > 1.0
