from dataclasses import replace

import numpy as np
import pytest

from scs.config import load_config
from scs.envs import BodyState, EnvState, FrictionPush2D, obs_dim, simulate, step_state
from scs.envs.friction_push import obs_layout, sample_initial_state
from scs.envs.geometry import contact_point, push_direction, retreat_point
from scs.envs.physics import WALL_RADIUS, friction_limits, wall_bounds
from scs.utils.seeding import np_rng

CFG = load_config().env
MU_NAMES = list(CFG.mu_levels)


def _sliding_disk(v: float) -> BodyState:
    """Disk at (100, 256) moving +x at v px/s; pusher parked far away."""
    return BodyState(
        pusher_pos=np.array([30.0, 100.0]),
        pusher_vel=np.zeros(2),
        disk_pos=np.array([100.0, 256.0]),
        disk_vel=np.array([v, 0.0]),
    )


def _slide(mu: float, v: float) -> float:
    s = _sliding_disk(v)
    for _ in range(400):
        if not np.any(s.disk_vel):
            break
        s = simulate(CFG, mu, s, s.pusher_pos)
    assert not np.any(s.disk_vel), "disk never came to rest"
    return float(s.disk_pos[0] - 100.0)


@pytest.mark.parametrize("mu_name", MU_NAMES)
def test_slide_distance_matches_coulomb(mu_name):
    """pymunk PivotJoint/GearJoint floor friction gives v^2 / (2 mu g) within 5% from 120 px/s."""
    mu, v = CFG.mu_levels[mu_name], 120.0
    pred = v**2 / (2 * mu * CFG.g)
    slide = _slide(mu, v)
    assert slide == pytest.approx(pred, rel=0.05)
    # The residual is the semi-implicit Euler offset of half a physics step of travel.
    assert slide == pytest.approx(pred + v * CFG.dt / 2, abs=0.05)


def test_rotational_friction_stops_spin():
    mu, w0 = CFG.mu_levels["mu_high"], 5.0
    s = BodyState(
        pusher_pos=np.array([30.0, 100.0]),
        pusher_vel=np.zeros(2),
        disk_pos=np.array([256.0, 256.0]),
        disk_vel=np.zeros(2),
        disk_ang_vel=w0,
    )
    inertia = CFG.m_disk * CFG.r_disk**2 / 2
    t_stop = w0 / (friction_limits(CFG, mu)[1] / inertia)
    n = 0
    while s.disk_ang_vel != 0.0 and n < 1000:
        s = simulate(CFG, mu, s, s.pusher_pos, n_substeps=1)
        n += 1
    assert n * CFG.dt == pytest.approx(t_stop, abs=2 * CFG.dt)
    np.testing.assert_allclose(s.disk_pos, [256.0, 256.0], atol=1e-9)


@pytest.mark.parametrize("mu_name", MU_NAMES)
def test_static_friction_holds(mu_name):
    s = _sliding_disk(0.0)
    for _ in range(100):
        s = simulate(CFG, CFG.mu_levels[mu_name], s, s.pusher_pos)
    np.testing.assert_allclose(s.disk_pos, [100.0, 256.0], atol=1e-9)
    np.testing.assert_allclose(s.disk_vel, 0.0, atol=1e-9)


def _push_target(state: EnvState) -> np.ndarray:
    u = push_direction(state.disk_pos, CFG)
    return contact_point(state.disk_pos, u, CFG) + 24.0 * u


def _release_target(state: EnvState) -> np.ndarray:
    return retreat_point(state.pusher_pos, state.disk_pos, 40.0, CFG)


def test_set_state_then_step_is_deterministic():
    env = FrictionPush2D(CFG)
    env.reset(seed=3, options={"mu": "mu_low", "color": "red"})
    for _ in range(5):
        env.step(_push_target(env.get_state()))
    saved = env.get_state()

    def rollout() -> list[np.ndarray]:
        out = []
        for k in range(8):
            s = env.get_state()
            env.step(_push_target(s) if k < 3 else _release_target(s))
            out.append(env.get_state().bodies.as_vector())
        return out

    first = rollout()
    env.set_state(saved)
    second = rollout()
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
    # The env transition is exactly the pure function step_state.
    pure = step_state(CFG, env.mu, saved, _push_target(saved)).bodies.as_vector()
    env.set_state(saved)
    env.step(_push_target(saved))
    np.testing.assert_array_equal(env.get_state().bodies.as_vector(), pure)


@pytest.mark.parametrize("mu_name", MU_NAMES)
def test_disk_at_rest_after_probe(mu_name):
    env = FrictionPush2D(CFG)
    for seed in range(5):
        env.reset(seed=seed, options={"mu": mu_name, "color": "green"})
        s = env.get_state()
        assert np.linalg.norm(s.disk_vel) < CFG.v_rest
        np.testing.assert_array_equal(s.pusher_vel, 0.0)
        assert not s.released and s.t == 0


def test_probe_orders_friction_levels():
    env = FrictionPush2D(CFG)
    finals = []
    for mu_name in sorted(MU_NAMES, key=CFG.mu_levels.get):
        env.reset(seed=7, options={"mu": mu_name, "color": "red"})
        finals.append(env.episode.probe_true[-1])
    assert all(a > b for a, b in zip(finals[:-1], finals[1:], strict=True))


def test_start_states_fit_inside_walls():
    lo, hi = wall_bounds(CFG)
    rng = np_rng(0, "test_starts")
    for _ in range(2000):
        s = sample_initial_state(CFG, rng)
        for pos, r in ((s.disk_pos, CFG.r_disk), (s.pusher_pos, CFG.r_pusher)):
            assert np.all(pos - r > lo + WALL_RADIUS) and np.all(pos + r < hi - WALL_RADIUS)


def test_twins_share_start_and_noise():
    env = FrictionPush2D(CFG)
    env.reset(seed=11, options={"mu": "mu_low", "color": "red"})
    a = env.episode
    env.reset(seed=11, options={"mu": "mu_high", "color": "green"})
    b = env.episode
    np.testing.assert_array_equal(a.start.as_vector(), b.start.as_vector())
    assert a.noise.gain == b.noise.gain
    np.testing.assert_array_equal(a.noise.probe_eps, b.noise.probe_eps)
    np.testing.assert_array_equal(a.noise.vel_eps, b.noise.vel_eps)
    assert not np.allclose(a.probe_true, b.probe_true)


def test_observation_layout_and_noise():
    cfg = load_config(["env.sigma_gain=0", "env.sigma_read=0", "env.sigma_vel=0"]).env
    env = FrictionPush2D(cfg)
    obs, _ = env.reset(seed=1, options={"mu": "mu_mid", "color": "blue"})
    lay = obs_layout(cfg)
    assert obs.shape == (54,) and obs.dtype == np.float32
    s = env.get_state()
    np.testing.assert_allclose(obs[lay["disk_pos"]], s.disk_pos, rtol=1e-6)
    np.testing.assert_allclose(obs[lay["goal_pos"]], cfg.goal)
    np.testing.assert_allclose(obs[lay["color_rgb"]], cfg.colors["blue"])
    np.testing.assert_allclose(obs[lay["probe_context"]], env.episode.probe_true, rtol=1e-6)
    assert obs[lay["released"]][0] == 0.0

    noisy = FrictionPush2D(CFG)
    obs_n, _ = noisy.reset(seed=1, options={"mu": "mu_mid", "color": "blue"})
    ep = noisy.episode
    expected = ep.noise.gain * ep.probe_true + ep.noise.probe_eps
    np.testing.assert_allclose(obs_n[lay["probe_context"]], expected, rtol=1e-6)


def test_timed_observation_exposes_control_phase_without_changing_release_dimension():
    timed = load_config(["env=timed_arrival"]).env
    assert obs_dim(CFG) == 54
    assert obs_dim(timed) == 55
    env = FrictionPush2D(timed)
    env.reset(seed=7, options={"mu": "mu_low", "color": "red"})
    env.set_state(replace(env.get_state(), t=17))
    obs = env._obs()
    np.testing.assert_allclose(obs[obs_layout(timed)["control_time"]], [17 / timed.max_steps])


@pytest.mark.parametrize("mu_name", ["mu_low", "mu_high"])
def test_pushing_past_goal_keeps_contact(mu_name):
    """in_contact must not flip when the disk crosses the goal while the pusher is still on it."""
    u0 = np.array([1.0, 0.0])
    goal = np.asarray(CFG.goal)
    disk = goal - 30.0 * u0
    state = EnvState(
        bodies=BodyState(
            pusher_pos=contact_point(disk, u0, CFG),
            pusher_vel=np.zeros(2),
            disk_pos=disk,
            disk_vel=np.zeros(2),
        )
    )
    mu = CFG.mu_levels[mu_name]
    for _ in range(25):
        state = step_state(CFG, mu, state, contact_point(state.disk_pos, u0, CFG) + 24.0 * u0)
        assert state.touched and not state.released
    assert state.disk_pos[0] > goal[0] + 50.0


@pytest.mark.parametrize("mu_name", ["mu_low", "mu_high"])
def test_release_latches_and_episode_terminates(mu_name):
    env = FrictionPush2D(CFG)
    obs, info = env.reset(seed=5, options={"mu": mu_name, "color": "red"})
    lay = obs_layout(CFG)
    released_seen, terminated, truncated = [], False, False
    while not (terminated or truncated):
        s = env.get_state()
        target = _push_target(s) if s.t < 15 else _release_target(s)
        obs, _, terminated, truncated, info = env.step(target)
        released_seen.append(info["released"])
        assert obs[lay["released"]][0] == float(info["released"])
    assert terminated and not truncated
    first = released_seen.index(True)
    assert first >= 15 and all(released_seen[first:])
    assert np.linalg.norm(env.get_state().disk_vel) < CFG.v_rest
