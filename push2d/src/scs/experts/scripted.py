"""Scripted expert (SPEC Section 3) and rollout helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from scs.config import EnvConfig, ExpertConfig
from scs.envs.friction_push import EnvState, Episode, FrictionPush2D, is_terminal, step_state
from scs.envs.geometry import contact_point, push_direction, retreat_point


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 0.0 else fallback


def push_lead(mu: float, env_cfg: EnvConfig, cfg: ExpertConfig) -> float:
    """Target lead (px) for the cruise speed: nominal push speed, capped at sqrt(2 mu g R).

    The cap keeps the release distance below ``max_release_dist`` (R), so even on the slipperiest
    floor the disk reaches a constant cruise speed before the release point.
    """
    v_nominal = env_cfg.k_p * cfg.push_lead / env_cfg.k_v
    v_cap = np.sqrt(2.0 * mu * env_cfg.g * cfg.max_release_dist)
    return cfg.push_lead * min(1.0, v_cap / v_nominal)


def timed_push_lead(
    state: EnvState,
    d_rem: float,
    mu: float,
    env_cfg: EnvConfig,
    cfg: ExpertConfig,
) -> float:
    """Lead required to reach the goal and coast to rest near ``target_steps``.

    Under one-dimensional Coulomb deceleration ``a = mu g``, a body cruising at speed ``v``
    for the remaining push distance and then coasting to rest covers distance ``D`` in

        T = D / v + v / (2 a).

    The smaller quadratic root gives the slow, controllable cruise speed. If the requested
    arrival time is physically infeasible, the time-optimal speed ``sqrt(2 a D)`` is used. The
    position-controller lead is converted from speed using its steady-state relation
    ``v = k_p * lead / k_v``. Recomputing this value at every step supplies feedback for approach
    transients and makes friction affect actions throughout the successful trajectory.
    """
    distance = max(d_rem, 0.0)
    if distance == 0.0:
        return 0.0
    remaining = max((env_cfg.target_steps - state.t) * env_cfg.control_dt, env_cfg.control_dt)
    decel = mu * env_cfg.g
    at = decel * remaining
    disc = at * at - 2.0 * decel * distance
    speed = at - np.sqrt(disc) if disc >= 0.0 else np.sqrt(2.0 * decel * distance)
    lead = speed * env_cfg.k_v / env_cfg.k_p
    return float(np.clip(lead, 1.0, cfg.push_lead))


def expert_act(state: EnvState, mu: float, env_cfg: EnvConfig, cfg: ExpertConfig) -> np.ndarray:
    """Absolute pusher target (px). Pure: depends only on (state, mu, configs).

    PUSH: track ``contact + lead*u`` with the target at most ``lead`` from the pusher, so the
    pusher approaches and pushes at cruise speed. RELEASE once a disk released now would stop at
    the goal, then hold ``retreat_point``. Remaining distance and speed are measured along the
    pusher->disk direction, which (unlike disk->goal) does not flip when the disk passes the goal.
    The only history used is the env's latched ``released`` flag.
    """
    disk, pusher = state.disk_pos, state.pusher_pos
    u = push_direction(disk, env_cfg)
    w = _unit(disk - pusher, u)
    d_rem = float(np.dot(np.asarray(env_cfg.goal) - disk, w))  # < 0 once past the goal
    speed = max(float(np.dot(state.disk_vel, w)), 0.0)
    d_stop = speed**2 / (2.0 * mu * env_cfg.g)
    if state.released or d_stop >= d_rem - cfg.release_margin:
        return retreat_point(pusher, disk, cfg.retreat_dist, env_cfg)
    lead = (
        timed_push_lead(state, d_rem, mu, env_cfg, cfg)
        if env_cfg.task_mode == "timed_arrival"
        else push_lead(mu, env_cfg, cfg)
    )
    step = contact_point(disk, u, env_cfg) + lead * u - pusher
    n = float(np.hypot(step[0], step[1]))
    return pusher + (step * (lead / n) if n > lead else step)


def expert_chunk(
    state: EnvState, mu: float, env_cfg: EnvConfig, cfg: ExpertConfig, chunk_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Relabel ``state`` under friction ``mu``: absolute targets [K, 2] and mask [K].

    Rolls the expert forward with the pure transition; stops at termination or ``max_steps`` and
    pads by repeating the last target (mask 0). Under the episode's own friction this reproduces
    the recorded chunk exactly, because ``state`` holds everything the expert and termination use.
    """
    targets = np.empty((chunk_len, 2))
    mask = np.zeros(chunk_len, dtype=bool)
    s = state
    for k in range(chunk_len):
        if k > 0 and (is_terminal(env_cfg, s) or s.t >= env_cfg.max_steps):
            targets[k:] = targets[k - 1]
            break
        targets[k] = expert_act(s, mu, env_cfg, cfg)
        mask[k] = True
        s = step_state(env_cfg, mu, s, targets[k])
    return targets, mask


def chunks_from_targets(targets: np.ndarray, chunk_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Chunks [T, K, 2] of recorded absolute targets (padded with the last one) and mask [T, K]."""
    steps = np.arange(len(targets))[:, None] + np.arange(chunk_len)[None, :]
    return targets[np.minimum(steps, len(targets) - 1)], steps < len(targets)


@dataclass(frozen=True, eq=False)
class Trajectory:
    """One expert episode: per control step, the state and obs before acting, and the target."""

    episode: Episode
    mu: float
    states: list[EnvState]
    obs: np.ndarray  # [T, obs_dim]
    targets: np.ndarray  # [T, 2] absolute px
    success: bool
    truncated: bool

    @property
    def pusher_pos(self) -> np.ndarray:
        return np.stack([s.pusher_pos for s in self.states])


def rollout_expert(
    env: FrictionPush2D, seed: int, mu_name: str, color: str, cfg: ExpertConfig
) -> Trajectory:
    """Reset (probe included) and record the expert until termination or truncation."""
    obs, _ = env.reset(seed=seed, options={"mu": mu_name, "color": color})
    states, all_obs, targets = [], [], []
    while True:
        s = env.get_state()
        target = expert_act(s, env.mu, env.cfg, cfg)
        states.append(s)
        all_obs.append(obs)
        targets.append(target)
        obs, _, terminated, truncated, info = env.step(target)
        if terminated or truncated:
            return Trajectory(
                episode=env.episode,
                mu=env.mu,
                states=states,
                obs=np.stack(all_obs),
                targets=np.stack(targets),
                success=info["is_success"],
                truncated=truncated,
            )


@dataclass(frozen=True)
class EpisodeResult:
    success: bool
    truncated: bool
    final_err: float  # disk-goal distance at the end, px
    signed_err: float  # along the initial push line; > 0 overshoot, < 0 stopped short
    steps: int


def run_expert_episode(
    env: FrictionPush2D,
    seed: int,
    mu_name: str,
    color: str,
    cfg: ExpertConfig,
    assumed_mu: float | None = None,
) -> EpisodeResult:
    """Reset and roll out the expert to the end. ``assumed_mu`` gives a mismatched expert (G2a)."""
    env.reset(seed=seed, options={"mu": mu_name, "color": color})
    mu = env.mu if assumed_mu is None else assumed_mu
    while True:
        target = expert_act(env.get_state(), mu, env.cfg, cfg)
        _, _, terminated, truncated, info = env.step(target)
        if terminated or truncated:
            return EpisodeResult(
                success=info["is_success"],
                truncated=truncated,
                final_err=info["dist"],
                signed_err=info["signed_err"],
                steps=info["t"],
            )
