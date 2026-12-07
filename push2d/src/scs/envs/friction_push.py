"""FrictionPush2D: push a disk to the goal and let it slide to a stop (SPEC Section 2)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np

from scs.config import EnvConfig
from scs.envs.geometry import in_contact, push_direction
from scs.envs.physics import BodyState, simulate
from scs.envs.probe import run_probe
from scs.envs.render import render_frame
from scs.utils.seeding import np_rng


def obs_layout(cfg: EnvConfig) -> dict[str, slice]:
    """Slices of each observation field (SPEC Section 2.3)."""
    sizes = [
        ("pusher_pos", 2),
        ("pusher_vel", 2),
        ("disk_pos", 2),
        ("disk_vel", 2),
        ("goal_pos", 2),
        ("color_rgb", 3),
        ("probe_context", cfg.probe_len),
        # The timed-arrival expert depends on the remaining horizon. Expose phase to keep that
        # imitation problem Markov; the release task retains its original observation dimension.
        ("control_time", int(cfg.task_mode == "timed_arrival")),
        ("released", 1),
    ]
    layout, start = {}, 0
    for name, size in sizes:
        layout[name] = slice(start, start + size)
        start += size
    return layout


def obs_dim(cfg: EnvConfig) -> int:
    return obs_layout(cfg)["released"].stop


@dataclass(frozen=True, eq=False)
class EnvState:
    """Full environment state during the control phase: bodies plus the contact/release flags."""

    bodies: BodyState
    t: int = 0  # control steps taken
    touched: bool = False  # pusher has been in contact during the control phase
    released: bool = False  # latched: was in contact earlier, and then was not
    rest_count: int = 0  # consecutive control steps with disk speed < v_rest

    @property
    def disk_pos(self) -> np.ndarray:
        return self.bodies.disk_pos

    @property
    def disk_vel(self) -> np.ndarray:
        return self.bodies.disk_vel

    @property
    def pusher_pos(self) -> np.ndarray:
        return self.bodies.pusher_pos

    @property
    def pusher_vel(self) -> np.ndarray:
        return self.bodies.pusher_vel


@dataclass(frozen=True, eq=False)
class EpisodeNoise:
    """Observation noise for one episode. Shared by an anchor and all of its twins."""

    gain: float  # probe gain g ~ LogNormal(0, sigma_gain)
    probe_eps: np.ndarray  # [probe_len] per-reading probe noise, px
    vel_eps: np.ndarray  # [max_steps + 1, 4] velocity noise for the observation at step t, px/s

    @classmethod
    def sample(cls, cfg: EnvConfig, rng: np.random.Generator) -> EpisodeNoise:
        # Draw standard normals and scale them, so changing a sigma never shifts the other draws.
        z_gain = rng.standard_normal()
        z_probe = rng.standard_normal(cfg.probe_len)
        z_vel = rng.standard_normal((cfg.max_steps + 1, 4))
        return cls(
            gain=float(np.exp(cfg.sigma_gain * z_gain)),
            probe_eps=cfg.sigma_read * z_probe,
            vel_eps=cfg.sigma_vel * z_vel,
        )

    def probe_obs(self, probe_true: np.ndarray) -> np.ndarray:
        return self.gain * probe_true + self.probe_eps


@dataclass(frozen=True, eq=False)
class Episode:
    """Everything fixed at reset: seed, factors, start, probe and noise."""

    seed: int
    mu_name: str
    color_name: str
    u0: np.ndarray  # initial disk->goal direction (= probe direction)
    start: BodyState
    probe_true: np.ndarray
    probe_trace: list[BodyState]
    noise: EpisodeNoise


def sample_initial_state(cfg: EnvConfig, rng: np.random.Generator) -> BodyState:
    """Disk at rest 150-190 px from the goal in a random direction, pusher 2 px behind it."""
    theta = rng.uniform(0.0, 2.0 * np.pi)
    dist = rng.uniform(*cfg.start_dist)
    outward = np.array([np.cos(theta), np.sin(theta)])
    disk = np.asarray(cfg.goal) + dist * outward
    pusher = disk + (cfg.r_disk + cfg.r_pusher + cfg.start_gap) * outward
    return BodyState(pusher_pos=pusher, pusher_vel=np.zeros(2), disk_pos=disk, disk_vel=np.zeros(2))


def step_state(cfg: EnvConfig, mu: float, state: EnvState, target: np.ndarray) -> EnvState:
    """Pure control-phase transition: physics for one control step, then flags and rest counter."""
    bodies = simulate(cfg, mu, state.bodies, target)
    contact = in_contact(bodies.pusher_pos, bodies.disk_pos, cfg)
    at_rest = float(np.linalg.norm(bodies.disk_vel)) < cfg.v_rest
    return EnvState(
        bodies=bodies,
        t=state.t + 1,
        touched=state.touched or contact,
        released=state.released or (state.touched and not contact),
        rest_count=state.rest_count + 1 if at_rest else 0,
    )


def is_terminal(cfg: EnvConfig, state: EnvState) -> bool:
    return state.released and state.rest_count >= cfg.n_rest


def build_obs(
    cfg: EnvConfig,
    state: EnvState,
    color_rgb: np.ndarray,
    probe_obs: np.ndarray,
    noise: EpisodeNoise,
) -> np.ndarray:
    """State observation (px, px/s; control time is normalized to [0, 1])."""
    lay = obs_layout(cfg)
    vel_eps = noise.vel_eps[min(state.t, cfg.max_steps)]
    obs = np.empty(obs_dim(cfg), dtype=np.float64)
    obs[lay["pusher_pos"]] = state.pusher_pos
    obs[lay["pusher_vel"]] = state.pusher_vel + vel_eps[:2]
    obs[lay["disk_pos"]] = state.disk_pos
    obs[lay["disk_vel"]] = state.disk_vel + vel_eps[2:]
    obs[lay["goal_pos"]] = cfg.goal
    obs[lay["color_rgb"]] = color_rgb
    obs[lay["probe_context"]] = probe_obs
    obs[lay["control_time"]] = state.t / cfg.max_steps
    obs[lay["released"]] = float(state.released)
    return obs.astype(np.float32)


class FrictionPush2D(gym.Env):
    """Gymnasium env. ``reset`` runs the scripted probe; ``step`` takes an absolute target (px).

    ``reset(seed=..., options={"mu": name, "color": name})``: the initial state and the noise
    depend only on ``seed``, so episodes with the same seed and different factors are twins.
    An episode is a success if it terminates (released, then disk at rest) within ``success_tol``.
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(self, cfg: EnvConfig, render_mode: str | None = None):
        self.cfg = cfg
        self.render_mode = render_mode
        dim = obs_dim(cfg)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), dtype=np.float32)
        self.action_space = gym.spaces.Box(0.0, cfg.arena_size, (2,), dtype=np.float32)
        self.episode: Episode | None = None
        self.mu: float | None = None
        self._state: EnvState | None = None

    @property
    def color_rgb(self) -> np.ndarray:
        return np.asarray(self.cfg.colors[self._episode().color_name])

    @property
    def probe_obs(self) -> np.ndarray:
        ep = self._episode()
        return ep.noise.probe_obs(ep.probe_true)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is None or not options or "mu" not in options or "color" not in options:
            raise ValueError("reset needs seed=<int> and options={'mu': name, 'color': name}")
        super().reset(seed=seed)
        mu_name, color_name = options["mu"], options["color"]
        if color_name not in self.cfg.colors:
            raise KeyError(f"unknown color {color_name!r}")
        self.mu = self.cfg.mu_levels[mu_name]

        start = sample_initial_state(self.cfg, np_rng(seed, "env_init"))
        u0 = push_direction(start.disk_pos, self.cfg)
        bodies, probe_true, trace = run_probe(self.cfg, self.mu, start, u0)
        self.episode = Episode(
            seed=seed,
            mu_name=mu_name,
            color_name=color_name,
            u0=u0,
            start=start,
            probe_true=probe_true,
            probe_trace=trace,
            noise=EpisodeNoise.sample(self.cfg, np_rng(seed, "env_noise")),
        )
        self._state = EnvState(bodies=bodies)
        return self._obs(), self._info(terminated=False)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        state = self._require_state()
        self._state = step_state(self.cfg, self.mu, state, np.asarray(action, dtype=np.float64))
        terminated = is_terminal(self.cfg, self._state)
        truncated = not terminated and self._state.t >= self.cfg.max_steps
        return self._obs(), 0.0, terminated, truncated, self._info(terminated)

    def get_state(self) -> EnvState:
        return self._require_state()

    def set_state(self, state: EnvState) -> None:
        self._episode()
        self._state = state

    def set_mu(self, mu: str | float) -> None:
        self.mu = self.cfg.mu_levels[mu] if isinstance(mu, str) else float(mu)

    def render(self) -> np.ndarray:
        return render_frame(self.cfg, self._require_state().bodies, self.color_rgb)

    def _obs(self) -> np.ndarray:
        ep = self._episode()
        return build_obs(self.cfg, self._require_state(), self.color_rgb, self.probe_obs, ep.noise)

    def _info(self, terminated: bool) -> dict[str, Any]:
        state, ep = self._require_state(), self._episode()
        offset = state.disk_pos - np.asarray(self.cfg.goal)
        dist = float(np.linalg.norm(offset))
        timing_err = state.t - self.cfg.target_steps if self.cfg.task_mode == "timed_arrival" else 0
        timing_ok = (
            abs(timing_err) <= self.cfg.target_window
            if self.cfg.task_mode == "timed_arrival"
            else True
        )
        return {
            "t": state.t,
            "released": state.released,
            "dist": dist,
            "signed_err": float(np.dot(offset, ep.u0)),  # > 0: overshoot past the goal
            "timing_err": timing_err,
            "is_success": bool(terminated and dist < self.cfg.success_tol and timing_ok),
        }

    def _episode(self) -> Episode:
        if self.episode is None:
            raise RuntimeError("call reset() first")
        return self.episode

    def _require_state(self) -> EnvState:
        if self._state is None:
            raise RuntimeError("call reset() first")
        return self._state
