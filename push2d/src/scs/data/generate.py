"""Dataset generation: base episodes, anchors, nuisance/physics twins and state-matched pairs.

SPEC Section 5. Everything is a deterministic function of the config and seed:
episode seeds, factors and the anchor set come from named streams in ``utils.seeding``.
Episodes with the same env seed share their initial state and all observation noise, so an
anchor's twins differ from it only in the factor that was changed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from scs.config import Config, config_hash, save_config
from scs.data.factors import FactorSpec, correlation_stats
from scs.envs.friction_push import FrictionPush2D, obs_layout
from scs.experts.scripted import Trajectory, chunks_from_targets, expert_chunk, rollout_expert
from scs.utils.io import save_json, save_npz
from scs.utils.normalization import NormStats
from scs.utils.seeding import derive_seed, np_rng

SOURCES = ("base", "nuisance_twin", "physics_twin_traj", "physics_pair")
SAMPLE_KEYS = (
    "obs",
    "act_chunk",
    "target_chunk",
    "chunk_mask",
    "episode_id",
    "t",
    "mu",
    "color_id",
    "source",
)


def episode_seed(run_seed: int, episode_id: int) -> int:
    return derive_seed(run_seed, "episode", episode_id)


def anchor_ids(cfg: Config) -> np.ndarray:
    """Nested anchor sets: the first round(pair_frac * N) of one fixed permutation of episodes."""
    n = cfg.data.n_base_episodes
    perm = np_rng(cfg.seed, "anchors").permutation(n)
    return np.sort(perm[: int(round(cfg.data.pair_frac * n))])


def other(names: list[str], name: str) -> str:
    (alt,) = [x for x in names if x != name]
    return alt


def twin_mus(spec: FactorSpec, mu_name: str) -> list[str]:
    """Physics twins of an anchor: every other training friction (none for C0 or off-level mu)."""
    if spec.fixed_mu is not None or len(spec.mu_levels) < 2 or mu_name not in spec.mu_levels:
        return []
    return [m for m in spec.mu_levels if m != mu_name]


def trajectory_samples(cfg: Config, traj: Trajectory, episode_id: int, source: str) -> dict:
    """One BC sample per control step: chunks are absolute targets minus the current pusher pos."""
    targets, mask = chunks_from_targets(traj.targets, cfg.data.chunk_len)
    n = len(traj.targets)
    return {
        "obs": traj.obs.astype(np.float32),
        "act_chunk": (targets - traj.pusher_pos[:, None, :]).astype(np.float32),
        "target_chunk": targets.astype(np.float32),
        "chunk_mask": mask,
        "episode_id": np.full(n, episode_id),
        "t": np.arange(n),
        "mu": np.full(n, traj.mu),
        "color_id": np.full(n, color_index(cfg, traj.episode.color_name)),
        "source": np.full(n, SOURCES.index(source)),
    }


def color_index(cfg: Config, color: str) -> int:
    return list(cfg.env.colors).index(color)


def mu_index(cfg: Config, mu_name: str) -> int:
    return list(cfg.env.mu_levels).index(mu_name)


def nuisance_twin(cfg: Config, traj: Trajectory, episode_id: int, color: str) -> tuple[dict, dict]:
    """Twin samples (anchor obs with ``color``, same labels) and the nuisance pairs."""
    lay = obs_layout(cfg.env)
    twin = trajectory_samples(cfg, traj, episode_id, "nuisance_twin")
    twin["obs"] = twin["obs"].copy()
    twin["obs"][:, lay["color_rgb"]] = cfg.env.colors[color]
    twin["color_id"][:] = color_index(cfg, color)
    base = trajectory_samples(cfg, traj, episode_id, "base")
    pairs = {
        "obs0": base["obs"],
        "obsn": twin["obs"],
        "act0": base["act_chunk"],
        "mask0": base["chunk_mask"],
        "episode_id": base["episode_id"],
        "t": base["t"],
    }
    return twin, pairs


def relabel_pairs(cfg: Config, traj: Trajectory, cf: Trajectory) -> dict[str, Any]:
    """State-matched pairs from ``traj``'s states, relabeled under ``cf``'s friction.

    The counterfactual observation is ``traj``'s observation with ``probe_context`` replaced by the
    probe recorded under ``cf.mu``, with ``traj``'s own reading noise. Returns the kept pairs as
    (factual, counterfactual) arrays plus counts.
    """
    lay = obs_layout(cfg.env)
    k = cfg.data.chunk_len
    fact_targets, fact_mask = chunks_from_targets(traj.targets, k)
    cf_probe = traj.episode.noise.probe_obs(cf.episode.probe_true)
    keep, cf_targets, cf_mask = [], [], []
    for t, state in enumerate(traj.states):
        targets, mask = expert_chunk(state, cf.mu, cfg.env, cfg.expert, k)
        if np.linalg.norm(targets[0] - fact_targets[t, 0]) > cfg.data.resp_threshold:
            keep.append(t)
            cf_targets.append(targets)
            cf_mask.append(mask)
    keep_idx = np.asarray(keep, dtype=int)
    pusher = traj.pusher_pos[keep_idx][:, None, :]
    obs_fact = traj.obs[keep_idx].astype(np.float32)
    obs_cf = obs_fact.copy()
    obs_cf[:, lay["probe_context"]] = cf_probe
    cf_targets_arr = np.asarray(cf_targets).reshape(-1, k, 2)
    return {
        "t": keep_idx,
        "obs_fact": obs_fact,
        "obs_cf": obs_cf,
        "act_fact": (fact_targets[keep_idx] - pusher).astype(np.float32),
        "act_cf": (cf_targets_arr - pusher).astype(np.float32),
        "tgt_cf": cf_targets_arr.astype(np.float32),
        "mask_fact": fact_mask[keep_idx],
        "mask_cf": np.asarray(cf_mask, dtype=bool).reshape(-1, k),
        "n_relabeled": len(traj.states),
        "n_kept": len(keep),
    }


# ---------------------------------------------------------------------------------------------
# Parallel workers: each process keeps its own env; tasks are (episode_id, seed, mu, color).

WORKER: dict[str, Any] = {}


def init_worker(cfg: Config) -> None:
    WORKER["cfg"] = cfg
    WORKER["env"] = FrictionPush2D(cfg.env)


def _rollout(seed: int, mu_name: str, color: str) -> Trajectory:
    return rollout_expert(WORKER["env"], seed, mu_name, color, WORKER["cfg"].expert)


def _base_task(task: tuple[int, int, str, str]) -> dict[str, Any]:
    ep_id, seed, mu_name, color = task
    traj = _rollout(seed, mu_name, color)
    ep = traj.episode
    return {
        "episode_id": ep_id,
        "samples": trajectory_samples(WORKER["cfg"], traj, ep_id, "base"),
        "success": traj.success,
        "truncated": traj.truncated,
        "probe_true": ep.probe_true,
        "probe_eps": ep.noise.probe_eps,
        "gain": ep.noise.gain,
        "vel_eps": ep.noise.vel_eps.astype(np.float32),
    }


def anchor_outputs(
    cfg: Config,
    env: FrictionPush2D,
    ep_id: int,
    seed: int,
    mu_name: str,
    color: str,
    twin_color: str,
    twins: list[str],
) -> dict[str, Any]:
    """Nuisance twin (``twin_color``) and, for each friction in ``twins``, a physics twin.

    Every trajectory (anchor and twins) is relabeled under every other one's friction, so with
    three levels all three pair types come out. ``pairs`` holds (fact mu, cf mu, pairs) entries.
    """
    traj = rollout_expert(env, seed, mu_name, color, cfg.expert)
    out: dict[str, Any] = {"episode_id": ep_id, "color": color}
    out["nuisance_samples"], out["nuisance_pairs"] = nuisance_twin(cfg, traj, ep_id, twin_color)
    if twins:
        trajs = [traj] + [rollout_expert(env, seed, m, color, cfg.expert) for m in twins]
        out["twin_samples"] = concat_arrays(
            [trajectory_samples(cfg, t, ep_id, "physics_twin_traj") for t in trajs[1:]]
        )
        out["pairs"] = [
            (a.episode.mu_name, b.episode.mu_name, relabel_pairs(cfg, a, b))
            for i, a in enumerate(trajs)
            for j, b in enumerate(trajs)
            if i != j
        ]
    return out


def _anchor_task(task: tuple[int, int, str, str]) -> dict[str, Any]:
    ep_id, seed, mu_name, color = task
    cfg = WORKER["cfg"]
    spec = FactorSpec.from_condition(cfg.condition)
    return anchor_outputs(
        cfg,
        WORKER["env"],
        ep_id,
        seed,
        mu_name,
        color,
        other(spec.colors, color),
        twin_mus(spec, mu_name),
    )


def concat_arrays(dicts: list[dict], keys: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    keys = keys or tuple(dicts[0])
    return {k: np.concatenate([d[k] for d in dicts]) for k in keys}


def n_workers_default() -> int:
    return len(os.sched_getaffinity(0))


@dataclass
class Dataset:
    bc_pool: dict[str, np.ndarray]
    nuisance_pairs: dict[str, np.ndarray]
    physics_pairs: dict[str, np.ndarray]
    episodes: dict[str, np.ndarray]
    meta: dict[str, Any]
    norm_stats: dict[str, Any]


def generate_dataset(cfg: Config, n_workers: int | None = None) -> Dataset:
    """Build the full dataset for one (condition, seed). See SPEC Section 5."""
    spec = FactorSpec.from_condition(cfg.condition)
    n = cfg.data.n_base_episodes
    mus, colors = spec.sample(np_rng(cfg.seed, "factors"), n)
    seeds = [episode_seed(cfg.seed, i) for i in range(n)]
    tasks = [(i, seeds[i], mus[i], colors[i]) for i in range(n)]
    anchors = anchor_ids(cfg)

    with Pool(n_workers or n_workers_default(), initializer=init_worker, initargs=(cfg,)) as pool:
        base = sorted(pool.map(_base_task, tasks, chunksize=8), key=lambda r: r["episode_id"])
        anchor_out = sorted(
            pool.map(_anchor_task, [tasks[i] for i in anchors], chunksize=2),
            key=lambda r: r["episode_id"],
        )

    pool_parts = [r["samples"] for r in base]
    pool_parts += [a["nuisance_samples"] for a in anchor_out]
    nuisance_pairs = concat_arrays([a["nuisance_pairs"] for a in anchor_out]) if anchor_out else {}

    has_physics = bool(anchor_out) and "pairs" in anchor_out[0]
    physics_pairs: dict[str, np.ndarray] = {}
    kept = {name: {"relabeled": 0, "kept": 0} for name in spec.mu_levels}
    kept_by_type: dict[str, dict[str, int]] = {}
    if has_physics:
        pool_parts += [a["twin_samples"] for a in anchor_out]
        rows = []
        for a in anchor_out:
            for mu_name, cf_name, p in a["pairs"]:
                kept[mu_name]["relabeled"] += p["n_relabeled"]
                kept[mu_name]["kept"] += p["n_kept"]
                k = kept_by_type.setdefault(
                    pair_type(cfg, mu_name, cf_name), {"relabeled": 0, "kept": 0}
                )
                k["relabeled"] += p["n_relabeled"]
                k["kept"] += p["n_kept"]
                if p["n_kept"]:
                    rows.append((a["episode_id"], a["color"], mu_name, cf_name, p))
        physics_pairs, pair_samples = orient_pairs(cfg, spec, rows)
        if pair_samples:
            pool_parts.append(pair_samples)

    bc_pool = concat_arrays(pool_parts, SAMPLE_KEYS)
    episodes = {
        "episode_id": np.arange(n),
        "seed": np.asarray(seeds, dtype=np.int64),
        "mu_id": np.asarray([mu_index(cfg, m) for m in mus]),
        "color_id": np.asarray([color_index(cfg, c) for c in colors]),
        "is_anchor": np.isin(np.arange(n), anchors),
        "success": np.asarray([r["success"] for r in base]),
        "truncated": np.asarray([r["truncated"] for r in base]),
        "probe_true": np.stack([r["probe_true"] for r in base]),
        "probe_eps": np.stack([r["probe_eps"] for r in base]),
        "gain": np.asarray([r["gain"] for r in base]),
        "vel_eps": np.stack([r["vel_eps"] for r in base]),
    }
    meta = _meta(cfg, spec, mus, colors, bc_pool, nuisance_pairs, physics_pairs, kept, episodes)
    meta["physics_pairs_kept_by_type"] = {
        name: {**c, "frac": c["kept"] / c["relabeled"] if c["relabeled"] else None}
        for name, c in sorted(kept_by_type.items())
    }
    base_mask = bc_pool["source"] == SOURCES.index("base")
    obs_stats = NormStats.fit(bc_pool["obs"][base_mask])
    # color_rgb is already in [0, 1]: a fixed scale keeps an unseen color in range, where training
    # stats would not (the blue channel takes only 0.15 / 0.2 in training, std 0.025, so blue's 0.9
    # would land ~29 std away).
    color = obs_layout(cfg.env)["color_rgb"]
    obs_stats.mean[color], obs_stats.std[color] = 0.5, 0.5
    norm = {
        "obs": obs_stats.to_dict(),
        "act": NormStats.fit(bc_pool["act_chunk"][base_mask]).to_dict(),
    }
    return Dataset(bc_pool, nuisance_pairs, physics_pairs, episodes, meta, norm)


def pair_type(cfg: Config, a: str, b: str) -> str:
    """Pair type name, lower friction first, e.g. "mu_low-mu_mid"."""
    return "-".join(sorted((a, b), key=cfg.env.mu_levels.get))


def orient_pairs(
    cfg: Config, spec: FactorSpec, rows: list[tuple[int, str, str, str, dict]]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Store pairs as (lower-friction side, higher-friction side), so Δa* = higher − lower, with
    both frictions per pair (mu0 < mup); collect the counterfactual sides as BC samples."""
    mu = cfg.env.mu_levels
    pairs, samples = [], []
    for ep_id, color, mu_name, cf_name, p in rows:
        n = len(p["t"])
        fact_is_low = mu[mu_name] < mu[cf_name]
        lo, hi = ("fact", "cf") if fact_is_low else ("cf", "fact")
        low_name, high_name = (mu_name, cf_name) if fact_is_low else (cf_name, mu_name)
        pairs.append(
            {
                "obs0": p[f"obs_{lo}"],
                "obsp": p[f"obs_{hi}"],
                "act0": p[f"act_{lo}"],
                "actp": p[f"act_{hi}"],
                "mask0": p[f"mask_{lo}"],
                "maskp": p[f"mask_{hi}"],
                "mu0": np.full(n, mu[low_name]),
                "mup": np.full(n, mu[high_name]),
                "origin_mu_id": np.full(n, mu_index(cfg, mu_name)),
                "episode_id": np.full(n, ep_id),
                "t": p["t"],
            }
        )
        color_id = color_index(cfg, color)
        samples.append(
            {
                "obs": p["obs_cf"],
                "act_chunk": p["act_cf"],
                "target_chunk": p["tgt_cf"],
                "chunk_mask": p["mask_cf"],
                "episode_id": np.full(n, ep_id),
                "t": p["t"],
                "mu": np.full(n, cfg.env.mu_levels[cf_name]),
                "color_id": np.full(n, color_id),
                "source": np.full(n, SOURCES.index("physics_pair")),
            }
        )
    if not pairs:
        return {}, {}
    return concat_arrays(pairs), concat_arrays(samples, SAMPLE_KEYS)


def _meta(
    cfg: Config,
    spec: FactorSpec,
    mus: list[str],
    colors: list[str],
    bc_pool: dict[str, np.ndarray],
    nuisance_pairs: dict[str, np.ndarray],
    physics_pairs: dict[str, np.ndarray],
    kept: dict[str, dict[str, int]],
    episodes: dict[str, np.ndarray],
) -> dict[str, Any]:
    mu_names = {v: k for k, v in cfg.env.mu_levels.items()}
    color_names = list(cfg.env.colors)
    pool_mus = [mu_names[float(m)] for m in bc_pool["mu"]]
    pool_colors = [color_names[c] for c in bc_pool["color_id"]]
    base_mask = bc_pool["source"] == 0
    first = (
        np.linalg.norm(physics_pairs["actp"][:, 0] - physics_pairs["act0"][:, 0], axis=-1)
        if physics_pairs
        else np.zeros(0)
    )
    for name, c in kept.items():
        c["frac"] = c["kept"] / c["relabeled"] if c["relabeled"] else None
    total_rel = sum(c["relabeled"] for c in kept.values())
    total_kept = sum(c["kept"] for c in kept.values())
    origin = physics_pairs.get("origin_mu_id", np.zeros(0, dtype=int))
    return {
        "config_hash": config_hash(
            {
                "env": cfg.env,
                "expert": cfg.expert,
                "data": cfg.data,
                "condition": cfg.condition,
                "seed": cfg.seed,
            }
        ),
        "condition": cfg.condition.name,
        "seed": cfg.seed,
        "pair_frac": cfg.data.pair_frac,
        "n_base_episodes": len(mus),
        "n_anchors": int(episodes["is_anchor"].sum()),
        "expert_success": float(episodes["success"].mean()),
        "expert_truncation": float(episodes["truncated"].mean()),
        "samples_by_source": {s: int((bc_pool["source"] == i).sum()) for i, s in enumerate(SOURCES)},
        "factor_counts_episodes": _counts(mus, colors),
        "factor_counts_pool": _counts(pool_mus, pool_colors),
        "correlation": {
            "base_episodes": correlation_stats(mus, colors, spec),
            "base_samples": correlation_stats(
                [m for m, b in zip(pool_mus, base_mask, strict=True) if b],
                [c for c, b in zip(pool_colors, base_mask, strict=True) if b],
                spec,
            ),
            "bc_pool": correlation_stats(pool_mus, pool_colors, spec),
        },
        "n_nuisance_pairs": int(len(nuisance_pairs.get("t", []))),
        "n_physics_pairs": int(len(physics_pairs.get("t", []))),
        "physics_pairs_kept": {
            **kept,
            "total": {
                "relabeled": total_rel,
                "kept": total_kept,
                "frac": total_kept / total_rel if total_rel else None,
            },
        },
        "mean_first_action_delta_px": {
            "all": float(first.mean()) if len(first) else None,
            **{
                name: float(first[origin == mu_index(cfg, name)].mean())
                if np.any(origin == mu_index(cfg, name))
                else None
                for name in spec.mu_levels
            },
        },
    }


def write_dataset(ds: Dataset, out_dir: Path, cfg: Config) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_npz(out_dir / "bc_pool.npz", **ds.bc_pool)
    save_npz(out_dir / "nuisance_pairs.npz", **ds.nuisance_pairs)
    save_npz(out_dir / "physics_pairs.npz", **ds.physics_pairs)
    save_npz(out_dir / "episodes.npz", **ds.episodes)
    save_json(out_dir / "meta.json", ds.meta)
    save_json(out_dir / "norm_stats.json", ds.norm_stats)
    save_config(cfg, out_dir / "config.yaml")


def _counts(mus: list[str], colors: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for m, c in zip(mus, colors, strict=True):
        out[f"{m}/{c}"] = out.get(f"{m}/{c}", 0) + 1
    return dict(sorted(out.items()))
