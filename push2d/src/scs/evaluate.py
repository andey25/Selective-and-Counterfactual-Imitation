"""Evaluate a trained run on every test split of its condition (SPEC Section 7).

Usage: python -m scs.evaluate run=outputs/runs/c0/bc/seed0

Episodes are split into groups, one per CPU worker; each worker steps its group's environments in
lockstep and batches the policy forward pass across them (on CPU; the MLP is tiny). Held-out
nuisance and physics pairs are built from the split's episodes with the M3 pair builder and cached
under data/eval/<condition>/.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scs.config import Config, config_hash, load_config, load_resolved
from scs.data.dataset import Normalizer
from scs.data.factors import FactorSpec
from scs.data.generate import (
    WORKER,
    anchor_outputs,
    concat_arrays,
    init_worker,
    orient_pairs,
    other,
    twin_mus,
)
from scs.data.splits import EVAL_SEED, PHASES, split_episodes, split_names
from scs.envs import FrictionPush2D, obs_dim
from scs.models.policy import Policy, input_dim, policy_input
from scs.utils.io import load_json, load_npz, save_json, save_npz

log = logging.getLogger("scs.evaluate")


class PolicyRunner:
    """CPU policy: raw state observations and true mu -> first action delta [B, 2] (px)."""

    def __init__(self, run: Path):
        ckpt = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
        self.cfg = load_resolved(run / "config.yaml")
        self.norm = Normalizer.from_dict(ckpt["norm"])
        self.t = self.norm.tensors("cpu")
        self.model = Policy(
            input_dim(self.cfg.env, self.cfg.train.input_mode),
            self.cfg.data.chunk_len,
            self.cfg.train,
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    @torch.no_grad()
    def first_action(self, obs: np.ndarray, mu: np.ndarray) -> np.ndarray:
        t = self.t
        x = (torch.as_tensor(obs, dtype=torch.float32) - t["obs_mean"]) / t["obs_std"]
        m = ((torch.as_tensor(mu, dtype=torch.float32) - t["mu_mean"]) / t["mu_std"]).reshape(-1)
        _, pred = self.model(policy_input(x, m, self.cfg.train.input_mode, self.cfg.env))
        return (pred[:, 0] * t["act_std"][0] + t["act_mean"][0]).numpy().astype(np.float64)


# ---------------------------------------------------------------------------------------------
# Policy rollouts

_RUNNER: dict[str, PolicyRunner] = {}


def _init_rollout_worker(run: Path) -> None:
    torch.set_num_threads(1)
    _RUNNER["policy"] = PolicyRunner(run)


def _rollout_group(task: tuple[str, list[tuple[int, int, str, str]]]) -> list[dict[str, Any]]:
    """Run a group of episodes in lockstep; one batched policy call per control step."""
    split, episodes = task
    policy = _RUNNER["policy"]
    envs = [FrictionPush2D(policy.cfg.env) for _ in episodes]
    obs = [
        env.reset(seed=seed, options={"mu": mu, "color": color})[0]
        for env, (_, seed, mu, color) in zip(envs, episodes, strict=True)
    ]
    results: list[dict[str, Any] | None] = [None] * len(envs)
    active = list(range(len(envs)))
    while active:
        delta = policy.first_action(
            np.stack([obs[i] for i in active]), np.array([envs[i].mu for i in active])
        )
        still = []
        for j, i in enumerate(active):
            env = envs[i]
            target = env.get_state().pusher_pos + delta[j]
            obs[i], _, terminated, truncated, info = env.step(target)
            if terminated or truncated:
                results[i] = {
                    "split": split,
                    "episode": episodes[i][0],
                    "mu": episodes[i][2],
                    "color": episodes[i][3],
                    "success": bool(info["is_success"]),
                    "final_err": float(info["dist"]),
                    "signed_err": float(info["signed_err"]),
                    "timing_err": int(info["timing_err"]),
                    "truncated": bool(truncated),
                    "steps": int(info["t"]),
                }
            else:
                still.append(i)
        active = still
    return results  # type: ignore[return-value]


# ---------------------------------------------------------------------------------------------
# Held-out pairs


def _eval_pair_task(task: tuple[int, int, str, str, str, list[str]]) -> dict[str, Any]:
    ep_id, seed, mu, color, twin_color, twins = task
    return anchor_outputs(WORKER["cfg"], WORKER["env"], ep_id, seed, mu, color, twin_color, twins)


def eval_pairs_key(cfg: Config, split: str, phase: str) -> str:
    return config_hash(
        {
            "observation_schema": "control_time_v1",
            "observation_dim": obs_dim(cfg.env),
            "env": cfg.env,
            "expert": cfg.expert,
            "condition": cfg.condition,
            "chunk_len": cfg.data.chunk_len,
            "resp_threshold": cfg.data.resp_threshold,
            "n_eval_episodes": cfg.data.n_eval_episodes,
            "eval_seed": EVAL_SEED,
            "split": split,
            "phase": phase,
        }
    )


def eval_pairs(
    cfg: Config, split: str, n_workers: int, phase: str = "test"
) -> dict[str, np.ndarray]:
    """Held-out pairs for a split (cached): nuisance obs0/obsn/mu, physics obs0/obsp/act0/actp."""
    path = cfg.abs_path(cfg.data_dir) / "eval" / cfg.condition.name / phase / f"{split}.npz"
    key = eval_pairs_key(cfg, split, phase)
    meta_path = path.with_suffix(".json")
    if path.exists() and meta_path.exists() and load_json(meta_path).get("key") == key:
        return load_npz(path)

    cond = cfg.condition
    spec = FactorSpec.from_condition(cond)
    tasks = []
    for i, (seed, mu, color) in enumerate(split_episodes(cfg, split, phase)):
        twin_color = other(spec.colors, color) if color in spec.colors else spec.colors[0]
        tasks.append((i, seed, mu, color, twin_color, twin_mus(spec, mu)))
    with Pool(n_workers, initializer=init_worker, initargs=(cfg,)) as pool:
        outs = pool.map(_eval_pair_task, tasks, chunksize=2)

    mu_of = {i: cfg.env.mu_levels[t[2]] for i, t in enumerate(tasks)}
    nuis = concat_arrays([o["nuisance_pairs"] for o in outs])
    arrays = {
        "nuis_obs0": nuis["obs0"],
        "nuis_obsn": nuis["obsn"],
        "nuis_mu": np.array([mu_of[int(e)] for e in nuis["episode_id"]]),
    }
    rows = [
        (o["episode_id"], o["color"], mu_name, cf_name, p)
        for o in outs
        for mu_name, cf_name, p in o.get("pairs", [])
        if p["n_kept"]
    ]
    if rows:
        phys, _ = orient_pairs(cfg, spec, rows)
        arrays |= {
            "phys_obs0": phys["obs0"],
            "phys_obsp": phys["obsp"],
            "phys_act0": phys["act0"],
            "phys_actp": phys["actp"],
            "phys_mu0": phys["mu0"],
            "phys_mup": phys["mup"],
        }
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")  # atomic vs. concurrent builders
    save_npz(tmp, **arrays)
    os.replace(tmp, path)
    save_json(meta_path, {"key": key, "n_nuisance": len(nuis["obs0"]), "n_physics": len(rows)})
    return arrays


def nie_pre(policy: PolicyRunner, pairs: dict[str, np.ndarray]) -> tuple[float, float | None]:
    """NIE = mean ||pi(o) - pi(o^n)|| (first action, px); PRE = E||Δâ - Δa*|| / E||Δa*||."""
    a0 = policy.first_action(pairs["nuis_obs0"], pairs["nuis_mu"])
    an = policy.first_action(pairs["nuis_obsn"], pairs["nuis_mu"])
    nie = float(np.linalg.norm(a0 - an, axis=-1).mean())
    if "phys_obs0" not in pairs:
        return nie, None
    p0 = policy.first_action(pairs["phys_obs0"], pairs["phys_mu0"])
    pp = policy.first_action(pairs["phys_obsp"], pairs["phys_mup"])
    d_star = pairs["phys_actp"][:, 0] - pairs["phys_act0"][:, 0]
    pre = (
        np.linalg.norm((pp - p0) - d_star, axis=-1).mean() / np.linalg.norm(d_star, axis=-1).mean()
    )
    return nie, float(pre)


# ---------------------------------------------------------------------------------------------


def results_path(cfg: Config, phase: str) -> Path:
    name = "results.jsonl" if phase == "test" else f"results_{phase}.jsonl"
    return cfg.abs_path(cfg.output_dir) / name


def evaluate_run(
    run: Path, splits: list[str] | None = None, phase: str = "test"
) -> list[dict[str, Any]]:
    """Evaluate on the ``test`` or ``val`` episodes; rows go to results[_val].jsonl."""
    run = Path(run)
    t0 = time.time()
    policy = PolicyRunner(run)
    cfg = policy.cfg
    splits = splits or split_names(cfg.condition)
    n_workers = cfg.train.eval_workers

    tasks = []
    for split in splits:
        eps = [(i, *e) for i, e in enumerate(split_episodes(cfg, split, phase))]
        n_groups = max(1, -(-2 * n_workers // len(splits)))
        for g in range(n_groups):
            tasks.append((split, eps[g::n_groups]))
    with Pool(n_workers, initializer=_init_rollout_worker, initargs=(run,)) as pool:
        episodes = [r for group in pool.map(_rollout_group, tasks) for r in group]
    t_roll = time.time() - t0

    rows = []
    for split in splits:
        res = [r for r in episodes if r["split"] == split]
        pairs = eval_pairs(cfg, split, n_workers, phase)
        nie, pre = nie_pre(policy, pairs)
        rows.append(
            {
                "phase": phase,
                "condition": cfg.condition.name,
                "rho": cfg.condition.rho,
                "pair_frac": cfg.data.pair_frac,
                "method": cfg.method.name,
                "input_mode": cfg.train.input_mode,
                "seed": cfg.seed,
                "split": split,
                "success": float(np.mean([r["success"] for r in res])),
                "final_err": float(np.median([r["final_err"] for r in res])),
                "signed_err": float(np.median([r["signed_err"] for r in res])),
                "timing_abs_err": float(np.median([abs(r["timing_err"]) for r in res])),
                "truncated": float(np.mean([r["truncated"] for r in res])),
                "nie": nie,
                "pre": pre,
                "n_episodes": len(res),
                "n_nuisance_pairs": len(pairs["nuis_obs0"]),
                "n_physics_pairs": len(pairs.get("phys_obs0", [])),
                "sigma_read": cfg.env.sigma_read,
            }
        )
    save_json(run / f"eval_{phase}.json", {"rows": rows, "episodes": episodes})
    with open(results_path(cfg, phase), "a") as fh:
        fh.write("".join(json.dumps(r) + "\n" for r in rows))
    log.info("evaluated %s on %s in %.0fs (rollouts %.0fs)", run, phase, time.time() - t0, t_roll)
    print(f"[{phase}] {run}")
    print_table(rows)
    return rows


def prebuild_pairs(cfg: Config, n_workers: int) -> None:
    """Build the held-out pair caches of every split and phase (before parallel runs)."""
    for phase in PHASES:
        for split in split_names(cfg.condition):
            p = eval_pairs(cfg, split, n_workers, phase)
            log.info(
                "%s/%s: %d nuisance, %d physics pairs",
                phase,
                split,
                len(p["nuis_obs0"]),
                len(p.get("phys_obs0", [])),
            )


def print_table(rows: list[dict[str, Any]]) -> None:
    print(
        f"{'split':13s} {'success':>8s} {'med err':>8s} {'med signed':>11s} {'truncated':>10s} "
        f"{'NIE px':>7s} {'PRE':>6s}"
    )
    for r in rows:
        pre = f"{r['pre']:6.3f}" if r["pre"] is not None else "   n/a"
        print(
            f"{r['split']:13s} {r['success']:8.1%} {r['final_err']:8.2f} {r['signed_err']:+11.2f} "
            f"{r['truncated']:10.1%} {r['nie']:7.2f} {pre}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="python -m scs.evaluate run=<run dir> [--phase test|val|both]; or "
        "python -m scs.evaluate --prebuild condition=c0 (build held-out pair caches)"
    )
    parser.add_argument(
        "args", nargs="*", help="run=<run dir>, or config overrides with --prebuild"
    )
    parser.add_argument("--splits", default=None, help="comma-separated subset of splits")
    parser.add_argument("--phase", default="test", choices=[*PHASES, "both"])
    parser.add_argument("--prebuild", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.prebuild:
        cfg = load_config(args.args)
        prebuild_pairs(cfg, cfg.train.eval_workers)
        return
    (run,) = args.args
    phases = PHASES if args.phase == "both" else (args.phase,)
    for phase in phases:
        evaluate_run(
            Path(run.removeprefix("run=")), args.splits.split(",") if args.splits else None, phase
        )


if __name__ == "__main__":
    main()
