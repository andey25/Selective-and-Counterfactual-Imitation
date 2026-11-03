"""Break PRE down by state type on held-out physics pairs (C2 rho = 0.9, test, one split).

Each held-out pair is a state from the mu_low or mu_high expert trajectory of an episode, relabeled
under the other friction. The two trajectories share the initial state and are identical until the
mu_low expert releases (step t_low), so states are typed by origin and time:

- shared:       t < t_low (both rollouts visit it; counted once per origin)
- high_between: from the mu_high trajectory, t_low <= t < t_high (a correct mu_low rollout has
                already released and never reaches it)
- high_after:   from the mu_high trajectory, t >= t_high
- low_after:    from the mu_low trajectory, t >= t_low (a correct mu_high rollout keeps pushing
                and never reaches it)

For each run: share of pairs, share of E||Δa*||, PRE contribution (sum of errors in the type /
total sum of ||Δa*||, so contributions add up to PRE) and the within-type PRE.

Usage: python scripts/pre_by_state.py [--split reversed] [--runs name=dir ...]
Writes outputs/pre_by_state_<split>.md.
"""

from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from scs.config import load_config
from scs.data.generate import WORKER, init_worker, n_workers_default, relabel_pairs
from scs.data.splits import split_episodes
from scs.evaluate import PolicyRunner
from scs.experts.scripted import rollout_expert

ROOT = Path(__file__).resolve().parents[1]
TYPES = ("shared", "high_between", "high_after", "low_after")
DEFAULT_RUNS = {
    "bc": "outputs/runs/c2_rho09/bc",
    "inv": "outputs/runs/c2_rho09/inv",
    "scs": "outputs/runs/c2_rho09/scs",
    "inv (no physics twins)": "outputs/ablation_nophys/runs/c2_rho09/inv",
    "scs (no physics twins)": "outputs/ablation_nophys/runs/c2_rho09/scs",
}


def release_step(traj) -> int:
    for t, s in enumerate(traj.states):
        if s.released:
            return t
    return len(traj.states)


def _episode_pairs(task: tuple[int, str]) -> dict[str, np.ndarray]:
    seed, color = task
    cfg, env = WORKER["cfg"], WORKER["env"]
    low = rollout_expert(env, seed, "mu_low", color, cfg.expert)
    high = rollout_expert(env, seed, "mu_high", color, cfg.expert)
    t_low, t_high = release_step(low), release_step(high)
    out = {k: [] for k in ("obs0", "obsp", "d_star", "type")}
    for fact, cf, origin in ((low, high, "low"), (high, low, "high")):
        p = relabel_pairs(cfg, fact, cf)
        if not p["n_kept"]:
            continue
        lo, hi = ("fact", "cf") if origin == "low" else ("cf", "fact")
        t = p["t"]
        if origin == "low":
            kind = np.where(t < t_low, 0, 3)
        else:
            kind = np.where(t < t_low, 0, np.where(t < t_high, 1, 2))
        out["obs0"].append(p[f"obs_{lo}"])
        out["obsp"].append(p[f"obs_{hi}"])
        out["d_star"].append(p[f"act_{hi}"][:, 0] - p[f"act_{lo}"][:, 0])
        out["type"].append(kind)
    return {k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="reversed")
    parser.add_argument("--runs", nargs="*", default=None, help="name=dir (dir holds seed<k>/)")
    args = parser.parse_args()
    runs = dict(r.split("=", 1) for r in args.runs) if args.runs else DEFAULT_RUNS

    cfg = load_config(["condition=c2_rho09"])
    tasks = [(seed, color) for seed, _, color in split_episodes(cfg, args.split, "test")]
    with Pool(n_workers_default(), initializer=init_worker, initargs=(cfg,)) as pool:
        parts = pool.map(_episode_pairs, tasks, chunksize=2)
    pairs = {k: np.concatenate([p[k] for p in parts if len(p["type"])]) for k in parts[0]}
    kind = pairs["type"].astype(int)
    d_norm = np.linalg.norm(pairs["d_star"], axis=-1)
    mu_lo = np.full(len(kind), cfg.env.mu_levels["mu_low"])
    mu_hi = np.full(len(kind), cfg.env.mu_levels["mu_high"])

    out = [
        f"# PRE by state type (C2 rho = 0.9, test, split `{args.split}`)",
        "",
        f"{len(kind)} held-out pairs from {len(tasks)} episodes. Pair share and ||Δa*|| share:",
        "",
        "| type | pairs % | share of Σ‖Δa*‖ % | mean ‖Δa*‖ px |",
        "|---|---|---|---|",
    ]
    for i, name in enumerate(TYPES):
        m = kind == i
        out.append(
            f"| {name} | {100 * m.mean():.1f} | {100 * d_norm[m].sum() / d_norm.sum():.1f} | "
            f"{d_norm[m].mean() if m.any() else float('nan'):.1f} |"
        )
    out += [
        "",
        "PRE contribution by type (adds up to the total PRE), mean over seeds; within-type PRE in "
        "parentheses:",
        "",
        "| run | seeds | total PRE | " + " | ".join(TYPES) + " |",
        "|---|---|---|" + "---|" * len(TYPES),
    ]
    for name, rel in runs.items():
        seed_dirs = sorted((ROOT / rel).glob("seed*"))
        totals, contrib, within = [], [], []
        for sd in seed_dirs:
            pol = PolicyRunner(sd)
            p0 = pol.first_action(pairs["obs0"], mu_lo)
            pp = pol.first_action(pairs["obsp"], mu_hi)
            err = np.linalg.norm((pp - p0) - pairs["d_star"], axis=-1)
            totals.append(err.sum() / d_norm.sum())
            contrib.append([err[kind == i].sum() / d_norm.sum() for i in range(len(TYPES))])
            within.append(
                [
                    err[kind == i].sum() / d_norm[kind == i].sum() if (kind == i).any() else np.nan
                    for i in range(len(TYPES))
                ]
            )
        if not seed_dirs:
            continue
        c, w = np.mean(contrib, axis=0), np.nanmean(within, axis=0)
        cells = [f"{c[i]:.3f} ({w[i]:.2f})" for i in range(len(TYPES))]
        out.append(
            f"| {name} | {len(seed_dirs)} | {np.mean(totals):.3f} | " + " | ".join(cells) + " |"
        )

    text = "\n".join(out) + "\n"
    (ROOT / "outputs" / f"pre_by_state_{args.split}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
