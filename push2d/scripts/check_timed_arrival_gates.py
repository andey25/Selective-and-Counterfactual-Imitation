"""Check the task-validity gates for the timed-arrival pilot.

Run after generating ``env=timed_arrival condition=c2_rho09`` seed 0. This script does not train
or select a policy; it verifies only that the expert, intervention, and pair construction make the
learning comparison meaningful.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from scs.config import load_config
from scs.envs import FrictionPush2D
from scs.experts import run_expert_episode
from scs.utils.io import dataset_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    args = parser.parse_args()
    cfg = load_config(["env=timed_arrival", "condition=c2_rho09", "seed=0"])
    env = FrictionPush2D(cfg.env)
    low = cfg.env.mu_levels["mu_low"]
    high = cfg.env.mu_levels["mu_high"]

    correct, mismatched = [], []
    for seed in range(args.seeds):
        correct.extend(
            run_expert_episode(env, seed, mu, "red", cfg.expert) for mu in ("mu_low", "mu_high")
        )
        mismatched.extend(
            (
                run_expert_episode(env, seed, "mu_low", "red", cfg.expert, assumed_mu=high),
                run_expert_episode(env, seed, "mu_high", "red", cfg.expert, assumed_mu=low),
            )
        )

    meta_path = dataset_dir(cfg) / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"generate the seed-0 dataset first: {meta_path}")
    meta = json.loads(meta_path.read_text())
    kept = meta["physics_pairs_kept"]
    report = {
        "expert_success": float(np.mean([r.success for r in correct])),
        "mismatched_success": float(np.mean([r.success for r in mismatched])),
        "pair_fraction_kept": kept["total"]["frac"],
        "low_origin_pairs": kept["mu_low"]["kept"],
        "high_origin_pairs": kept["mu_high"]["kept"],
    }
    gates = {
        "expert_success_is_100pct": report["expert_success"] == 1.0,
        "mismatched_failure_at_least_65pct": report["mismatched_success"] <= 0.35,
        "pair_coverage_at_least_35pct": report["pair_fraction_kept"] >= 0.35,
        "pairs_from_both_origins": min(report["low_origin_pairs"], report["high_origin_pairs"]) > 0,
    }
    print(json.dumps({"measurements": report, "gates": gates}, indent=2))
    if not all(gates.values()):
        raise SystemExit("one or more task-validity gates failed")


if __name__ == "__main__":
    main()
