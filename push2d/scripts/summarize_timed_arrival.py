"""Package the seed-0 timed-arrival pilot into a compact JSON file and diagnostic figure."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scs.config import load_config
from scs.utils.io import dataset_dir

ROOT = Path(__file__).resolve().parents[1]
RUNS = {
    "BC": ROOT / "outputs_timed_baselines/runs/timed_arrival__c2_rho09/bc/seed0",
    "BC + CF": ROOT / "outputs_timed_baselines/runs/timed_arrival__c2_rho09/bc_cf/seed0",
    "BC + true friction": (
        ROOT / "outputs_timed_baselines/runs/timed_arrival__c2_rho09/bc_oracle_mu/seed0"
    ),
    "Inv (full pool)": ROOT / "outputs_timed_full/runs/timed_arrival__c2_rho09/inv/seed0",
    "SCS (full pool)": ROOT / "outputs_timed_full/runs/timed_arrival__c2_rho09/scs/seed0",
    "Inv (response-only)": (
        ROOT / "outputs_timed_isolation/runs/timed_arrival__c2_rho09/inv/seed0"
    ),
    "SCS (response-only)": (
        ROOT / "outputs_timed_isolation/runs/timed_arrival__c2_rho09/scs/seed0"
    ),
}
LAMBDA_01_VAL = (
    ROOT / "outputs_timed_isolation_lam01/runs/timed_arrival__c2_rho09/scs/seed0/eval_val.json"
)
WINDOWS = [4, 5, 6, 7, 8, 10, 12, 15]


def load_eval(run: Path, phase: str) -> dict:
    path = run / f"eval_{phase}.json"
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text())


def split_row(data: dict, split: str) -> dict:
    return next(row for row in data["rows"] if row["split"] == split)


def rescore(data: dict, split: str, window: int, spatial_tol: float) -> float:
    episodes = [row for row in data["episodes"] if row["split"] == split]
    return float(
        np.mean(
            [
                row["final_err"] < spatial_tol
                and abs(row["timing_err"]) <= window
                and not row["truncated"]
                for row in episodes
            ]
        )
    )


def main() -> None:
    cfg = load_config(["env=timed_arrival", "condition=c2_rho09", "seed=0"])
    meta = json.loads((dataset_dir(cfg) / "meta.json").read_text())
    evaluations = {
        name: {phase: load_eval(path, phase) for phase in ("val", "test")}
        for name, path in RUNS.items()
    }
    result = {
        "scope": "precommitted seed-0 pilot; not a multi-seed comparison",
        "task": {
            "expert_success": meta["expert_success"],
            "physics_pairs_kept": meta["physics_pairs_kept"],
            "mean_first_action_delta_px": meta["mean_first_action_delta_px"],
        },
        "primary_window_steps": cfg.env.target_window,
        "reversed": {
            phase: {name: split_row(evaluations[name][phase], "reversed") for name in evaluations}
            for phase in ("val", "test")
        },
        "reversed_success_by_timing_window": {
            phase: {
                name: {
                    str(window): rescore(
                        evaluations[name][phase], "reversed", window, cfg.env.success_tol
                    )
                    for window in WINDOWS
                }
                for name in evaluations
            }
            for phase in ("val", "test")
        },
        "response_weight_validation": {
            "0.001": split_row(evaluations["SCS (response-only)"]["val"], "reversed"),
            "0.01": split_row(json.loads(LAMBDA_01_VAL.read_text()), "reversed"),
        },
    }

    result_dir = ROOT / "results/timed_arrival_pilot"
    figure_dir = ROOT / "report/figures"
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "seed0_summary.json").write_text(json.dumps(result, indent=2) + "\n")

    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.25))

    kept = meta["physics_pairs_kept"]
    coverage = [kept[mu]["frac"] for mu in ("mu_low", "mu_high")] + [kept["total"]["frac"]]
    axes[0].bar(["Low origin", "High origin", "Overall"], np.multiply(coverage, 100))
    axes[0].axhline(35, color="0.35", linestyle="--", linewidth=1, label="pilot gate")
    axes[0].set_ylabel("Retained physics pairs (%)")
    axes[0].set_ylim(0, 60)
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].set_title("A  Reachable-pair coverage")

    colors = {
        "BC": "#777777",
        "BC + true friction": "#2ca02c",
        "Inv (response-only)": "#1f77b4",
        "SCS (response-only)": "#d62728",
    }
    rescored = result["reversed_success_by_timing_window"]["test"]
    for name, color in colors.items():
        axes[1].plot(
            WINDOWS,
            [100 * rescored[name][str(window)] for window in WINDOWS],
            marker="o",
            linewidth=1.8,
            markersize=3.5,
            label=name,
            color=color,
        )
    axes[1].axvline(cfg.env.target_window, color="0.35", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Allowed timing error (steps)")
    axes[1].set_ylabel("Reversed success (%)")
    axes[1].set_ylim(0, 100)
    axes[1].legend(frameon=False, fontsize=7)
    axes[1].set_title("B  Learned-policy ceiling")

    scatter_names = [
        "Inv (full pool)",
        "SCS (full pool)",
        "Inv (response-only)",
        "SCS (response-only)",
    ]
    markers = ["o", "o", "s", "s"]
    for name, marker in zip(scatter_names, markers, strict=True):
        row = result["reversed"]["test"][name]
        is_scs = name.startswith("SCS")
        axes[2].scatter(
            row["pre"],
            100 * row["success"],
            marker=marker,
            s=48,
            color="#d62728" if is_scs else "#1f77b4",
            label=name,
        )
    axes[2].set_xlabel("Physical response error (lower is better)")
    axes[2].set_ylabel("Reversed success (%)")
    axes[2].set_xlim(0.35, 0.9)
    axes[2].set_ylim(30, 58)
    axes[2].legend(frameon=False, fontsize=6.6, loc="lower right")
    axes[2].set_title("C  Response fit vs. behavior")

    fig.suptitle("Timed-arrival diagnostic (seed 0; exploratory pilot)", fontweight="bold")
    fig.tight_layout()
    for suffix in ("png", "pdf"):
        fig.savefig(figure_dir / f"timed_arrival_pilot.{suffix}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(result_dir / "seed0_summary.json")
    print(figure_dir / "timed_arrival_pilot.png")


if __name__ == "__main__":
    main()
