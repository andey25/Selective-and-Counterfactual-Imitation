"""Summarize the five-seed timed-arrival comparison with elapsed time in the observation."""

from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluate_timed_timeobs import CONDITION, ROOT, RUNS
from scs.config import load_config

SEEDS = list(range(5))
PHASES = ("val", "test")
SPLITS = ("reversed", "id")
TCRIT_95_DF4 = 2.7764451051977987
RESULT_DIR = ROOT / "results" / "timed_arrival_timeobs"
FIG_DIR = ROOT / "report" / "figures"


def mean_ci(values: list[float]) -> dict[str, float]:
    if len(values) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} seeds, got {len(values)}")
    a = np.asarray(values, dtype=float)
    half = TCRIT_95_DF4 * float(a.std(ddof=1)) / np.sqrt(len(a))
    return {"mean": float(a.mean()), "ci95_halfwidth": float(half)}


def rescore(episodes: list[dict], split: str, window: int, spatial_tol: float) -> float:
    e = [row for row in episodes if row["split"] == split]
    if len(e) != 200:
        raise ValueError(f"expected 200 {split} episodes, got {len(e)}")
    return float(
        np.mean(
            [
                row["final_err"] < spatial_tol
                and abs(row["timing_err"]) <= window
                and not row["truncated"]
                for row in e
            ]
        )
    )


def load_records() -> list[dict]:
    cfg = load_config(["env=timed_arrival", "condition=c2_rho09"])
    records: list[dict] = []
    for seed in SEEDS:
        for method, (output_dir, run_name) in RUNS.items():
            run = ROOT / output_dir / "runs" / CONDITION / run_name / f"seed{seed}"
            for phase in PHASES:
                path = run / f"eval_{phase}.json"
                if not path.exists():
                    raise FileNotFoundError(path)
                data = json.loads(path.read_text())
                rows = {row["split"]: row for row in data["rows"]}
                if set(rows) != set(SPLITS):
                    raise ValueError(f"unexpected splits in {path}: {set(rows)}")
                for split in SPLITS:
                    row = rows[split]
                    records.append(
                        {
                            "seed": seed,
                            "method": method,
                            "phase": phase,
                            "split": split,
                            "success_4step": row["success"],
                            "success_10step": rescore(
                                data["episodes"], split, 10, cfg.env.success_tol
                            ),
                            "pre": row["pre"],
                            "nie_px": row["nie"],
                        }
                    )
    return records


def summaries(records: list[dict]) -> tuple[dict, dict]:
    by_condition: dict = {}
    for phase in PHASES:
        by_condition[phase] = {}
        for split in SPLITS:
            by_condition[phase][split] = {}
            for method in RUNS:
                group = [
                    r
                    for r in records
                    if r["phase"] == phase and r["split"] == split and r["method"] == method
                ]
                by_condition[phase][split][method] = {
                    metric: mean_ci([r[metric] for r in group])
                    for metric in ("success_4step", "success_10step", "pre", "nie_px")
                }

    paired: dict = {}
    for phase in PHASES:
        paired[phase] = {}
        for split in SPLITS:
            paired[phase][split] = {}
            for label, inv, scs in (
                ("full", "Inv/full", "SCS/full"),
                ("physics_twins_withheld", "Inv/isolated", "SCS/isolated"),
            ):
                paired[phase][split][label] = {}
                for metric in ("success_4step", "success_10step", "pre"):
                    diffs = []
                    for seed in SEEDS:
                        v_inv = next(
                            r[metric]
                            for r in records
                            if (r["phase"], r["split"], r["method"], r["seed"])
                            == (phase, split, inv, seed)
                        )
                        v_scs = next(
                            r[metric]
                            for r in records
                            if (r["phase"], r["split"], r["method"], r["seed"])
                            == (phase, split, scs, seed)
                        )
                        diffs.append(v_scs - v_inv)
                    paired[phase][split][label][metric] = mean_ci(diffs) | {"seeds": diffs}
    return by_condition, paired


def plot(records: list[dict], summary: dict) -> None:
    methods = ["Inv/full", "SCS/full", "Inv/isolated", "SCS/isolated"]
    labels = ["Inv\nfull pool", "SCS\nfull pool", "Inv\nwithheld", "SCS\nwithheld"]
    positions = [0, 1, 2.6, 3.6]
    colors = ["#1f77b4", "#d62728", "#1f77b4", "#d62728"]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.1))
    for ax, metric, ylabel, scale in (
        (axes[0], "success_4step", "Reversed success (%)", 100),
        (axes[1], "pre", "Physical-response error", 1),
    ):
        for pos, method, color in zip(positions, methods, colors, strict=True):
            vals = [
                r[metric]
                for r in records
                if r["method"] == method and r["phase"] == "test" and r["split"] == "reversed"
            ]
            point = summary["test"]["reversed"][method][metric]
            ax.scatter([pos] * len(vals), np.multiply(vals, scale), s=15, color=color, alpha=0.35)
            ax.errorbar(
                pos,
                point["mean"] * scale,
                yerr=point["ci95_halfwidth"] * scale,
                fmt="o",
                markersize=6,
                capsize=3,
                color=color,
            )
        ax.set_xticks(positions, labels)
        ax.set_ylabel(ylabel)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    oracle = summary["test"]["reversed"]["BC+true-friction"]["success_4step"]["mean"]
    axes[0].axhline(
        oracle * 100, color="0.3", linestyle="--", linewidth=1, label="True-friction BC"
    )
    axes[0].set_ylim(50, 100)
    axes[0].set_yticks([50, 60, 70, 80, 90, 100])
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].set_ylim(bottom=0)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"timed_arrival_timeobs.{suffix}", dpi=230, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    records = load_records()
    summary, paired = summaries(records)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with (RESULT_DIR / "per_seed.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    (RESULT_DIR / "summary.json").write_text(
        json.dumps(
            {
                "scope": (
                    "corrected timed-arrival follow-up; five seeds; "
                    "elapsed control time observed"
                ),
                "seeds": SEEDS,
                "summary": summary,
                "paired_scs_minus_inv": paired,
            },
            indent=2,
        )
        + "\n"
    )
    plot(records, summary)
    for method in RUNS:
        s = summary["test"]["reversed"][method]
        print(
            f"{method:19s} strict {100*s['success_4step']['mean']:5.1f}% "
            f"relaxed {100*s['success_10step']['mean']:5.1f}% PRE {s['pre']['mean']:.3f}"
        )
    for label in ("full", "physics_twins_withheld"):
        d = paired["test"]["reversed"][label]
        print(
            f"SCS-Inv {label}: strict {100*d['success_4step']['mean']:+.1f} "
            f"+/- {100*d['success_4step']['ci95_halfwidth']:.1f} points; "
            f"PRE {d['pre']['mean']:+.3f} +/- {d['pre']['ci95_halfwidth']:.3f}"
        )


if __name__ == "__main__":
    main()
