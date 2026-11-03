"""Result figures from outputs/results.jsonl (test episodes, mean ± 95% CI over seeds).

- outputs/plots/success_<condition>.png: success by split and method
- outputs/plots/pre_nie_<condition>.png: PRE and NIE by method
- outputs/plots/pair_frac.png: success (id, reversed) and PRE vs. pair_frac on C2 rho = 0.9

Usage: python scripts/plot_results.py [--phase test|val]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAIR_FRAC = 0.10
CONDITIONS = {"c1": "C1 (ρ = 0.5)", "c2_rho07": "C2, ρ = 0.7", "c2_rho09": "C2, ρ = 0.9"}
METHODS = ("bc", "bc_cf", "inv", "scs", "inv_all", "bc_cf_pairw", "inv_pairw")
CONTROLS = (("bc", "oracle_mu"), ("bc", "no_probe"))
SPLITS = ("id", "balanced", "reversed", "unseen_color", "interp", "extrap")
COLORS = {
    "bc": "#7f7f7f",
    "bc_cf": "#1f77b4",
    "inv": "#2ca02c",
    "scs": "#d62728",
    "inv_all": "#9467bd",
    "bc_cf_pairw": "#17becf",
    "inv_pairw": "#bcbd22",
    "bc oracle_mu": "#000000",
    "bc no_probe": "#c7c7c7",
}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci95(x: pd.Series) -> float:
    x = x.dropna()
    return T95.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0


def load(phase: str) -> pd.DataFrame:
    name = "results.jsonl" if phase == "test" else f"results_{phase}.jsonl"
    rows = [json.loads(x) for x in (ROOT / "outputs" / name).read_text().splitlines() if x.strip()]
    df = pd.DataFrame(rows)
    key = ["condition", "pair_frac", "method", "input_mode", "seed", "split"]
    df = df.drop_duplicates(subset=key, keep="last")
    df["label"] = np.where(df.input_mode == "full", df.method, df.method + " " + df.input_mode)
    return df


def series(df: pd.DataFrame, cond: str) -> list[str]:
    sub = df[(df.condition == cond) & np.isclose(df.pair_frac, DEFAULT_PAIR_FRAC)]
    present = set(sub.label)
    order = [m for m in METHODS if m in present] + [
        f"{m} {mode}" for m, mode in CONTROLS if f"{m} {mode}" in present
    ]
    return order


def grouped_bars(
    ax, sub: pd.DataFrame, labels: list[str], groups: list[str], metric: str, scale=1.0
):
    width = 0.8 / len(labels)
    for i, lab in enumerate(labels):
        means, errs = [], []
        for g in groups:
            v = sub[(sub.label == lab) & (sub.split == g)][metric].astype(float)
            means.append(scale * v.mean() if len(v) else np.nan)
            errs.append(scale * ci95(v) if len(v) else 0.0)
        x = np.arange(len(groups)) + (i - (len(labels) - 1) / 2) * width
        ax.bar(x, means, width, yerr=errs, capsize=2, label=lab, color=COLORS.get(lab, None))
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="test", choices=["test", "val"])
    args = parser.parse_args()
    df = load(args.phase)
    out = ROOT / "outputs" / "plots"
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.phase == "test" else f"_{args.phase}"

    for cond, title in CONDITIONS.items():
        sub = df[(df.condition == cond) & np.isclose(df.pair_frac, DEFAULT_PAIR_FRAC)]
        if sub.empty:
            continue
        labels = series(df, cond)
        splits = [s for s in SPLITS if s in set(sub.split)]
        fig, ax = plt.subplots(figsize=(1.9 * len(splits) + 3, 4))
        grouped_bars(ax, sub, labels, splits, "success", 100)
        ax.set_ylabel("success %")
        ax.set_ylim(0, 105)
        ax.set_title(f"{title}: success by split ({args.phase}, mean ± 95% CI over seeds)")
        ax.legend(fontsize=7, ncol=2, loc="upper right")
        fig.tight_layout()
        fig.savefig(out / f"success_{cond}{suffix}.png", dpi=130)
        plt.close(fig)

        pre_split = "balanced" if cond == "c1" else "reversed"
        nie_splits = ["balanced"] if cond == "c1" else ["id"]
        nie_splits.append("unseen_color")
        fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
        grouped_bars(axes[0], sub, labels, [pre_split], "pre")
        axes[0].set_ylabel("PRE (lower is better)")
        axes[0].set_title(f"{title}: PRE on {pre_split}")
        grouped_bars(axes[1], sub, labels, nie_splits, "nie")
        axes[1].set_ylabel("NIE px (lower is better)")
        axes[1].set_title(f"{title}: NIE")
        axes[1].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(out / f"pre_nie_{cond}{suffix}.png", dpi=130)
        plt.close(fig)

    sub = df[(df.condition == "c2_rho09") & (df.input_mode == "full")]
    fracs = sorted(sub.pair_frac.unique())
    if len(fracs) > 1:
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
        for m in ("bc_cf", "inv", "scs"):
            for ax, (split, metric, scale) in zip(
                axes,
                (("reversed", "success", 100), ("id", "success", 100), ("reversed", "pre", 1)),
                strict=True,
            ):
                pts = []
                for f in fracs:
                    v = sub[(sub.method == m) & (sub.split == split) & np.isclose(sub.pair_frac, f)]
                    if len(v):
                        pts.append((f, scale * v[metric].mean(), scale * ci95(v[metric])))
                if pts:
                    f_, mu, ci = map(np.array, zip(*pts, strict=True))
                    ax.errorbar(f_, mu, yerr=ci, marker="o", capsize=3, label=m, color=COLORS[m])
        bc = df[(df.condition == "c2_rho09") & (df.label == "bc") & np.isclose(df.pair_frac, 0.1)]
        for ax, (split, metric, scale) in zip(
            axes,
            (("reversed", "success", 100), ("id", "success", 100), ("reversed", "pre", 1)),
            strict=True,
        ):
            v = bc[bc.split == split][metric]
            if len(v):
                ax.axhline(
                    scale * v.mean(), color=COLORS["bc"], ls="--", lw=1, label="bc (no pairs)"
                )
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xticks(fracs)
            ax.set_xticklabels([f"{f:g}" for f in fracs])
            ax.set_xlabel("pair_frac (fraction of episodes used as pair anchors)")
            ax.set_ylabel("PRE" if metric == "pre" else "success %")
            ax.set_title(f"C2 ρ = 0.9: {metric} on {split}")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"pair_frac{suffix}.png", dpi=130)
        plt.close(fig)
    lambda_dose_response(out)
    print(f"wrote figures to {out}")


def lambda_dose_response(out: Path) -> None:
    """Val balanced success vs. the weight of the pair term (C2 rho = 0.9, seeds 0-2)."""
    curves = {
        "scs (λ_resp, λ_inv = 10)": ("lambda", "scs_li10_lr", "scs"),
        "inv_pairw (pair-BC weight, λ_inv = 10)": (
            "lambda_pairw",
            "inv_pairw_li10_lr",
            "inv_pairw",
        ),
        "inv_all (λ_inv on both pair types)": ("lambda", "inv_all_li", "inv_all"),
    }
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label, (root, prefix, m) in curves.items():
        pts = []
        for d in (ROOT / "outputs" / root).glob(f"{prefix}*"):
            lam = float(d.name[len(prefix) :].split("_lr")[0])
            path = d / "results_val.jsonl"
            if not path.exists():
                continue
            rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
            v = pd.Series([r["success"] for r in rows if r["split"] == "balanced"])
            pts.append((lam, 100 * v.mean(), 100 * ci95(v)))
        if pts:
            lam, mu, ci = map(np.array, zip(*sorted(pts), strict=True))
            ax.errorbar(lam, mu, yerr=ci, marker="o", capsize=3, label=label, color=COLORS[m])
    ax.set_xscale("log")
    ax.set_xlabel("weight of the pair term")
    ax.set_ylabel("val balanced success %")
    ax.set_title("C2 ρ = 0.9: success vs. pair-term weight (val, 3 seeds)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "lambda_dose_response.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
