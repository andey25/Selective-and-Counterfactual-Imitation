"""Plot training curves (each loss term vs. step) from one or more runs' log.csv.

Usage: python scripts/plot_curves.py outputs/runs/c0/bc/seed0 [more runs] [--out path.png]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

TERMS = ("bc", "inv", "resp", "inv_phys")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    logs = {Path(r): pd.read_csv(Path(r) / "log.csv") for r in args.runs}
    terms = [t for t in TERMS if any((df[t] > 0).any() for df in logs.values())]
    if all("grad_norm" in df for df in logs.values()):
        terms.append("grad_norm")
    fig, axes = plt.subplots(1, len(terms) + 1, figsize=(4.2 * (len(terms) + 1), 3.4))
    for run, df in logs.items():
        label = "/".join(run.parts[-3:])
        for ax, t in zip(axes, terms, strict=False):
            ax.plot(df["step"], df[t], label=label, lw=0.8)
            ax.set_title("grad norm (pre-clip)" if t == "grad_norm" else f"L_{t}")
            ax.set_yscale("log")
            ax.set_xlabel("step")
        axes[-1].plot(df["step"], df["lr"], label=label)
        axes[-1].set_title("learning rate")
        axes[-1].set_xlabel("step")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    out = Path(args.out) if args.out else Path(args.runs[0]) / "curves.png"
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
