"""Ideal-policy reference table (see ``scs.reference``), with a Monte Carlo check of each value.

Usage: python scripts/bayes_reference.py [config overrides] [--sigmas 30,40,50]
Writes outputs/reference/bayes_reference.{json,md}.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from scs.config import load_config
from scs.reference import SPLIT_AGREE, probe_templates, reference_rows
from scs.utils.io import save_json
from scs.utils.seeding import np_rng

N_MC = 200_000


def monte_carlo(
    low: np.ndarray, high: np.ndarray, sigma: float, rho: float, agree: float
) -> dict[str, float]:
    """Sample noisy probes and colors and apply the exact posterior; empirical accuracies."""
    rng = np_rng(0, "bayes_mc", int(sigma * 1000), int(rho * 1000), int(agree * 1000))
    y = rng.integers(2, size=N_MC)  # 1 = mu_high
    color = np.where(rng.random(N_MC) < agree, y, 1 - y)  # the color that "goes with" y
    probes = np.where(y[:, None] == 1, high, low) + sigma * rng.standard_normal((N_MC, len(low)))
    llr = (probes - (low + high) / 2) @ (high - low) / sigma**2
    prior = math.log(rho / (1 - rho)) * np.where(color == 1, 1.0, -1.0)
    return {
        "probe_only": float(np.mean((llr > 0) == (y == 1))),
        "probe_color": float(np.mean((llr + prior > 0) == (y == 1))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--sigmas", default="30,40,50")
    args = parser.parse_args()
    cfg = load_config(args.overrides)
    sigmas = sorted({float(s) for s in args.sigmas.split(",")} | {cfg.env.sigma_read})
    low, high = probe_templates(cfg)
    dist = float(np.linalg.norm(high - low))

    rows = []
    for sigma in sigmas:
        for r in reference_rows(cfg, sigma):
            rho = 0.5 if r["rho"] is None else r["rho"]
            mc = monte_carlo(low, high, sigma, rho, SPLIT_AGREE[r["split"]](rho))
            rows.append(
                {**r, "mc_probe_only": mc["probe_only"], "mc_probe_color": mc["probe_color"]}
            )

    lines = [
        f"Ideal friction-classification accuracy (mu_low vs mu_high), ||Δprobe|| = {dist:.1f} px,",
        f"current sigma_read = {cfg.env.sigma_read:g}. Bounds on reading friction, not success",
        f"rates. MC = Monte Carlo check ({N_MC} samples).",
        "",
        "| sigma_read | condition | split | probe only | probe + color | MC probe only | "
        "MC probe + color |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['sigma_read']:g} | {r['condition']} | {r['split']} | {r['probe_only']:.1%} | "
        f"{r['probe_color']:.1%} | {r['mc_probe_only']:.1%} | {r['mc_probe_color']:.1%} |"
        for r in rows
    ]
    lines += [
        "",
        "Cost of ignoring color in distribution, and gain on reversed (C2, ρ = 0.9):",
        "",
        "| sigma_read | probe only | probe + color id | probe + color reversed | id cost | "
        "reversed gain |",
        "|---|---|---|---|---|---|",
    ]
    for sigma in sigmas:
        by = {
            r["split"]: r for r in rows if r["sigma_read"] == sigma and r["condition"] == "c2_rho09"
        }
        po, pid, prev = (
            by["id"]["probe_only"],
            by["id"]["probe_color"],
            by["reversed"]["probe_color"],
        )
        lines.append(
            f"| {sigma:g} | {po:.1%} | {pid:.1%} | {prev:.1%} | {100 * (pid - po):.1f} pts | "
            f"{100 * (po - prev):.1f} pts |"
        )
    text = "\n".join(lines)
    print(text)

    out = cfg.abs_path(cfg.output_dir) / "reference"
    save_json(out / "bayes_reference.json", {"probe_dist_px": dist, "rows": rows})
    (out / "bayes_reference.md").write_text(text + "\n")
    print(f"\nwrote {out}/bayes_reference.{{json,md}}")


if __name__ == "__main__":
    main()
