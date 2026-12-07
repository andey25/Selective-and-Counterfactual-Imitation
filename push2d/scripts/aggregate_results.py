"""Aggregate outputs/results.jsonl into mean ± 95% CI tables, with ideal-policy reference rows.

Usage: python scripts/aggregate_results.py [config overrides]
Writes outputs/results_table.{csv,md}. Re-evaluated runs: the last line per (run, split) wins.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from scs.config import load_config
from scs.reference import reference_rows

KEY = ["condition", "pair_frac", "method", "input_mode", "split"]
METRICS = ["success", "final_err", "signed_err", "timing_abs_err", "truncated", "nie", "pre"]
# Two-sided 95% Student-t quantiles by degrees of freedom.
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci95(x: pd.Series) -> float:
    x = x.dropna()
    n = len(x)
    if n < 2:
        return float("nan")
    return T95.get(n - 1, 1.96) * x.std(ddof=1) / np.sqrt(n)


def fmt(mean: float, ci: float, pct: bool) -> str:
    if np.isnan(mean):
        return "–"
    scale = 100 if pct else 1
    s = f"{scale * mean:.1f}" if pct else f"{mean:.2f}"
    return s if np.isnan(ci) else f"{s} ± {scale * ci:.1f}" if pct else f"{s} ± {ci:.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--phase", default="test", choices=["test", "val"])
    args = parser.parse_args()
    cfg = load_config(args.overrides)
    out = cfg.abs_path(cfg.output_dir)
    suffix = "" if args.phase == "test" else f"_{args.phase}"
    lines = (out / f"results{suffix}.jsonl").read_text().splitlines()
    df = pd.DataFrame([json.loads(x) for x in lines if x.strip()])
    df = df.drop_duplicates(subset=[*KEY, "seed"], keep="last")
    # Older release-task results predate the timing diagnostic. Keep them aggregatable while
    # exposing the metric for timed-arrival experiments.
    for metric in METRICS:
        if metric not in df:
            df[metric] = np.nan
    df[METRICS] = df[METRICS].astype(float)

    g = df.groupby(KEY, sort=False)
    table = g[METRICS].mean().add_suffix("_mean")
    table = table.join(g[METRICS].agg(ci95).add_suffix("_ci95"))
    table["n_seeds"] = g.size()
    table = table.reset_index()

    ref = pd.DataFrame(reference_rows(cfg))
    ref_rows = []
    for _, r in ref[ref["condition"].isin(df["condition"].unique())].iterrows():
        for kind in ("probe_only", "probe_color"):
            ref_rows.append(
                {
                    "condition": r["condition"],
                    "method": f"ideal_{kind}",
                    "input_mode": "reference",
                    "split": r["split"],
                    "friction_acc": r[kind],
                    "sigma_read": r["sigma_read"],
                }
            )
    table.to_csv(out / f"results_table{suffix}.csv", index=False)
    pd.DataFrame(ref_rows).to_csv(out / "results_reference.csv", index=False)

    md = []
    for cond, sub in table.groupby("condition", sort=False):
        md += [f"## {cond}", ""]
        md += [
            "| method | input | pair_frac | split | seeds | success % | final err px | "
            "signed err px | timing err steps | truncated % | NIE px | PRE |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for _, r in sub.iterrows():
            cells = [
                fmt(r[f"{m}_mean"], r[f"{m}_ci95"], m in ("success", "truncated")) for m in METRICS
            ]
            md.append(
                f"| {r['method']} | {r['input_mode']} | {r['pair_frac']:g} | {r['split']} | "
                f"{r['n_seeds']} | " + " | ".join(cells) + " |"
            )
        refs = [x for x in ref_rows if x["condition"] == cond]
        if refs:
            md += [
                "",
                f"Ideal-policy reference (friction-classification accuracy at sigma_read = "
                f"{refs[0]['sigma_read']:g}; a bound on reading friction, not a success rate):",
                "",
                "| reference | split | accuracy % |",
                "|---|---|---|",
            ]
            md += [
                f"| {x['method']} | {x['split']} | {100 * x['friction_acc']:.1f} |" for x in refs
            ]
        md.append("")
    (out / f"results_table{suffix}.md").write_text("\n".join(md))
    print("\n".join(md))
    print(f"wrote {out}/results_table{suffix}.{{csv,md}} and results_reference.csv")


if __name__ == "__main__":
    main()
