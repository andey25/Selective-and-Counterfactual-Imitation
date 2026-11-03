"""C3 report (three training frictions), test episodes, 5 seeds.

Same tables and checks as Stage 2 (`check_stage2.py`), for c3_rho09 (headline) and c3_rho05
(C1-style: balanced is in distribution), plus success and median signed error per friction level:
training levels on `balanced`, interp (mu_lowmid 0.10, mu_midhigh 0.30) and extrap (mu_xlow,
mu_xhigh). Signed error > 0 = overshoot.

Usage: python scripts/c3_report.py   Writes outputs/c3_report_test.md (exit 1 if a check fails).
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from check_stage2 import ROOT, mean_ci, num, pct, sel

METHODS = ("bc", "bc_cf", "inv", "scs", "inv_all")
RUNS = (*METHODS, "bc_oracle_mu", "bc_no_probe")
LEVELS = (
    ("balanced", "mu_low"),
    ("balanced", "mu_mid"),
    ("balanced", "mu_high"),
    ("interp", "mu_lowmid"),
    ("interp", "mu_midhigh"),
    ("extrap", "mu_xlow"),
    ("extrap", "mu_xhigh"),
)


def load() -> pd.DataFrame:
    lines = (ROOT / "outputs" / "results.jsonl").read_text().splitlines()
    df = pd.DataFrame([json.loads(x) for x in lines if x.strip()])
    df = df[df.condition.str.startswith("c3_")]
    return df.drop_duplicates(
        subset=["condition", "method", "input_mode", "seed", "split"], keep="last"
    )


def split_table(df: pd.DataFrame, cond: str, splits: tuple[str, ...], pre_split: str) -> list[str]:
    out = [
        "| method | " + " | ".join(f"{s} %" for s in splits) + f" | {pre_split} PRE |",
        "|---|" + "---|" * (len(splits) + 1),
    ]
    for run in RUNS:
        m, mode = (run, "full") if run in METHODS else ("bc", run[3:])
        cells = [sel(df, cond, m, s, mode) for s in splits]
        if all(c.empty for c in cells):
            continue
        pre = sel(df, cond, m, pre_split, mode).pre
        out.append(
            f"| {run} | "
            + " | ".join(pct(mean_ci(c.success)) if len(c) else "–" for c in cells)
            + f" | {num(mean_ci(pre)) if len(pre) else '–'} |"
        )
    return out


def level_table(cond: str) -> list[str]:
    head = " | ".join(f"{lvl} % | {lvl} signed px" for _, lvl in LEVELS)
    out = [f"| method | seeds | {head} |", "|---|---|" + "---|" * (2 * len(LEVELS))]
    for run in RUNS:
        files = sorted((ROOT / "outputs" / "runs" / cond / run).glob("seed*/eval_test.json"))
        if not files:
            continue
        succ = {c: [] for c in LEVELS}
        signed = {c: [] for c in LEVELS}
        for f in files:
            eps = json.loads(f.read_text())["episodes"]
            for c in LEVELS:
                e = [x for x in eps if x["split"] == c[0] and x["mu"] == c[1]]
                if e:
                    succ[c].append(np.mean([x["success"] for x in e]))
                    signed[c].append(np.median([x["signed_err"] for x in e]))
        cells = []
        for c in LEVELS:
            s, g = mean_ci(succ[c]), mean_ci(signed[c])
            cells.append(f"{pct(s)} | {g[0]:+.1f} ± {g[1]:.1f}" if succ[c] else "– | –")
        out.append(f"| {run} | {len(files)} | " + " | ".join(cells) + " |")
    return out


def paired(df: pd.DataFrame, cond: str, split: str, a: str, b: str, col: str):
    x, y = sel(df, cond, a, split), sel(df, cond, b, split)
    seeds = x.index.intersection(y.index)
    d = x.loc[seeds, col].astype(float) - y.loc[seeds, col].astype(float)
    return mean_ci(d), int((d > 0).sum()), int((d < 0).sum()), len(seeds)


def main() -> None:
    df = load()
    ok = True
    out = ["# C3: three training frictions (test episodes, mean ± 95% CI over seeds)", ""]

    lam = ROOT / "outputs" / "lambda_c3" / "lambda_val.md"
    if lam.exists():
        out += [lam.read_text().replace("# ", "## ", 1), ""]

    out += ["## Checks (same rules as Stage 2)", ""]
    orc = sel(df, "c3_rho09", "bc", "reversed", "oracle_mu")
    if len(orc):
        s = mean_ci(orc.success)
        ok &= s[0] >= 0.90
        out.append(
            f"1. oracle_mu reversed {pct(s)}% (need ≥ 90%): {'PASS' if s[0] >= 0.9 else 'FAIL'}"
        )
    bc = sel(df, "c3_rho09", "bc", "reversed")
    nop = sel(df, "c3_rho09", "bc", "reversed", "no_probe")
    if len(bc) and len(nop):
        seeds = bc.index.intersection(nop.index)
        d = mean_ci(nop.loc[seeds].success - bc.loc[seeds].success)
        good = d[0] + d[1] < 0
        ok &= good
        out.append(
            f"2. no_probe − bc on reversed {pct(d, True)} pts (need CI < 0): "
            f"{'PASS' if good else 'FAIL'}"
        )
    out.append("3. c3_rho05 balanced ≥ 80% for every method (inv_all exempt):")
    for m in METHODS:
        r = sel(df, "c3_rho05", m, "balanced")
        if not len(r):
            continue
        s = mean_ci(r.success)
        good = s[0] >= 0.80
        if m != "inv_all":
            ok &= good
        out.append(f"   - {m}: {pct(s)}%: {'PASS' if good else 'FAIL'}")
    out.append("")

    out += ["## c3_rho09 (headline)", ""]
    out += split_table(df, "c3_rho09", ("id", "balanced", "reversed", "unseen_color"), "reversed")
    out.append("")
    if len(sel(df, "c3_rho09", "scs", "reversed")) and len(sel(df, "c3_rho09", "inv", "reversed")):
        (s, hi, _, n) = paired(df, "c3_rho09", "reversed", "scs", "inv", "success")
        (p, _, lo, _) = paired(df, "c3_rho09", "reversed", "scs", "inv", "pre")
        (sb, hb, _, nb) = paired(df, "c3_rho09", "reversed", "scs", "bc_cf", "success")
        out += [
            f"Paired scs − inv on reversed: success {pct(s, True)} pts (scs higher on {hi}/{n} "
            f"seeds), PRE {num(p, True)} (scs lower on {lo}/{n}). Paired scs − bc_cf: "
            f"{pct(sb, True)} pts ({hb}/{nb}).",
            "",
        ]
        ids = {m: mean_ci(sel(df, "c3_rho09", m, "id").success)[0] for m in METHODS}
        best = max((m for m in ids if m != "scs"), key=ids.get)
        out += [
            f"In-distribution cost: scs id {100 * ids['scs']:.1f}% vs. best other ({best}) "
            f"{100 * ids[best]:.1f}%.",
            "",
        ]

    out += ["## c3_rho05 (no correlation; balanced is in distribution)", ""]
    out += split_table(df, "c3_rho05", ("balanced", "unseen_color"), "balanced")
    out.append("")

    for cond in ("c3_rho09", "c3_rho05"):
        out += [f"## Success and median signed error per friction level, {cond}", ""]
        out += level_table(cond)
        out.append("")

    out.append(f"C3 checks: {'PASS' if ok else 'FAIL'}")
    text = "\n".join(out) + "\n"
    (ROOT / "outputs" / "c3_report_test.md").write_text(text)
    print(text)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
