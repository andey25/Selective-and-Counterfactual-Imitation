"""Stage 3 pair_frac sweep table (C2 rho = 0.9, test episodes, 5 seeds).

For pair_frac in {0.05, 0.10, 0.25}: success on id / reversed / unseen_color and reversed PRE for
`bc_cf`, `inv`, `scs`, plus the paired (same seed) differences scs − inv and scs − bc_cf.

Usage: python scripts/stage3_tables.py [--phase test|val]
Writes outputs/stage3_pair_frac_<phase>.md.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from check_stage2 import ROOT, mean_ci, num, pct

FRACS = (0.05, 0.10, 0.25)
METHODS = ("bc_cf", "inv", "scs")
SPLITS = ("id", "reversed", "unseen_color")


def sel(df: pd.DataFrame, frac: float, method: str, split: str) -> pd.DataFrame:
    r = df[
        np.isclose(df.pair_frac, frac)
        & (df.condition == "c2_rho09")
        & (df.method == method)
        & (df.split == split)
        & (df.input_mode == "full")
    ]
    return r.set_index("seed").sort_index()


def paired(a: pd.DataFrame, b: pd.DataFrame, col: str) -> tuple[tuple[float, float], int, int]:
    seeds = a.index.intersection(b.index)
    d = a.loc[seeds, col].astype(float) - b.loc[seeds, col].astype(float)
    return mean_ci(d), int((d > 0).sum()), len(seeds)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="test", choices=["test", "val"])
    args = parser.parse_args()
    name = "results.jsonl" if args.phase == "test" else f"results_{args.phase}.jsonl"
    lines = (ROOT / "outputs" / name).read_text().splitlines()
    df = pd.DataFrame([json.loads(x) for x in lines if x.strip()])
    df = df.drop_duplicates(
        subset=["condition", "pair_frac", "method", "input_mode", "seed", "split"], keep="last"
    )

    out = [
        f"# Stage 3: pair_frac sweep, C2 rho = 0.9 ({args.phase} episodes)",
        "",
        "Mean ± 95% CI over seeds. PRE on reversed (lower is better).",
        "",
        "| pair_frac | method | seeds | id % | reversed % | unseen_color % | reversed PRE |",
        "|---|---|---|---|---|---|---|",
    ]
    for f in FRACS:
        for m in METHODS:
            rows = {s: sel(df, f, m, s) for s in SPLITS}
            if rows["reversed"].empty:
                continue
            cells = [pct(mean_ci(rows[s].success)) for s in SPLITS]
            out.append(
                f"| {f:g} | {m} | {len(rows['reversed'])} | "
                + " | ".join(cells)
                + f" | {num(mean_ci(rows['reversed'].pre))} |"
            )

    out += [
        "",
        "Paired differences on reversed (same seed; count = seeds where scs is higher):",
        "",
        "| pair_frac | scs − inv success pts | scs − inv PRE | scs − bc_cf success pts |",
        "|---|---|---|---|",
    ]
    for f in FRACS:
        scs, inv, bcf = (sel(df, f, m, "reversed") for m in ("scs", "inv", "bc_cf"))
        if scs.empty:
            continue
        si, ki, n = paired(scs, inv, "success")
        sp, kp, _ = paired(scs, inv, "pre")
        sb, kb, nb = paired(scs, bcf, "success")
        out.append(
            f"| {f:g} | {pct(si, True)} ({ki}/{n}) | {num(sp, True)} ({kp}/{n}) | "
            f"{pct(sb, True)} ({kb}/{nb}) |"
        )

    text = "\n".join(out) + "\n"
    (ROOT / "outputs" / f"stage3_pair_frac_{args.phase}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
