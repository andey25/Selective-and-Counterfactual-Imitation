"""Stage 2 automatic checks and headline (test episodes, 5 seeds, default pair_frac).

Checks, fixed before the runs (exit code 1 if any fails):
1. `bc` with `oracle_mu` on C2 rho = 0.9 reaches >= 90% mean success on reversed.
2. `bc` with `no_probe` is clearly below `bc` on C2 rho = 0.9 reversed: the paired (same seed)
   difference no_probe − bc has its 95% CI entirely below 0.
3. On C1 every method except `inv_all` reaches >= 80% mean success on balanced (C1's
   in-distribution split). `inv_all` is reported but exempt: losing friction sensitivity is its
   expected failure.

Headline, in reading order: C2 rho = 0.9 reversed success and PRE for `scs` vs. `inv` (paired);
the in-distribution cost (`scs` on id vs. the best method); `inv_all` vs. the others on C1.

Usage: python scripts/check_stage2.py [--only controls] [--phase test|val]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PAIR_FRAC = 0.10
METHODS = ("bc", "bc_cf", "inv", "scs", "inv_all")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean_ci(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan")
    return float(x.mean()), T95.get(len(x) - 1, 1.96) * float(x.std(ddof=1)) / np.sqrt(len(x))


def pct(mc: tuple[float, float], sign: bool = False) -> str:
    m, c = mc
    return f"{100 * m:+.1f} ± {100 * c:.1f}" if sign else f"{100 * m:.1f} ± {100 * c:.1f}"


def num(mc: tuple[float, float], sign: bool = False) -> str:
    m, c = mc
    return f"{m:+.3f} ± {c:.3f}" if sign else f"{m:.3f} ± {c:.3f}"


def sel(df: pd.DataFrame, cond: str, method: str, split: str, mode: str = "full") -> pd.DataFrame:
    r = df[
        (df.condition == cond)
        & (df.method == method)
        & (df.split == split)
        & (df.input_mode == mode)
    ]
    return r.set_index("seed").sort_index()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None, choices=["controls"])
    parser.add_argument("--phase", default="test", choices=["test", "val"])
    args = parser.parse_args()
    name = "results.jsonl" if args.phase == "test" else f"results_{args.phase}.jsonl"
    lines = (ROOT / "outputs" / name).read_text().splitlines()
    df = pd.DataFrame([json.loads(x) for x in lines if x.strip()])
    df = df[np.isclose(df.pair_frac, DEFAULT_PAIR_FRAC)]
    df = df.drop_duplicates(
        subset=["condition", "method", "input_mode", "seed", "split"], keep="last"
    )

    out = [f"# Stage 2 checks ({args.phase} episodes)", ""]
    ok = True

    bc = sel(df, "c2_rho09", "bc", "reversed")
    orc = sel(df, "c2_rho09", "bc", "reversed", "oracle_mu")
    nop = sel(df, "c2_rho09", "bc", "reversed", "no_probe")
    s_orc = mean_ci(orc.success)
    c1 = s_orc[0] >= 0.90
    ok &= c1
    out.append(
        f"1. oracle_mu reversed success {pct(s_orc)}% over {len(orc)} seeds (need ≥ 90%): "
        f"{'PASS' if c1 else 'FAIL'}"
    )
    d = (nop.success - bc.success).dropna()
    s_d = mean_ci(d)
    c2 = len(d) > 1 and s_d[0] + s_d[1] < 0
    ok &= c2
    out.append(
        f"2. no_probe reversed {pct(mean_ci(nop.success))}% vs. bc {pct(mean_ci(bc.success))}%; "
        f"paired no_probe − bc {pct(s_d, sign=True)} pts over {len(d)} seeds "
        f"(need CI < 0): {'PASS' if c2 else 'FAIL'}"
    )

    if args.only != "controls":
        out.append("3. C1 balanced success ≥ 80% for every method (inv_all exempt):")
        for m in METHODS:
            r = sel(df, "c1", m, "balanced")
            s, p = mean_ci(r.success), mean_ci(r.pre)
            passed = s[0] >= 0.80
            if m == "inv_all":
                verdict = "PASS" if passed else "below 80% (exempt: expected failure mode)"
            else:
                ok &= passed
                verdict = "PASS" if passed else "FAIL"
            out.append(f"   - {m}: {pct(s)}% over {len(r)} seeds, PRE {num(p)}: {verdict}")

        out += [
            "",
            "## Headline: C2 rho = 0.9 (mean ± 95% CI over seeds)",
            "",
            "| method | reversed success % | reversed PRE | balanced success % | id success % |",
            "|---|---|---|---|---|",
        ]
        for m in METHODS:
            rv, bl, i_d = (sel(df, "c2_rho09", m, sp) for sp in ("reversed", "balanced", "id"))
            out.append(
                f"| {m} | {pct(mean_ci(rv.success))} | {num(mean_ci(rv.pre))} | "
                f"{pct(mean_ci(bl.success))} | {pct(mean_ci(i_d.success))} |"
            )
        scs, inv = sel(df, "c2_rho09", "scs", "reversed"), sel(df, "c2_rho09", "inv", "reversed")
        ds = (scs.success - inv.success).dropna()
        dp = (scs.pre - inv.pre).dropna()
        out += [
            "",
            f"Paired scs − inv on reversed: success {pct(mean_ci(ds), sign=True)} pts "
            f"(scs higher on {int((ds > 0).sum())}/{len(ds)} seeds), "
            f"PRE {num(mean_ci(dp), sign=True)} "
            f"(scs lower on {int((dp < 0).sum())}/{len(dp)} seeds).",
        ]
        ids = {m: mean_ci(sel(df, "c2_rho09", m, "id").success) for m in METHODS}
        best = max((m for m in METHODS if m != "scs"), key=lambda m: ids[m][0])
        gap = 100 * (ids[best][0] - ids["scs"][0])
        out.append(
            f"In-distribution cost: scs id {pct(ids['scs'])}% vs. best other ({best}) "
            f"{pct(ids[best])}%: {gap:+.1f} pts ({'within' if gap <= 3 else 'more than'} 3 points)."
        )
        out += [
            "",
            "## C1 (balanced = in distribution): does blanket invariance hurt?",
            "",
            "| method | balanced success % | balanced PRE |",
            "|---|---|---|",
        ]
        for m in METHODS:
            r = sel(df, "c1", m, "balanced")
            out.append(f"| {m} | {pct(mean_ci(r.success))} | {num(mean_ci(r.pre))} |")

    out += ["", f"Stage 2 checks: {'PASS' if ok else 'FAIL'}"]
    text = "\n".join(out)
    print(text)
    suffix = "_controls" if args.only else ""
    (ROOT / "outputs" / f"stage2_checks_{args.phase}{suffix}.md").write_text(text + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
