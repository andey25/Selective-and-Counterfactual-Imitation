"""Gate G4 / M6: choose sigma_read from bc on C2 rho = 0.9, val episodes only.

Reads outputs/m6/sr<sigma>/results_val.jsonl and each run's eval_val.json (made by
scripts/m6_sigma_sweep.sh). Per sigma: success on id / balanced / reversed (mean ± 95% CI over
seeds), the paired id − reversed gap, signed final error on reversed split by true friction (to
check that failures are wrong-friction errors), and the ideal-policy reference rows.

Decision rule, fixed before the runs: pick the smallest sigma whose bc val success on reversed is
at least 20 points below its val success on id (on the seed means). If none qualifies, report
and stop.

Signed error > 0 is overshoot. A bc that reads friction from color believes mu_high on a green
mu_low disk and releases too late, overshooting (G2(a): +88 px for the expert told mu_high on
mu_low), and believes mu_low on a red mu_high disk and releases too early, undershooting (G2(a):
−78 px).

Usage: python scripts/check_shortcut.py [--sigmas 30 40 50] [--gap 20]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scs.config import load_config
from scs.reference import reference_rows

ROOT = Path(__file__).resolve().parents[1]
COND = "c2_rho09"
SPLITS = ("id", "balanced", "reversed")
OTHER_SPLITS = ("unseen_color", "interp", "extrap")
WRONG_FRICTION_SIGN = {"mu_low": +1.0, "mu_high": -1.0}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean_ci(x) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), T95.get(len(x) - 1, 1.96) * float(x.std(ddof=1)) / np.sqrt(len(x))


def fmt(mc: tuple[float, float], scale: float = 1.0, digits: int = 1, sign: bool = False) -> str:
    m, c = mc
    s = f"{scale * m:+.{digits}f}" if sign else f"{scale * m:.{digits}f}"
    return f"{s} ± {scale * c:.{digits}f}"


def load_rows(sigma: float) -> pd.DataFrame:
    path = ROOT / "outputs" / "m6" / f"sr{sigma:g}" / "results_val.jsonl"
    df = pd.DataFrame([json.loads(x) for x in path.read_text().splitlines() if x.strip()])
    df = df[(df.condition == COND) & (df.method == "bc") & (df.input_mode == "full")]
    return df.drop_duplicates(subset=["seed", "split"], keep="last")


def reversed_by_mu(sigma: float, seeds: list[int]) -> pd.DataFrame:
    """Per seed and true friction on the reversed split: success, median signed error."""
    rows = []
    for s in seeds:
        run = ROOT / "outputs" / "m6" / f"sr{sigma:g}" / "runs" / COND / "bc" / f"seed{s}"
        eps = json.loads((run / "eval_val.json").read_text())["episodes"]
        for mu in ("mu_low", "mu_high"):
            sub = [e for e in eps if e["split"] == "reversed" and e["mu"] == mu]
            fails = [e["signed_err"] for e in sub if not e["success"]]
            wrong = [np.sign(x) == WRONG_FRICTION_SIGN[mu] for x in fails]
            rows.append(
                {
                    "seed": s,
                    "mu": mu,
                    "n": len(sub),
                    "success": np.mean([e["success"] for e in sub]),
                    "signed_err": np.median([e["signed_err"] for e in sub]),
                    "n_fail": len(fails),
                    "n_wrong": int(np.sum(wrong)),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sigmas", nargs="+", type=float, default=[30.0, 40.0, 50.0])
    parser.add_argument("--gap", type=float, default=20.0, help="required id − reversed, points")
    args = parser.parse_args()
    cfg = load_config([f"condition={COND}"])

    lines = [
        "# G4 / M6: choosing sigma_read (bc on C2 rho = 0.9, val episodes)",
        "",
        f"Rule (fixed in advance): smallest sigma with id − reversed success ≥ {args.gap:g} "
        "points.",
        "",
        "## bc success (%), mean ± 95% CI over seeds",
        "",
        "| sigma | seeds | id | balanced | reversed | id − reversed (paired) | G4 |",
        "|---|---|---|---|---|---|---|",
    ]
    summary, chosen = [], None
    detail: dict[float, pd.DataFrame] = {}
    for sg in args.sigmas:
        df = load_rows(sg)
        piv = df.pivot(index="seed", columns="split", values="success").sort_index()
        st = {sp: mean_ci(piv[sp]) for sp in (*SPLITS, *OTHER_SPLITS) if sp in piv}
        gap = mean_ci(piv["id"] - piv["reversed"])
        ok = 100 * gap[0] >= args.gap
        if ok and chosen is None:
            chosen = sg
        summary.append(
            {"sigma_read": sg, "gap": gap[0], "pass": ok, **{k: v[0] for k, v in st.items()}}
        )
        lines.append(
            f"| {sg:g} | {len(piv)} | {fmt(st['id'], 100)} | {fmt(st['balanced'], 100)} | "
            f"{fmt(st['reversed'], 100)} | {fmt(gap, 100)} | {'pass' if ok else 'fail'} |"
        )
        detail[sg] = df

    lines += [
        "",
        "## Other splits (bc success %, for context)",
        "",
        "| sigma | " + " | ".join(OTHER_SPLITS) + " |",
        "|---|" + "---|" * len(OTHER_SPLITS),
    ]
    for sg, df in detail.items():
        piv = df.pivot(index="seed", columns="split", values="success")
        lines.append(
            f"| {sg:g} | " + " | ".join(fmt(mean_ci(piv[sp]), 100) for sp in OTHER_SPLITS) + " |"
        )

    lines += [
        "",
        "## Reversed split by true friction (signed final error px, > 0 = overshoot)",
        "",
        "On reversed, a mu_low disk is usually green (the training color of mu_high) and a mu_high "
        "disk usually red. Treated as the other friction, a mu_low disk overshoots and a mu_high "
        "disk undershoots (G2(a): +88 / −78 px).",
        "",
        "| sigma | true mu | success % | median signed err px | failures | "
        "failures in the wrong-friction direction |",
        "|---|---|---|---|---|---|",
    ]
    for sg, df in detail.items():
        rb = reversed_by_mu(sg, sorted(df.seed.unique()))
        for mu in ("mu_low", "mu_high"):
            r = rb[rb.mu == mu]
            nf, nw = int(r.n_fail.sum()), int(r.n_wrong.sum())
            lines.append(
                f"| {sg:g} | {mu} | {fmt(mean_ci(r.success), 100)} | "
                f"{fmt(mean_ci(r.signed_err), sign=True)} | {nf} / {int(r.n.sum())} | "
                f"{nw} / {nf} ({100 * nw / max(nf, 1):.0f}%) |"
            )

    lines += [
        "",
        "## Ideal-policy reference (friction-classification accuracy, not success)",
        "",
        "| sigma | split | probe only | probe + color | color-blind cost (id) / gain (reversed) |",
        "|---|---|---|---|---|",
    ]
    for sg in args.sigmas:
        for r in reference_rows(cfg, sg):
            if r["condition"] != COND:
                continue
            d = 100 * (r["probe_only"] - r["probe_color"])
            lines.append(
                f"| {sg:g} | {r['split']} | {100 * r['probe_only']:.1f}% | "
                f"{100 * r['probe_color']:.1f}% | {d:+.1f} pts |"
            )

    lines += [""]
    if chosen is None:
        lines.append(f"**No sigma passes G4** (gap ≥ {args.gap:g} points). Stop and report.")
    else:
        lines.append(f"**Chosen sigma_read = {chosen:g}** (smallest sigma passing G4).")
    text = "\n".join(lines)
    print(text)
    out = ROOT / "outputs" / "m6"
    (out / "g4_val.md").write_text(text + "\n")
    (out / "g4_val.json").write_text(json.dumps({"chosen": chosen, "rows": summary}, indent=2))


if __name__ == "__main__":
    main()
