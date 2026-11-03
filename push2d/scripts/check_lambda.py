"""Stage 2 step 1: choose the loss weights on C2 rho = 0.9, val balanced split, seeds 0-2.

Reads outputs/lambda/<method>_li<lambda_inv>_lr<lambda_resp>/results_val.jsonl (made by
scripts/stage2.sh). Rule, fixed before the runs: per method, the setting with the highest mean val
balanced success; settings within TIE_PTS points of the best count as tied and the lowest mean
median final error among them wins. `scs` only competes over lambda_resp, with lambda_inv fixed at
`inv`'s choice.

Usage: python scripts/check_lambda.py [--freeze]   (--freeze writes configs/method/<method>.yaml)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "lambda"
COND = "c2_rho09"
SPLIT = "balanced"
TIE_PTS = 1.0
TAG = re.compile(r"^(?P<method>[a-z_]+)_li(?P<li>[0-9.e+-]+)_lr(?P<lr>[0-9.e+-]+)$")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def ci95(x: pd.Series) -> float:
    n = len(x)
    return T95.get(n - 1, 1.96) * x.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")


def load(out: Path, cond: str) -> pd.DataFrame:
    rows = []
    for d in sorted(out.iterdir()):
        m = TAG.match(d.name)
        if not m or not (d / "results_val.jsonl").exists():
            continue
        for line in (d / "results_val.jsonl").read_text().splitlines():
            r = json.loads(line)
            if r["condition"] == cond and r["split"] == SPLIT:
                rows.append({**r, "lambda_inv": float(m["li"]), "lambda_resp": float(m["lr"])})
    df = pd.DataFrame(rows)
    return df.drop_duplicates(subset=["method", "lambda_inv", "lambda_resp", "seed"], keep="last")


def choose(sub: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    g = sub.groupby(["lambda_inv", "lambda_resp"])
    t = pd.DataFrame(
        {
            "seeds": g.size(),
            "success": g.success.mean(),
            "success_ci": g.success.agg(ci95),
            "final_err": g.final_err.mean(),
            "final_err_ci": g.final_err.agg(ci95),
            "pre": g.pre.mean(),
            "nie": g.nie.mean(),
        }
    ).reset_index()
    tied = t[t.success >= t.success.max() - TIE_PTS / 100]
    return t, tied.sort_values("final_err").iloc[0]


def set_lambdas(method: str, li: float, lr: float) -> None:
    path = ROOT / "configs" / "method" / f"{method}.yaml"
    text = path.read_text()
    text = re.sub(r"(?m)^lambda_inv:.*$", f"lambda_inv: {li:g}", text)
    text = re.sub(r"(?m)^lambda_resp:.*$", f"lambda_resp: {lr:g}", text)
    path.write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--out", default=str(OUT), help="grid directory (default outputs/lambda)")
    parser.add_argument("--cond", default=COND)
    args = parser.parse_args()
    out = Path(args.out)
    df = load(out, args.cond)
    lines = [
        f"# Loss-weight choice ({args.cond}, val {SPLIT} split)",
        "",
        f"Rule: highest mean success; within {TIE_PTS:g} point(s) of the best counts as a tie, "
        "broken by the lowest median final error. `scs` uses `inv`'s lambda_inv.",
        "",
        "| method | lambda_inv | lambda_resp | seeds | success % | median final err px | PRE | "
        "NIE px | chosen |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    chosen = {}
    for method in ("inv", "inv_all", "scs"):
        sub = df[df.method == method] if len(df) else df
        if method == "scs" and "inv" in chosen:
            sub = sub[sub.lambda_inv == chosen["inv"]["lambda_inv"]]
        if not len(sub):
            continue
        t, best = choose(sub)
        chosen[method] = {"lambda_inv": best.lambda_inv, "lambda_resp": best.lambda_resp}
        for _, r in t.iterrows():
            mark = (r.lambda_inv, r.lambda_resp) == (best.lambda_inv, best.lambda_resp)
            lines.append(
                f"| {method} | {r.lambda_inv:g} | {r.lambda_resp:g} | {r.seeds} | "
                f"{100 * r.success:.1f} ± {100 * r.success_ci:.1f} | "
                f"{r.final_err:.2f} ± {r.final_err_ci:.2f} | {r.pre:.3f} | {r.nie:.2f} | "
                f"{'**yes**' if mark else ''} |"
            )
    text = "\n".join(lines)
    print(text)
    print(json.dumps(chosen))
    (out / "lambda_val.md").write_text(text + "\n")
    (out / "lambda_val.json").write_text(json.dumps(chosen, indent=2))
    if args.freeze:
        for method, lam in chosen.items():
            set_lambdas(method, lam["lambda_inv"], lam["lambda_resp"])
            print(f"froze configs/method/{method}.yaml: {lam}")


if __name__ == "__main__":
    main()
