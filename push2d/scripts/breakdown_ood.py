"""Out-of-range friction, per method (test episodes): `extrap` split into mu_xlow and mu_xhigh, and
`interp` (mu_mid) with its signed error (> 0 = overshoot). Per seed: success and median signed
final error; reported as mean ± 95% CI over seeds.

Usage: python scripts/breakdown_ood.py [--phase test|val]
Writes outputs/ood_breakdown_<phase>.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("c2_rho09", "c2_rho07", "c1")
METHODS = (
    "bc",
    "bc_cf",
    "inv",
    "scs",
    "inv_all",
    "bc_cf_pairw",
    "inv_pairw",
    "bc_oracle_mu",
    "bc_no_probe",
)
CELLS = (("interp", "mu_mid"), ("extrap", "mu_xlow"), ("extrap", "mu_xhigh"))
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean_ci(x) -> str:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return f"{x.mean():.1f}" if len(x) else "–"
    ci = T95.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean():+.1f} ± {ci:.1f}" if x.mean() < 0 else f"{x.mean():.1f} ± {ci:.1f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", default="test", choices=["test", "val"])
    args = parser.parse_args()
    head = " | ".join(f"{s} {mu} success % | {s} {mu} signed px" for s, mu in CELLS)
    lines = [
        f"# Out-of-range friction ({args.phase} episodes), mean ± 95% CI over seeds",
        "",
        "Training uses mu_low (0.06) and mu_high (0.50) only. interp = mu_mid (0.17); extrap = "
        "mu_xlow (0.04) and mu_xhigh (0.80). Signed error > 0 = overshoot.",
        "",
    ]
    for cond in CONDITIONS:
        lines += [f"## {cond}", "", f"| method | seeds | {head} |", "|---|---|" + "---|" * 6]
        for m in METHODS:
            runs = sorted((ROOT / "outputs" / "runs" / cond / m).glob("seed*"))
            files = [
                r / f"eval_{args.phase}.json"
                for r in runs
                if (r / f"eval_{args.phase}.json").exists()
            ]
            if not files:
                continue
            per = {c: ([], []) for c in CELLS}
            for f in files:
                eps = json.loads(f.read_text())["episodes"]
                for c in CELLS:
                    e = [x for x in eps if x["split"] == c[0] and x["mu"] == c[1]]
                    per[c][0].append(100 * np.mean([x["success"] for x in e]))
                    per[c][1].append(np.median([x["signed_err"] for x in e]))
            cells = " | ".join(f"{mean_ci(per[c][0])} | {mean_ci(per[c][1])}" for c in CELLS)
            lines.append(f"| {m} | {len(files)} | {cells} |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    (ROOT / "outputs" / f"ood_breakdown_{args.phase}.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
