"""Gate G5 (C0 sanity): bc, bc_cf and inv agree on success and median error within 95% CI on id and
unseen_color. Also reports NIE, and the per-seed paired NIE difference of inv vs. each baseline,
separately on id (red/green twins, the colors in inv's pairs) and unseen_color (blue vs. red; blue
is in no pair).

Usage: python scripts/check_g5.py [--phase test|val] [config overrides]
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from scs.config import load_config

METHODS = ("bc", "bc_cf", "inv")
SPLITS = ("id", "unseen_color")
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def mean_ci(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float(x.mean()), float("nan")
    return float(x.mean()), T95.get(len(x) - 1, 1.96) * float(x.std(ddof=1)) / np.sqrt(len(x))


def overlap(a: tuple[float, float], b: tuple[float, float]) -> bool:
    return a[0] - a[1] <= b[0] + b[1] and b[0] - b[1] <= a[0] + a[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--phase", default="test", choices=["test", "val"])
    args = parser.parse_args()
    cfg = load_config(args.overrides)
    out = cfg.abs_path(cfg.output_dir)
    path = out / ("results.jsonl" if args.phase == "test" else f"results_{args.phase}.jsonl")
    df = pd.DataFrame([json.loads(x) for x in path.read_text().splitlines() if x.strip()])
    df = df[(df.condition == "c0") & (df.input_mode == "full") & df.method.isin(METHODS)]
    df = df.drop_duplicates(subset=["method", "seed", "split"], keep="last")

    lines = [f"# G5 (C0 sanity), {args.phase} episodes", ""]
    ok = True
    for split in SPLITS:
        sub = df[df.split == split]
        lines += [
            f"## {split}",
            "",
            "| method | seeds | success % | median final err px | NIE px |",
            "|---|---|---|---|---|",
        ]
        stats = {}
        for m in METHODS:
            r = sub[sub.method == m].sort_values("seed")
            stats[m] = {k: mean_ci(r[k].to_numpy()) for k in ("success", "final_err", "nie")}
            s = stats[m]
            lines.append(
                f"| {m} | {len(r)} | {100 * s['success'][0]:.1f} ± {100 * s['success'][1]:.1f} | "
                f"{s['final_err'][0]:.2f} ± {s['final_err'][1]:.2f} | "
                f"{s['nie'][0]:.2f} ± {s['nie'][1]:.2f} |"
            )
        for metric in ("success", "final_err"):
            for a, b in itertools.combinations(METHODS, 2):
                if not overlap(stats[a][metric], stats[b][metric]):
                    ok = False
                    lines.append(f"\n{metric}: {a} and {b} CIs do not overlap")
        lines += ["", "Paired NIE difference, inv − baseline (same seed), mean ± 95% CI:", ""]
        piv = sub.pivot(index="seed", columns="method", values="nie")
        for base in ("bc", "bc_cf"):
            d = (piv["inv"] - piv[base]).dropna().to_numpy()
            m, ci = mean_ci(d)
            rel = (piv["inv"] / piv[base]).dropna().mean()
            sig = "lower" if m + ci < 0 else ("higher" if m - ci > 0 else "no clear difference")
            lines.append(
                f"- vs. {base}: {m:+.2f} ± {ci:.2f} px (inv/{base} = {rel:.2f}×; {sig}; "
                f"inv lower on {int((d < 0).sum())}/{len(d)} seeds)"
            )
        lines.append("")
    lines.append(
        f"G5 {'PASS' if ok else 'FAIL'}: success and median error overlap within 95% CI "
        f"for all method pairs on {', '.join(SPLITS)}."
    )
    text = "\n".join(lines)
    print(text)
    (out / f"g5_{args.phase}.md").write_text(text + "\n")


if __name__ == "__main__":
    main()
