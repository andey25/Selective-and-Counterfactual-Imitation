"""Evaluate the corrected timed-arrival study on fixed held-out splits.

Run after ``run_timed_timeobs_seed.sh`` has produced all requested checkpoints. Evaluations are
serial because each evaluation already uses a worker pool and shares cached counterfactual pairs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITION = "timed_arrival__c2_rho09"
RUNS = {
    "BC": ("outputs_timed_timeobs", "bc"),
    "BC+CF": ("outputs_timed_timeobs", "bc_cf"),
    "BC+true-friction": ("outputs_timed_timeobs", "bc_oracle_mu"),
    "Inv/full": ("outputs_timed_timeobs_full", "inv"),
    "SCS/full": ("outputs_timed_timeobs_full", "scs"),
    "Inv/isolated": ("outputs_timed_timeobs_isolation", "inv"),
    "SCS/isolated": ("outputs_timed_timeobs_isolation", "scs"),
}
SPLITS = {"reversed", "id"}


def complete(run: Path, phase: str) -> bool:
    path = run / f"eval_{phase}.json"
    if not path.exists():
        return False
    rows = json.loads(path.read_text())["rows"]
    return {row["split"] for row in rows} == SPLITS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--methods", nargs="+", choices=list(RUNS), default=list(RUNS))
    args = parser.parse_args()

    for seed in args.seeds:
        for label in args.methods:
            output_dir, method = RUNS[label]
            run = ROOT / output_dir / "runs" / CONDITION / method / f"seed{seed}"
            if not (run / "model.pt").exists():
                raise FileNotFoundError(f"missing checkpoint: {run / 'model.pt'}")
            for phase in ("val", "test"):
                if complete(run, phase):
                    continue
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "scs.evaluate",
                        f"run={run}",
                        "--phase",
                        phase,
                        "--splits",
                        "reversed,id",
                    ],
                    check=True,
                    cwd=ROOT,
                )


if __name__ == "__main__":
    main()
