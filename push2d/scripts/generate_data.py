"""Generate the dataset for one (condition, seed) into data/<condition>[_pf<x>]/seed<k>/.

Usage: python scripts/generate_data.py condition=c1 seed=0 [data.pair_frac=0.2] [--workers 16]
"""

from __future__ import annotations

import argparse
import json
import time

from scs.config import load_config
from scs.data import generate_dataset, write_dataset
from scs.utils.io import dataset_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("overrides", nargs="*")
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.overrides)
    out = dataset_dir(cfg)

    t0 = time.time()
    ds = generate_dataset(cfg, n_workers=args.workers)
    write_dataset(ds, out, cfg)
    m = ds.meta
    print(f"== {m['condition']} seed {m['seed']} -> {out} ({time.time() - t0:.0f}s) ==")
    print(f"expert success {m['expert_success']:.1%}, truncation {m['expert_truncation']:.1%}")
    print(f"anchors {m['n_anchors']}, samples by source {m['samples_by_source']}")
    print(f"nuisance pairs {m['n_nuisance_pairs']}, physics pairs {m['n_physics_pairs']}")
    print("physics pairs kept:", json.dumps(m["physics_pairs_kept"]))
    print("mean first-action delta px:", json.dumps(m["mean_first_action_delta_px"]))
    for k, v in m["correlation"].items():
        print(f"correlation {k:13s}: {json.dumps(v)}")


if __name__ == "__main__":
    main()
