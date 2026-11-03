#!/bin/bash
# Extra ablation (C2 rho = 0.9): drop the physics twins and pairs from the BC pool
# (train.pool_physics_twins=false), so pair-based friction supervision reaches a policy only through
# the pair losses. Tests whether L_resp adds something when BC does not already contain both sides
# of every physics pair. lambda_inv = inv's choice (10) for inv and scs; scs's lambda_resp is
# re-chosen on val balanced (seeds 0-2) from the same 5-value grid and rule.
# Outputs: outputs/ablation_nophys/{lambda,runs,results*.jsonl}
# Usage: scripts/ablation_nophys.sh [max_parallel]
set -eo pipefail
cd "$(dirname "$0")/.."

par=${1:-16}
root=outputs/ablation_nophys
logdir=outputs/logs/ablation_nophys
mkdir -p "$logdir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
li=$(python -c "import json; print('%g' % json.load(open('outputs/lambda/lambda_val.json'))['inv']['lambda_inv'])")
common="condition=c2_rho09 train.pool_physics_twins=false method.lambda_inv"

echo "== A. scs lambda_resp grid (val) + bc_cf / inv main runs ($(date)) =="
jobs=$logdir/jobs_A.txt
: > "$jobs"
for lr in 0.001 0.01 0.1 1 10; do
    for s in 0 1 2; do
        echo "lam_scs_lr${lr}_s$s method=scs seed=$s $common=$li method.lambda_resp=$lr" \
            "output_dir=$root/lambda/scs_li${li}_lr${lr} EVAL=val" >> "$jobs"
    done
done
for s in 0 1 2 3 4; do
    echo "bc_cf_s$s method=bc_cf seed=$s condition=c2_rho09 train.pool_physics_twins=false output_dir=$root" >> "$jobs"
    echo "inv_s$s method=inv seed=$s $common=$li output_dir=$root" >> "$jobs"
done
scripts/run_jobs.sh "$jobs" "$par" "$logdir"

lr=$(python - "$root" <<'EOF'
import json, sys
from pathlib import Path
import numpy as np
best = []
for d in sorted(Path(sys.argv[1], "lambda").iterdir()):
    rows = [json.loads(x) for x in (d / "results_val.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r["split"] == "balanced"]
    best.append((np.mean([r["success"] for r in rows]), np.mean([r["final_err"] for r in rows]),
                 d.name.split("_lr")[1]))
    print(f"{d.name}: success {100 * best[-1][0]:.1f}%, median err {best[-1][1]:.2f} px",
          file=sys.stderr)
top = max(b[0] for b in best)
print(min((b for b in best if b[0] >= top - 0.01), key=lambda b: b[1])[2])
EOF
)
echo "scs lambda_resp (no physics twins in BC) = $lr"

echo "== B. scs main runs ($(date)) =="
jobs=$logdir/jobs_B.txt
: > "$jobs"
for s in 0 1 2 3 4; do
    echo "scs_s$s method=scs seed=$s $common=$li method.lambda_resp=$lr output_dir=$root" >> "$jobs"
done
scripts/run_jobs.sh "$jobs" "$par" "$logdir"
python scripts/aggregate_results.py "output_dir=$root"
echo "== ablation done ($(date)) =="
