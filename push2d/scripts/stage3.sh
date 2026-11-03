#!/bin/bash
# Stage 3: extra analysis (C2 rho = 0.9, test and val, 5 seeds), with the frozen lambdas.
#   A. data at pair_frac 0.05 and 0.25 (0.10 is the Stage 2 data)
#   B. pair_frac sweep for bc_cf, inv, scs; reweighting controls bc_cf_pairw and inv_pairw at the
#      default pair_frac (lambda_resp = scs's choice, inv_pairw's lambda_inv = inv's choice)
#   C. tables, OOD breakdown, figures
# Usage: scripts/stage3.sh [max_parallel]
set -eo pipefail
cd "$(dirname "$0")/.."

par=${1:-16}
seeds="0 1 2 3 4"
fracs="0.05 0.25"
logdir=outputs/logs/stage3
mkdir -p "$logdir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

lam() { python -c "import json; print('%g' % json.load(open('outputs/lambda/lambda_val.json'))['$1']['$2'])"; }
lr=$(lam scs lambda_resp)
li=$(lam inv lambda_inv)
python - "$lr" "$li" <<'EOF'
import re, sys
from pathlib import Path
lr, li = sys.argv[1], sys.argv[2]
for name, lam_inv in (("bc_cf_pairw", "0.0"), ("inv_pairw", li)):
    p = Path(f"configs/method/{name}.yaml")
    t = re.sub(r"(?m)^lambda_inv:.*$", f"lambda_inv: {lam_inv}", p.read_text())
    p.write_text(re.sub(r"(?m)^lambda_resp:.*$", f"lambda_resp: {lr}", t))
    print(f"{name}: lambda_inv {lam_inv}, lambda_resp {lr}")
EOF

echo "== A. data ($(date)) =="
for f in $fracs; do
    for s in $seeds; do
        python scripts/generate_data.py condition=c2_rho09 "seed=$s" "data.pair_frac=$f" \
            > "$logdir/data_pf${f}_s$s.log"
        head -1 "$logdir/data_pf${f}_s$s.log"
    done
done

echo "== B. pair_frac sweep + reweighting controls ($(date)) =="
jobs=$logdir/jobs_B.txt
: > "$jobs"
for m in bc_cf_pairw inv_pairw; do
    for s in $seeds; do
        echo "c2_rho09_${m}_s$s condition=c2_rho09 method=$m seed=$s" >> "$jobs"
    done
done
for f in $fracs; do
    for m in scs inv bc_cf; do
        for s in $seeds; do
            echo "c2_rho09_pf${f}_${m}_s$s condition=c2_rho09 method=$m seed=$s data.pair_frac=$f" >> "$jobs"
        done
    done
done
# Mechanism (extra, val only): inv_pairw over the scs lambda_resp grid. If success falls with
# lambda as it does for scs, the cost comes from weighting the pair states, not the response term.
for w in 0.01 0.1 1 10; do
    for s in 0 1 2; do
        echo "lam_inv_pairw_li${li}_lr${w}_s$s condition=c2_rho09 method=inv_pairw seed=$s" \
            "method.lambda_inv=$li method.lambda_resp=$w output_dir=outputs/lambda_pairw/inv_pairw_li${li}_lr${w} EVAL=val" \
            >> "$jobs"
    done
done
scripts/run_jobs.sh "$jobs" "$par" "$logdir"

echo "== C. tables and figures ($(date)) =="
python scripts/aggregate_results.py
python scripts/aggregate_results.py --phase val
python scripts/check_stage2.py || true
python scripts/breakdown_ood.py
python scripts/plot_results.py
echo "== Stage 3 runs done ($(date)) =="
