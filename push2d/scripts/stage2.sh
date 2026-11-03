#!/bin/bash
# Stage 2 (main experiment), run straight through; stops if a check fails.
#   A. data for C1 / C2 rho 0.7 / C2 rho 0.9, seeds 0-4, at the frozen sigma_read; pair caches
#   B. lambda_inv grid for inv and inv_all (C2 rho 0.9, seeds 0-2, val), alongside the
#      lambda-independent main runs (bc, bc_cf on all three conditions)
#   C. lambda_resp grid for scs at inv's lambda_inv, alongside the oracle_mu / no_probe controls;
#      then freeze the lambdas and run the control checks
#   D. inv, scs, inv_all main runs; then all checks and the result tables
# Usage: scripts/stage2.sh [max_parallel]
set -eo pipefail
cd "$(dirname "$0")/.."

par=${1:-16}
conds="c1 c2_rho07 c2_rho09"
seeds="0 1 2 3 4"
grid="0.1 1 10"
logdir=outputs/logs/stage2
mkdir -p "$logdir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "== A. data ($(date)) =="
for c in $conds; do
    for s in $seeds; do
        python scripts/generate_data.py "condition=$c" "seed=$s" > "$logdir/data_${c}_s$s.log"
        head -2 "$logdir/data_${c}_s$s.log"
    done
    python -m scs.evaluate --prebuild "condition=$c"
done

main_jobs() {  # main_jobs <methods...>: one line per (condition, method, seed)
    for c in c2_rho09 c1 c2_rho07; do
        for m in "$@"; do
            for s in $seeds; do
                echo "${c}_${m}_s$s condition=$c method=$m seed=$s"
            done
        done
    done
}

echo "== B. lambda_inv grid + bc/bc_cf main runs ($(date)) =="
jobs=$logdir/jobs_B.txt
: > "$jobs"
for li in $grid; do
    for m in inv inv_all; do
        for s in 0 1 2; do
            echo "lam_${m}_li${li}_s$s condition=c2_rho09 method=$m seed=$s method.lambda_inv=$li" \
                "method.lambda_resp=0 output_dir=outputs/lambda/${m}_li${li}_lr0 EVAL=val" >> "$jobs"
        done
    done
done
main_jobs bc bc_cf >> "$jobs"
scripts/run_jobs.sh "$jobs" "$par" "$logdir"

python scripts/check_lambda.py
li=$(python -c "import json; print('%g' % json.load(open('outputs/lambda/lambda_val.json'))['inv']['lambda_inv'])")
echo "inv lambda_inv = $li"

echo "== C. scs lambda_resp grid + controls ($(date)) =="
jobs=$logdir/jobs_C.txt
: > "$jobs"
for lr in $grid; do
    for s in 0 1 2; do
        echo "lam_scs_li${li}_lr${lr}_s$s condition=c2_rho09 method=scs seed=$s" \
            "method.lambda_inv=$li method.lambda_resp=$lr output_dir=outputs/lambda/scs_li${li}_lr${lr} EVAL=val" \
            >> "$jobs"
    done
done
for mode in oracle_mu no_probe; do
    for s in $seeds; do
        echo "c2_rho09_bc_${mode}_s$s condition=c2_rho09 method=bc seed=$s train.input_mode=$mode" >> "$jobs"
    done
done
scripts/run_jobs.sh "$jobs" "$par" "$logdir"

python scripts/check_lambda.py --freeze
python scripts/check_stage2.py --only controls

echo "== D. inv / scs / inv_all main runs ($(date)) =="
jobs=$logdir/jobs_D.txt
main_jobs inv scs inv_all > "$jobs"
scripts/run_jobs.sh "$jobs" "$par" "$logdir"

python scripts/aggregate_results.py
python scripts/aggregate_results.py --phase val
python scripts/check_stage2.py
echo "== Stage 2 done ($(date)) =="
