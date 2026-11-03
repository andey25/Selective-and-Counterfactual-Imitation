#!/bin/bash
# Stage 2b: re-tune after the L_resp reduction fix, with the same 5-value grid for every lambda.
#   A. lambda_inv in {0.001, 0.01} for inv and inv_all (0.1 / 1 / 10 exist from Stage 2; L_inv is
#      unchanged by the fix), C2 rho 0.9, seeds 0-2, val
#   B. lambda_resp in {0.001, 0.01, 0.1, 1, 10} for scs at inv's lambda_inv (new L_resp)
#   C. freeze; rerun the main runs (C1, C2 rho 0.7, C2 rho 0.9 x 5 seeds) of scs and of every
#      method whose chosen lambda changed; tables and checks
# Usage: scripts/stage2b.sh [max_parallel]
set -eo pipefail
cd "$(dirname "$0")/.."

par=${1:-16}
seeds="0 1 2 3 4"
logdir=outputs/logs/stage2b
mkdir -p "$logdir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

lam() { python -c "import json; print('%g' % json.load(open('outputs/lambda/lambda_val.json'))['$1']['$2'])"; }
old_inv=$(lam inv lambda_inv)
old_inv_all=$(lam inv_all lambda_inv)
echo "Stage 2 choices: inv $old_inv, inv_all $old_inv_all"

echo "== A. lambda_inv {0.001, 0.01} for inv / inv_all ($(date)) =="
jobs=$logdir/jobs_A.txt
: > "$jobs"
for li in 0.001 0.01; do
    for m in inv inv_all; do
        for s in 0 1 2; do
            echo "lam_${m}_li${li}_s$s condition=c2_rho09 method=$m seed=$s method.lambda_inv=$li" \
                "method.lambda_resp=0 output_dir=outputs/lambda/${m}_li${li}_lr0 EVAL=val" >> "$jobs"
        done
    done
done
scripts/run_jobs.sh "$jobs" "$par" "$logdir"
python scripts/check_lambda.py
li=$(lam inv lambda_inv)
echo "inv lambda_inv = $li"

echo "== B. scs lambda_resp grid at lambda_inv = $li ($(date)) =="
jobs=$logdir/jobs_B.txt
: > "$jobs"
for lr in 0.001 0.01 0.1 1 10; do
    for s in 0 1 2; do
        echo "lam_scs_li${li}_lr${lr}_s$s condition=c2_rho09 method=scs seed=$s" \
            "method.lambda_inv=$li method.lambda_resp=$lr output_dir=outputs/lambda/scs_li${li}_lr${lr} EVAL=val" \
            >> "$jobs"
    done
done
scripts/run_jobs.sh "$jobs" "$par" "$logdir"
python scripts/check_lambda.py --freeze

methods="scs"
[ "$li" != "$old_inv" ] && methods="$methods inv"
[ "$(lam inv_all lambda_inv)" != "$old_inv_all" ] && methods="$methods inv_all"
echo "== C. main reruns: $methods ($(date)) =="
jobs=$logdir/jobs_C.txt
: > "$jobs"
for c in c2_rho09 c1 c2_rho07; do
    for m in $methods; do
        for s in $seeds; do
            echo "${c}_${m}_s$s condition=$c method=$m seed=$s" >> "$jobs"
        done
    done
done
scripts/run_jobs.sh "$jobs" "$par" "$logdir"

python scripts/aggregate_results.py
python scripts/aggregate_results.py --phase val
python scripts/check_stage2.py || true
python scripts/breakdown_ood.py
echo "== Stage 2b done ($(date)) =="
