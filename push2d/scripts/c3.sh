#!/bin/bash
# C3: three training frictions (mu_low, mu_mid, mu_high), the final experiment.
#   A. data for c3_rho09 / c3_rho05, seeds 0-4; held-out pair caches
#   B. lambda_inv grid {0.001, 0.01, 0.1, 1, 10} for inv and inv_all (c3_rho09, val balanced,
#      seeds 0-2), alongside the lambda-independent main runs (bc, bc_cf; bc oracle_mu / no_probe)
#   C. lambda_resp grid for scs at inv's lambda_inv, alongside the inv / inv_all main runs
#   D. scs main runs; tables
# The C3 weights are passed as overrides: configs/method/*.yaml stay frozen at the C2 choice.
# Usage: scripts/c3.sh [max_parallel] [first_phase: A|C]   (C resumes after phase B)
set -eo pipefail
cd "$(dirname "$0")/.."

par=${1:-16}
start=${2:-A}
conds="c3_rho09 c3_rho05"
seeds="0 1 2 3 4"
grid="0.001 0.01 0.1 1 10"
lamdir=outputs/lambda_c3
logdir=outputs/logs/c3
mkdir -p "$logdir" "$lamdir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
lam() { python -c "import json; print('%g' % json.load(open('$lamdir/lambda_val.json'))['$1']['$2'])"; }
choose() { python scripts/check_lambda.py --out "$lamdir" --cond c3_rho09; }

main_jobs() {  # main_jobs <method> [overrides...]: one line per (condition, seed)
    local m=$1
    shift
    for c in $conds; do
        for s in $seeds; do
            echo "${c}_${m}_s$s condition=$c method=$m seed=$s${*:+ $*}"  # no trailing blank: xargs -L joins lines
        done
    done
}

if [ "$start" = A ]; then
echo "== A. data ($(date)) =="
for c in $conds; do
    for s in $seeds; do
        python scripts/generate_data.py "condition=$c" "seed=$s" > "$logdir/data_${c}_s$s.log"
    done
    python -m scs.evaluate --prebuild "condition=$c"
done

echo "== B. lambda_inv grid + bc / bc_cf / controls main runs ($(date)) =="
jobs=$logdir/jobs_B.txt
: > "$jobs"
for li in $grid; do
    for m in inv inv_all; do
        for s in 0 1 2; do
            echo "lam_${m}_li${li}_s$s condition=c3_rho09 method=$m seed=$s method.lambda_inv=$li" \
                "method.lambda_resp=0 output_dir=$lamdir/${m}_li${li}_lr0 EVAL=val" >> "$jobs"
        done
    done
done
main_jobs bc >> "$jobs"
main_jobs bc_cf >> "$jobs"
for mode in oracle_mu no_probe; do
    for s in $seeds; do
        echo "c3_rho09_bc_${mode}_s$s condition=c3_rho09 method=bc seed=$s train.input_mode=$mode" >> "$jobs"
    done
done
scripts/run_jobs.sh "$jobs" "$par" "$logdir"
fi
choose
li=$(lam inv lambda_inv)
li_all=$(lam inv_all lambda_inv)
echo "inv lambda_inv = $li, inv_all lambda_inv = $li_all"

echo "== C. lambda_resp grid at lambda_inv = $li + inv / inv_all main runs ($(date)) =="
jobs=$logdir/jobs_C.txt
: > "$jobs"
for lr in $grid; do
    for s in 0 1 2; do
        echo "lam_scs_li${li}_lr${lr}_s$s condition=c3_rho09 method=scs seed=$s" \
            "method.lambda_inv=$li method.lambda_resp=$lr output_dir=$lamdir/scs_li${li}_lr${lr} EVAL=val" \
            >> "$jobs"
    done
done
main_jobs inv "method.lambda_inv=$li method.lambda_resp=0" >> "$jobs"
main_jobs inv_all "method.lambda_inv=$li_all method.lambda_resp=0" >> "$jobs"
scripts/run_jobs.sh "$jobs" "$par" "$logdir"
choose
lr=$(lam scs lambda_resp)
echo "scs lambda_resp = $lr"

echo "== D. scs main runs ($(date)) =="
jobs=$logdir/jobs_D.txt
main_jobs scs "method.lambda_inv=$li method.lambda_resp=$lr" > "$jobs"
scripts/run_jobs.sh "$jobs" "$par" "$logdir"

python scripts/aggregate_results.py
python scripts/aggregate_results.py --phase val
python scripts/c3_report.py || true
echo "== C3 done ($(date)) =="
