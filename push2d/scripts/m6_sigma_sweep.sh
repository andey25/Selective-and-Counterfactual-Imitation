#!/bin/bash
# M6 (Gate G4): bc on C2 rho = 0.9 at each candidate sigma_read, seeds 0-2, val episodes only.
# Each sigma gets its own data and output tree, so the sweep never touches data/ or results*.jsonl:
#   data/m6/sr<sigma>/..., outputs/m6/sr<sigma>/{runs,results_val.jsonl}
# Data and pair caches are built per sigma first (CPU), then all bc runs train at once on the GPU.
#
# Usage: scripts/m6_sigma_sweep.sh ["30 40 50"] ["0 1 2"]
# Report: python scripts/check_shortcut.py
set -eo pipefail
cd "$(dirname "$0")/.."

sigmas=${1:-"30 40 50"}
seeds=${2:-"0 1 2"}
cond=c2_rho09
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

ov() { echo "env.sigma_read=$1 data_dir=data/m6/sr$1 output_dir=outputs/m6/sr$1"; }

for sg in $sigmas; do
    for s in $seeds; do
        if [ ! -f "data/m6/sr$sg/$cond/seed$s/meta.json" ]; then
            # shellcheck disable=SC2046
            python scripts/generate_data.py "condition=$cond" "seed=$s" $(ov "$sg")
        fi
    done
    # shellcheck disable=SC2046
    python -m scs.evaluate --prebuild "condition=$cond" $(ov "$sg")
done

logdir=outputs/m6/logs
mkdir -p "$logdir"
jobs_file=$(mktemp)
for sg in $sigmas; do
    for s in $seeds; do
        echo "$sg $s" >> "$jobs_file"
    done
done
n=$(wc -l < "$jobs_file")
echo "$(date) launching $n bc runs at once; logs in $logdir"
export cond logdir
xargs -P "$n" -L 1 bash -c '
    sg=$0; s=$1
    if python -m scs.train condition=$cond method=bc seed=$s train.eval_workers=2 \
        env.sigma_read=$sg data_dir=data/m6/sr$sg output_dir=outputs/m6/sr$sg \
        --eval val > "$logdir/sr${sg}_seed${s}.log" 2>&1; then
        echo "$(date +%T) done   sigma $sg seed $s"
    else
        echo "$(date +%T) FAILED sigma $sg seed $s (see $logdir/sr${sg}_seed${s}.log)"
    fi
' < "$jobs_file"
rm -f "$jobs_file"
echo "$(date) all runs finished"
