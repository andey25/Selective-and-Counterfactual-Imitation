#!/bin/bash
# Train + evaluate (test and val) methods x seeds for one condition, several jobs at once on the GPU.
#
# Usage: scripts/run_condition.sh <condition> [methods] [seeds] [max_parallel] [overrides...]
#   scripts/run_condition.sh c0 "bc bc_cf inv" "0 1 2 3 4" 15
# Datasets that are missing are generated first; held-out pair caches are built once up front.
# Logs: outputs/logs/<condition>/<method>_seed<k>.log (override with LOGDIR=...).
# EVAL_PHASE=test|val|both (default both) picks the evaluation episodes.
set -eo pipefail
cd "$(dirname "$0")/.."

cond=$1
methods=${2:-"bc bc_cf inv scs inv_all"}
seeds=${3:-"0 1 2 3 4"}
par=${4:-8}
shift $(( $# < 4 ? $# : 4 ))
extra=("$@")

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in $seeds; do
    if ! python - "$cond" "$s" "${extra[@]}" <<'EOF'
import sys
from scs.config import load_config
from scs.utils.io import dataset_dir
cfg = load_config([f"condition={sys.argv[1]}", f"seed={sys.argv[2]}", *sys.argv[3:]])
sys.exit(0 if (dataset_dir(cfg) / "meta.json").exists() else 1)
EOF
    then
        python scripts/generate_data.py "condition=$cond" "seed=$s" "${extra[@]}"
    fi
done
python -m scs.evaluate --prebuild "condition=$cond" "${extra[@]}"

logdir=${LOGDIR:-outputs/logs/$cond}
mkdir -p "$logdir"
jobs_file=$(mktemp)
for m in $methods; do
    for s in $seeds; do
        echo "$m $s" >> "$jobs_file"
    done
done
echo "$(date) launching $(wc -l < "$jobs_file") jobs, $par at a time; logs in $logdir"
export cond logdir
export EXTRA="${extra[*]}" EVAL_PHASE=${EVAL_PHASE:-both}
xargs -P "$par" -L 1 bash -c '
    m=$0; s=$1
    if python -m scs.train condition=$cond method=$m seed=$s train.eval_workers=2 $EXTRA \
        --eval $EVAL_PHASE > "$logdir/${m}_seed${s}.log" 2>&1; then
        echo "$(date +%T) done   $m seed $s"
    else
        echo "$(date +%T) FAILED $m seed $s (see $logdir/${m}_seed${s}.log)"
    fi
' < "$jobs_file"
rm -f "$jobs_file"
echo "$(date) all jobs finished"
