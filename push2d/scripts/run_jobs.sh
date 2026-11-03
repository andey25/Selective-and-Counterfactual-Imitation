#!/bin/bash
# Run a list of train(+evaluate) jobs, several at once on the GPU.
#
# Usage: scripts/run_jobs.sh <jobs_file> <max_parallel> <logdir>
# Each line of <jobs_file>: <job_name> <config overrides...> [EVAL=test|val|both]
# The evaluation phase defaults to $EVAL_PHASE (default both). Returns non-zero if any job failed.
set -eo pipefail
cd "$(dirname "$0")/.."

jobs_file=$1
par=$2
logdir=$3
mkdir -p "$logdir"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 logdir EVAL_PHASE=${EVAL_PHASE:-both}
echo "$(date) launching $(wc -l < "$jobs_file") jobs, $par at a time; logs in $logdir"
xargs -P "$par" -L 1 bash -c '
    name=$0
    phase=$EVAL_PHASE
    args=()
    for a in "$@"; do
        case $a in EVAL=*) phase=${a#EVAL=} ;; *) args+=("$a") ;; esac
    done
    if python -m scs.train "${args[@]}" train.eval_workers=2 --eval "$phase" \
        > "$logdir/$name.log" 2>&1; then
        echo "$(date +%T) done   $name"
    else
        echo "$(date +%T) FAILED $name (see $logdir/$name.log)"
        exit 1
    fi
' < "$jobs_file"
echo "$(date) all jobs finished"
