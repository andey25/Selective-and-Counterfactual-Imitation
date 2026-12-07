#!/usr/bin/env bash
# Full-budget corrected timed-arrival comparison for one training seed.
# Evaluate the checkpoints separately so parallel runs do not launch overlapping rollout pools.
set -euo pipefail
cd "$(dirname "$0")/.."

seed="${1:?usage: run_timed_timeobs_seed.sh SEED}"
common=(
  env=timed_arrival
  condition=c2_rho09
  "seed=$seed"
  data_dir=data_timed_timeobs
  train.device=cpu
  train.eval_workers=8
)

if [[ ! -f "data_timed_timeobs/timed_arrival__c2_rho09/seed${seed}/meta.json" ]]; then
  .venv/bin/python scripts/generate_data.py "${common[@]}" --workers 4
fi

train_if_missing() {
  local output_dir="$1"
  local run_name="$2"
  shift 2
  if [[ -f "${output_dir}/runs/timed_arrival__c2_rho09/${run_name}/seed${seed}/model.pt" ]]; then
    return
  fi
  OMP_NUM_THREADS=1 .venv/bin/python -m scs.train "${common[@]}" \
    "output_dir=${output_dir}" "$@"
}

train_if_missing outputs_timed_timeobs_full inv method=inv
train_if_missing outputs_timed_timeobs_full scs method=scs method.lambda_resp=0.001
train_if_missing outputs_timed_timeobs_isolation inv method=inv \
  train.pool_physics_twins=false
train_if_missing outputs_timed_timeobs_isolation scs method=scs method.lambda_resp=0.001 \
  train.pool_physics_twins=false
train_if_missing outputs_timed_timeobs bc_oracle_mu method=bc train.input_mode=oracle_mu
train_if_missing outputs_timed_timeobs bc method=bc
train_if_missing outputs_timed_timeobs bc_cf method=bc_cf
