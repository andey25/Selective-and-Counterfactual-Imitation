#!/bin/bash
# Reproduce the bounded seed-0 timed-arrival pilot. The task gates and validation comparison decide
# whether a multi-seed study is warranted; this script intentionally does not launch that study.
set -eo pipefail
cd "$(dirname "$0")/.."

python scripts/generate_data.py env=timed_arrival condition=c2_rho09 seed=0 --workers 8
python scripts/check_timed_arrival_gates.py

common="env=timed_arrival condition=c2_rho09 seed=0 train.device=cpu"
python -m scs.train $common method=bc output_dir=outputs_timed_baselines --eval both
python -m scs.train $common method=bc_cf output_dir=outputs_timed_baselines --eval both
python -m scs.train $common method=bc train.input_mode=oracle_mu \
    output_dir=outputs_timed_baselines --eval both

python -m scs.train $common method=inv output_dir=outputs_timed_full --eval both
python -m scs.train $common method=scs method.lambda_resp=0.001 \
    output_dir=outputs_timed_full --eval both

python -m scs.train $common method=inv train.pool_physics_twins=false \
    output_dir=outputs_timed_isolation --eval both
python -m scs.train $common method=scs method.lambda_resp=0.001 \
    train.pool_physics_twins=false output_dir=outputs_timed_isolation --eval both

# The single predeclared higher weight is validation-only and is not selected from test results.
python -m scs.train $common method=scs method.lambda_resp=0.01 \
    train.pool_physics_twins=false output_dir=outputs_timed_isolation_lam01 --eval val

MPLBACKEND=Agg python scripts/summarize_timed_arrival.py
