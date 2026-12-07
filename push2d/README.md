# SCS-Push2D: Selective Counterfactual Supervision on a 2D pushing benchmark

A controlled 2D pushing task (pymunk) for testing **Selective Counterfactual Supervision (SCS)** in
imitation learning. The right push depends on floor friction, read through a noisy probe; disk color
is a nuisance that is correlated with friction in training and reversed at test.

- **Report:** [`REPORT.md`](REPORT.md) (paper-style summary)
- **Full results:** [`RESULTS.md`](RESULTS.md)
- **Implementation spec:** [`docs/SPEC.md`](docs/SPEC.md)

## Main result

Counterfactual data plus feature invariance on color pairs fixes the color shortcut: on the
reversed split, success rises from 67% (BC) to 90%, at a cost of about 2 points in distribution.
The physics-response term of SCS adds nothing measurable: SCS ties the invariance-only method on
every comparison, with two or three training frictions, at every pair budget and loss weight. An
ablation shows the response term does teach the correct friction response when it is the only
source of that information, but on states the policy rarely visits, so success does not improve.

A timed-arrival variant moves response pairs onto both successful friction trajectories. Its
task-validity checks pass. In the initial seed-0 pilot, SCS improves paired response error when
counterfactual twins are excluded from cloning, while rollout success remains inconclusive. See
[`docs/REACHABILITY_EXPERIMENT.md`](docs/REACHABILITY_EXPERIMENT.md).

The initial timed-arrival policy observation omitted elapsed control time, which the expert uses
to choose its speed. The corrected follow-up includes normalized control time and reruns the
policy comparison across five seeds. In the corrected task, reversed test success is 57.1% for BC,
74.4% for invariant BC, and 73.2% for SCS when both physics-pair endpoints enter cloning. When
physics twins are withheld from cloning, SCS reduces response error from 0.692 to 0.308 and
scores 77.2% versus 73.1% within the strict timing window; the paired 95% interval for this
success difference includes zero. The run, evaluation, and summary scripts are
`scripts/run_timed_timeobs_seed.sh`, `scripts/evaluate_timed_timeobs.py`, and
`scripts/summarize_timed_timeobs.py`; their outputs are collected under
`results/timed_arrival_timeobs/`.

## Layout

| Path | Contents |
|---|---|
| `src/scs/` | environment, scripted expert, data and pair generation, policy, losses, training, evaluation |
| `configs/` | one YAML per group: `env`, `expert`, `data`, `condition`, `method`, `train` |
| `scripts/` | experiment drivers (`stage2.sh`, `stage2b.sh`, `stage3.sh`, `ablation_nophys.sh`, `c3.sh`), checks, tables, plots |
| `tests/` | pytest suite |
| `results/` | result files behind every number in the report (per-run metrics, tables, λ grids) |
| `report/figures/` | figures used in `REPORT.md` and `RESULTS.md` |

## Setup

```bash
python3.11 -m venv env && source env/bin/activate
pip install -e ".[dev]"            # exact versions used: requirements.lock
pytest -q
```

Training uses a GPU by default (`train.device=cuda`); add `train.device=cpu` to override.

## Reproducing

Scripts write datasets to `data/` and runs, logs and tables to `outputs/`; the committed copies of
the tables are in `results/`. All runs used one A100 80GB (about 3 minutes per run, many in
parallel).

```bash
# one run
python scripts/generate_data.py condition=c2_rho09 seed=0
python -m scs.train condition=c2_rho09 method=scs seed=0 --eval test

# main experiment (C1, C2 rho = 0.7 / 0.9; 5 methods x 5 seeds; loss-weight grids on val)
scripts/stage2.sh 16 && scripts/stage2b.sh 16
# pair_frac sweep, reweighting controls, figures
scripts/stage3.sh 16
# ablation: physics twins removed from the BC pool
scripts/ablation_nophys.sh 16
# C3: three training frictions
scripts/c3.sh 16

python scripts/aggregate_results.py && python scripts/plot_results.py
```
