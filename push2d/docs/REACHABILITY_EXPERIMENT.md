# Timed-arrival response-supervision experiment

## Question

Does physics-response supervision affect rollout success when friction changes expert actions
throughout successful, reachable trajectories rather than primarily at an off-policy release state?

## Exact redundancy observation

For a physics pair, let endpoint prediction errors be

`e0 = pi(o0) - a0` and `ep = pi(op) - ap`.

The SCS response residual is exactly `ep - e0`, and therefore

`L_resp = ||ep - e0||^2 <= 2 (||e0||^2 + ||ep||^2)`.

When both endpoints are already cloned exactly, the response loss is zero and adds no target
information. Its possible benefit is limited to finite-data regularization or to settings where
the counterfactual endpoint is not directly included in ordinary behavior cloning.

## Task contrast

- `env=default`: success depends primarily on one release decision. Most retained response pairs
  originate after the low-friction expert would already have released.
- `env=timed_arrival`: the disk must stop near a fixed time. A Coulomb-dynamics calculation
  recomputes a friction-specific cruise speed at every step, so response pairs occur on both
  successful friction trajectories.

## Precommitted pilot gates

1. The scripted expert must succeed on all tested seeds at both training frictions.
2. A mismatched-friction expert must fail on at least 65% of pooled trials.
3. Retained response pairs must originate from both friction trajectories and cover at least 35%
   of relabeled states.
4. Continue to five seeds only if a full-budget one-seed run shows either a meaningful success
   improvement over invariant BC or a clear success difference between reachable and off-policy
   response supervision. A low-budget pilot is diagnostic only and cannot pass this gate.

## Primary comparisons

- Full paired BC pool: `Inv` versus `SCS` tests whether the response term adds value after both
  endpoints are cloned.
- Physics twins excluded from the BC pool: `Inv` versus `SCS` tests whether response-only physics
  information affects success when the paired states are relevant.
- Oracle-friction BC checks task solvability and the ceiling imposed by probe ambiguity.

All task-design choices are fixed using expert rollouts and the one-seed pilot before running the
held-out five-seed comparison.

## Seed-0 pilot outcome

The three task-validity gates passed. Across 100 seeds and both training frictions, the correct
expert succeeded in every trial, while mismatched-friction experts succeeded in only 27% of pooled
trials. The full seed-0 dataset retained 50.1% of relabeled states as response pairs: 2,767 from
low-friction trajectories and 3,074 from high-friction trajectories.

The learning gate did not pass. With physics twins excluded from cloning, SCS reduced reversed
test PRE from 0.839 to 0.483, but its primary-window success advantage over `Inv` was only 4.5
points and reversed on validation (52.5% versus 53.0%). A higher response weight reduced validation
success to 41.0%. The strict four-step window also gave true-friction BC only 51.0% test success.
At a ten-step window, where true-friction BC reached 92.5%, response-only `Inv` reached 86.0% and
SCS reached 83.0%; validation had the same ordering. The apparent strict-window test gain is
therefore neither validation-supported nor stable to the success threshold.

Per the precommitted gate, this result did not trigger a five-seed positive study. The expert
rollouts establish the task-design checks; the policy comparison is inconclusive because the
observation omitted elapsed time. See
`results/timed_arrival_pilot/seed0_summary.json` and
`report/figures/timed_arrival_pilot.{png,pdf}`.

## Corrected observation follow-up

A code audit after the pilot found that the timed expert used the remaining horizon but the policy
observation omitted elapsed control time. The corrected observation adds `state.t / max_steps` in
the timed task only; release-task observations retain their original layout. The correction
motivated a separate five-seed follow-up, while the original pilot remains inconclusive.

We regenerated the timed dataset and trained five seeds with the same expert, pairs, 100k-step
budget, and loss weights as before. The full-pool `Inv`/`SCS` comparison uses the same labeled
samples on both sides. The physics-twins-withheld comparison tests the response term as a source
of new counterfactual labels. Ordinary BC, BC with counterfactual samples, and BC with true
friction are controls. Each checkpoint is evaluated on the same 200 validation and 200 test
episodes per split; the four-step timing window is primary, and ten steps is a sensitivity check.
The analysis uses paired seed differences and two-sided 95% t intervals across five seeds.

Run `scripts/run_timed_timeobs_seed.sh SEED` for seeds 0--4, then
`python scripts/evaluate_timed_timeobs.py` and
`python scripts/summarize_timed_timeobs.py`. The study uses separate `data_timed_timeobs/` and
`outputs_timed_timeobs*/` directories so that old 54-dimensional policy checkpoints and cached
evaluation pairs cannot be reused with the 55-dimensional timed observation. The summary script
writes `results/timed_arrival_timeobs/` and `report/figures/timed_arrival_timeobs.{png,pdf}`.

### Five-seed result

With control time observed, the true-friction BC reference reaches 92.5% reversed test success
within four control steps of the target time. Ordinary BC reaches 57.1%, BC with counterfactual
samples 70.5%, invariant BC 74.4%, and SCS 73.2%. In the data-matched full-pool comparison,
the paired SCS-minus-Inv success difference is -1.2 +/- 2.2 percentage points (95% t interval
across seeds), and physical-response error is 0.263 versus 0.259.

With physics twins withheld from cloning, SCS reduces physical-response error from 0.692 to
0.308. Four-step reversed success is 77.2% for SCS and 73.1% for Inv. The paired gain is
4.1 +/- 5.5 points on test and 6.5 +/- 7.1 points on validation; both intervals include zero.
At the ten-step timing window, test success is 92.4% and 92.5%, respectively. The correction
establishes a learnable timed task and a consistent action-response gain. Its strict-window
success gain remains uncertain across five training seeds.
