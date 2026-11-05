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

Per the precommitted gate, this result does not trigger a five-seed positive study. It is retained
as a task-design result: moving response pairs onto both expert trajectories is not sufficient for
the response loss to improve closed-loop behavior. See
`results/timed_arrival_pilot/seed0_summary.json` and
`report/figures/timed_arrival_pilot.{png,pdf}`.
