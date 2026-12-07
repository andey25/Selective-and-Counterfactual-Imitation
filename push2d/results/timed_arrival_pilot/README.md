# Timed-arrival pilot

This directory records a precommitted, full-budget **seed-0 diagnostic**, not a multi-seed method
comparison. The follow-up changes the release task so friction-dependent expert actions occur on
both successful trajectories. It was used to decide whether a larger positive-result study was
warranted.

The task-validity gates passed: scripted experts achieved 100% success, mismatched-friction plans
failed more than 65% of pooled trials, and 50.1% of relabeled states produced retained response
pairs, with substantial coverage from both friction origins. The learning gate did not pass.

- With both pair endpoints already in ordinary cloning, SCS and invariance-only BC remained close
  and SCS did not lower physical-response error.
- When physics twins were removed from cloning, SCS lowered test physical-response error from
  0.839 to 0.483, but the apparent 4.5-point success gain did not replicate on validation
  (52.5% versus 53.0%).
- Increasing the response weight from 0.001 to 0.01 lowered validation reversed success to 41.0%.
- True-friction BC reached only 51.0% under the primary four-step timing window, showing that the
  criterion is brittle for learned rollouts. Relaxing the window raised the oracle ceiling but did
  not produce a stable SCS advantage.

Accordingly, the pilot is retained as a negative design result. It should not be presented as
evidence that SCS improves task success.

Underlying numbers are in `seed0_summary.json`; the diagnostic plot is
`report/figures/timed_arrival_pilot.{png,pdf}`.
