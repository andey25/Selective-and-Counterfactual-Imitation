# SCS-Push2D: results

Final results of the benchmark specified in `docs/SPEC.md` (rev 7). The raw result files and
tables are in `results/`; the scripts regenerate them under `outputs/`. All numbers are
test-episode success (%), mean ± 95% CI over 5 seeds, unless marked val. PRE is measured on
held-out physics pairs (lower is better).

## Summary

**The hypothesis did not hold. The response term didn't help at any weight.** Success fell
steadily as λ_resp increased, and a control that only upweights the same states (`inv_pairw`)
fell the same way. So the loss comes from overweighting those states, not from the response
structure. Validation picked λ_resp = 0.001, the smallest value in the grid; at that weight the
response term is almost off and `scs` is nearly the same method as the invariance-only method
(`inv`), which is why the two tie on every comparison the project set up:

- C2 ρ = 0.9 `reversed` success: `scs` 89.1 ± 3.1 vs. `inv` 89.6 ± 1.7; paired `scs` − `inv`
  −0.5 ± 2.2 points (`scs` higher on 1/5 seeds).
- `reversed` PRE: 0.215 vs. 0.215; paired −0.000 ± 0.007.
- The target (at least 15 points over `bc_cf` on `reversed`, PRE at least 25% lower, within 3
  points on `id`) is not met: `scs` is +6.5 ± 6.2 points over `bc_cf`, with PRE 5% *higher*
  (0.215 vs. 0.205), and 3.1 points below `bc` on `id`.
- The tie holds at every `pair_frac` (0.05, 0.10, 0.25), on C2 ρ = 0.7 and C1, and with three
  training frictions (C3, Section 8: paired −2.3 ± 2.7 points, PRE −0.001).
- Likely reason: both sides of every friction-swapped pair are already in the BC data, so the
  response loss adds no new information (Section 4; Section 6 tests this directly).

What does work is the invariance term: `inv` (and `scs`, which includes it) closes most of the
color shortcut (`bc` 66.8% → 89.6% on `reversed`; the ideal probe's friction-classification
accuracy is 95.8%) at
a 2–3 point `id` cost. Blanket invariance (`inv_all`) hurts, as predicted.

## Setup in brief

- Task: push a disk to a target in pymunk; the right push depends on friction (`mu_low` 0.06 vs.
  `mu_high` 0.50), read through a noisy probe (`sigma_read` = 30, frozen at M6). Disk color is a
  nuisance that is correlated with friction in training (C2: ρ = 0.7 or 0.9; C1: uncorrelated).
- Splits: `id` (training correlation), `balanced`, `reversed` (correlation flipped),
  `unseen_color`, `interp` (`mu_mid` 0.17), `extrap` (`mu_xlow` 0.04, `mu_xhigh` 0.80).
- Methods: `bc` (base episodes), `bc_cf` (plus nuisance twins and physics twins in the BC pool),
  `inv` (`bc_cf` + feature invariance on nuisance pairs), `scs` (`inv` + response loss on physics
  pairs), `inv_all` (invariance on nuisance *and* physics pairs). Controls: `bc` with the true
  friction (`oracle_mu`) or without the probe (`no_probe`); `bc_cf_pairw` / `inv_pairw` (BC on
  both sides of each physics pair at the `L_resp` weight).
- Training: 100k steps, lr 1e-3, AdamW, batch 256, same budget for every method. Loss weights
  chosen on val `balanced` (C2 ρ = 0.9, seeds 0–2) from the same grid {0.001, 0.01, 0.1, 1, 10}
  for λ_inv and λ_resp: `inv` λ_inv = 10, `inv_all` λ_inv = 0.001, `scs` λ_inv = 10 and
  λ_resp = 0.001.

## 1. Main results (C2 ρ = 0.9)

![success by split, C2 rho = 0.9](report/figures/success_c2_rho09.png)

| Method | id | balanced | reversed | unseen_color | reversed PRE |
|---|---|---|---|---|---|
| bc | **91.4 ± 1.8** | 81.9 ± 4.3 | 66.8 ± 7.6 | 62.0 ± 11.8 | 0.519 |
| bc_cf | 87.5 ± 2.5 | 86.3 ± 3.0 | 82.6 ± 3.6 | 68.7 ± 15.7 | **0.205** |
| inv | 89.2 ± 1.9 | **88.6 ± 2.3** | **89.6 ± 1.7** | 80.0 ± 3.5 | 0.215 |
| scs | 88.3 ± 3.1 | 88.4 ± 3.9 | 89.1 ± 3.1 | **81.4 ± 5.8** | 0.215 |
| inv_all | 85.9 ± 4.4 | 85.2 ± 3.9 | 83.3 ± 4.1 | 56.1 ± 10.9 | 0.224 |
| bc_cf_pairw | 88.7 ± 2.6 | 87.0 ± 2.9 | 81.9 ± 2.9 | 66.4 ± 11.9 | 0.21 |
| inv_pairw | 88.0 ± 3.1 | 87.8 ± 4.1 | 89.0 ± 3.6 | 74.3 ± 9.4 | 0.21 |
| bc, `oracle_mu` | 99.8 | 99.6 | 99.5 | 54.7 | 0.391 |
| bc, `no_probe` | 80.2 | 51.0 | 15.3 | 26.2 | 1.000 |

Reading order agreed in advance:

1. **`scs` vs. `inv` on `reversed` success: tie** (−0.5 ± 2.2 points, paired).
2. **`scs` vs. `inv` on `reversed` PRE: tie** (−0.000 ± 0.007, paired).
3. **In-distribution cost:** `scs` is 3.1 points below the best method on `id` (`bc`), just over
   the 3-point line; `inv` is 2.2 below.
4. **`inv_all` on C1** (Section 3): worse than the others, as predicted.

Sanity checks (fixed before the runs) all pass: `oracle_mu` reaches 99.5% on `reversed` (≥ 90%
required), `no_probe` is far below `bc` (paired −51.5 ± 5.8 points), and every method except the
exempt `inv_all` reaches ≥ 80% on C1 `balanced`.

![PRE and NIE, C2 rho = 0.9](report/figures/pre_nie_c2_rho09.png)

- All twin methods have about 2.5× lower PRE than `bc`; the response term adds nothing on top.
  `oracle_mu`'s PRE (0.39) is worse than theirs because it is trained on base episodes only: PRE
  is measured at counterfactual states, which the twin methods see in training.
- NIE on `id` is 0.00 for `inv` and `scs` (3.85 px for `bc`), and on `unseen_color` 3.4 vs.
  6.1 px; this is where `inv`/`scs` gain about 12–19 points on `unseen_color`.

## 2. C2 ρ = 0.7

![success by split, C2 rho = 0.7](report/figures/success_c2_rho07.png)

| Method | id | balanced | reversed | unseen_color | reversed PRE |
|---|---|---|---|---|---|
| bc | 86.9 ± 3.6 | 86.2 ± 4.4 | 83.0 ± 3.4 | 59.9 ± 11.8 | 0.401 |
| bc_cf | 87.1 ± 0.8 | 86.3 ± 3.9 | 86.0 ± 3.0 | 62.1 ± 4.9 | 0.190 |
| inv | 89.2 ± 4.2 | 87.8 ± 5.2 | 88.7 ± 3.5 | 79.3 ± 6.5 | 0.214 |
| scs | 88.2 ± 3.4 | 87.8 ± 4.1 | 89.2 ± 3.3 | 76.3 ± 2.7 | 0.21 |
| inv_all | 85.2 ± 2.8 | 84.4 ± 1.9 | 83.8 ± 3.1 | 58.5 ± 8.9 | 0.22 |

With a weaker correlation the shortcut costs `bc` only 4 points on `reversed`; the method ranking
is the same, and `scs` again ties `inv`.

## 3. C1 (no correlation): does blanket invariance hurt?

![success by split, C1](report/figures/success_c1.png)

| Method | balanced (= in distribution) | unseen_color | balanced PRE |
|---|---|---|---|
| bc | 86.1 ± 1.2 | 54.6 ± 3.5 | 0.415 |
| bc_cf | 86.3 ± 3.6 | 64.1 ± 11.0 | 0.190 |
| inv | 86.9 ± 4.5 | 76.6 ± 8.7 | 0.212 |
| scs | 87.8 ± 5.7 | 76.3 ± 4.6 | 0.214 |
| inv_all | 81.5 ± 4.0 | 59.4 ± 16.7 | 0.226 |

`inv_all` is 5–6 points below the others even at its best weight (λ_inv = 0.001, the smallest on
the grid). At λ_inv ≥ 0.1 it collapses on val (74% → 47–52%) with PRE rising to 0.75 and 1.0: it
becomes friction-blind, the expected failure of blanket invariance. `scs` does not have the
lowest PRE on C1 (`bc_cf` does), contrary to the spec's expected pattern.

## 4. Why the response term does not help: weighting dose-response

![success vs. pair-term weight](report/figures/lambda_dose_response.png)

Val `balanced` success (C2 ρ = 0.9, seeds 0–2) vs. the weight on the pair term:

| weight | `scs` (λ_resp) | `inv_pairw` (pair BC weight) | `inv_all` (λ_inv) |
|---|---|---|---|
| 0.001 | 93.0 ± 4.5 | – | 88.7 ± 8.5 |
| 0.01 | 91.2 ± 6.4 | 90.5 | 86.8 ± 7.9 |
| 0.1 | 86.5 ± 4.3 | 87.5 | 74.0 ± 25.8 |
| 1 | 78.3 ± 8.1 | 81.7 | 47.0 ± 20.0 |
| 10 | 58.8 ± 10.0 | 64.3 | 52.2 ± 4.7 |

Both sides of every physics pair are already in the BC pool of every twin method, so a network
that fits the pool already matches the expert's response on training pairs (train PRE 0.006 for
`bc_cf`). `L_resp` therefore adds no new targets, only extra weight on those states. `inv_pairw`,
which puts plain BC (no difference structure) on the same pair states at the same weight, loses
success in the same way as `scs`. The loss at high λ_resp is a reweighting cost, and at low
λ_resp `scs` reduces to `inv`. Section 6 tests whether the response term helps when the pair
states are *not* already in the pool.

## 5. `pair_frac` sweep (C2 ρ = 0.9)

![success vs. pair_frac](report/figures/pair_frac.png)

| pair_frac | `bc_cf` reversed | `inv` reversed | `scs` reversed | paired `scs` − `inv` | paired `scs` − `bc_cf` | reversed PRE (`bc_cf` / `inv` / `scs`) |
|---|---|---|---|---|---|---|
| 0.05 | 78.5 ± 3.3 | 88.3 ± 2.4 | 90.0 ± 1.3 | +1.7 ± 2.3 (4/5) | +11.5 ± 4.1 (5/5) | 0.225 / 0.222 / 0.218 |
| 0.10 | 82.6 ± 3.6 | 89.6 ± 1.7 | 89.1 ± 3.1 | −0.5 ± 2.2 (1/5) | +6.5 ± 6.2 (5/5) | 0.205 / 0.215 / 0.215 |
| 0.25 | 85.3 ± 4.0 | 88.5 ± 3.8 | 87.0 ± 3.0 | −1.5 ± 4.8 (1/5) | +1.7 ± 2.9 (3/5) | 0.182 / 0.180 / 0.178 |

- `scs` and `inv` tie at every `pair_frac` (all paired CIs include 0).
- `bc_cf` improves with more pairs (78.5 → 85.3); `inv` and `scs` are already flat at 5%, so the
  invariance term is most valuable when pairs are scarce. The `scs` − `bc_cf` gain at 0.05
  (+11.5) is matched by `inv` (+9.8), so it comes from `L_inv`, not `L_resp`.
- More pairs lower `reversed` PRE for all three (about 0.22 → 0.18), but cost 2–4 points on `id`;
  `bc_cf`'s `unseen_color` success drops to 55.5% at 0.25.
- Full table: `results/stage3_pair_frac_test.md`.

## 6. Ablation: physics twins removed from the BC pool

In the main runs, both sides of every physics pair are also BC training samples for every twin
method. The response loss therefore adds no new targets, which could explain the `scs`–`inv` tie.
This ablation removes physics twins from the BC pool (`train.pool_physics_twins=false`), so
`L_resp` is the only route by which physics-counterfactual information reaches `scs`. This
comparison is not data-matched: `scs` uses the physics pairs and `inv` doesn't. It tests whether
the response term *can* carry information, not which method is better under equal data. Runs:
`scripts/ablation_nophys.sh`, results in `results/ablation_nophys/`.

λ_resp chosen on val by the same rule (C2 ρ = 0.9, `balanced`, seeds 0–2, λ_inv = 10):

| λ_resp | 0.001 | 0.01 | 0.1 | 1 | 10 |
|---|---|---|---|---|---|
| val success % | 92.3 | **92.8** | 82.7 | 82.5 | 64.7 |
| val PRE | 0.238 | 0.225 | 0.200 | 0.200 | 0.222 |

Test, C2 ρ = 0.9, 5 seeds, no physics twins in the BC data (`scs` at λ_resp = 0.01):

| Method | id | balanced | reversed | unseen_color | reversed PRE |
|---|---|---|---|---|---|
| bc_cf | 89.3 ± 2.2 | 85.3 ± 3.5 | 78.9 ± 5.1 | 53.3 ± 7.3 | 0.44 ± 0.08 |
| inv | 91.3 ± 2.4 | 90.8 ± 1.7 | 91.2 ± 2.0 | 78.8 ± 8.1 | 0.50 ± 0.06 |
| scs | 88.5 ± 3.1 | 89.3 ± 1.6 | 89.4 ± 3.0 | 78.2 ± 5.7 | 0.22 ± 0.02 |

Paired differences (same seed):

| Comparison | reversed success pts | reversed PRE | id success pts |
|---|---|---|---|
| scs − inv | −1.8 ± 2.8 (scs higher 1/5) | −0.279 ± 0.058 (lower 5/5) | −2.8 ± 3.8 |
| scs − bc_cf | +10.5 ± 4.3 (5/5) | −0.220 ± 0.090 (lower 5/5) | −0.8 ± 3.4 |
| inv − bc_cf | +12.3 ± 5.0 (5/5) | +0.058 ± 0.071 | +2.0 ± 3.1 |

For reference, with physics twins in the BC data (Section 1): `inv` reversed PRE 0.215, `scs`
0.215.

**The response term works on what it targets.** Without physics twins, `inv`'s reversed PRE
rises to 0.50, about plain BC's level. `scs` brings it back to 0.22, lower on 5 of 5 seeds and
matching the main runs. So `L_resp` alone can teach the policy how its action should change when
friction changes.

**That doesn't improve task success.** On reversed, `scs` reaches 89.4% and `inv` 91.2% (paired
−1.8 ± 2.8 points). `inv` succeeds despite its poor PRE because the states PRE is measured on are
mostly states a correct policy never visits. `scripts/pre_by_state.py`
(`results/pre_by_state_reversed.md`) types each held-out pair by where it comes from. The
`mu_low` and `mu_high` expert trajectories of an episode start from the same state; 93% of the
pairs (and of Σ‖Δa*‖) are states from the `mu_high` trajectory *after* the step where the `mu_low`
expert releases. There the `mu_high` expert keeps pushing and the `mu_low` expert would retreat
(‖Δa*‖ = 64 px). The first of these states in each episode is the release decision itself, but
the other ~14 are reached only by a low-friction policy that has already missed its release,
when the disk will overshoot anyway. The rest (7%) come before the `mu_low` release; after a
release the expert's latched flag makes both labels identical, so no pairs are kept there.

| Run | total reversed PRE | before the `mu_low` release | after it (`mu_high` trajectory) |
|---|---|---|---|
| bc | 0.519 | 0.034 | 0.485 |
| inv | 0.215 | 0.022 | 0.193 |
| scs | 0.215 | 0.022 | 0.192 |
| inv, no physics twins | 0.499 | 0.023 | 0.476 |
| scs, no physics twins | 0.220 | 0.021 | 0.199 |

(PRE contributions per state type; they add up to the total.) Removing the physics twins raises
`inv`'s PRE only in the post-release states, and that is also where `L_resp` brings it back. In
this task, the counterfactual responses that `L_resp` teaches lie mostly off the states the
policy actually visits.

**Conclusion.** The negative main result doesn't come from the response term failing to learn.
It comes from the task: (i) the base data plus nuisance twins already give enough friction
information to fix the color shortcut, and (ii) the response information `L_resp` adds is about
states that don't matter for success. A benchmark where response supervision could pay off would
need counterfactual differences on states the policy actually visits, for example continuous
control where friction changes the action at every step, rather than a single release decision.

## 7. Out-of-range friction (limitation shared by all methods)

From `results/ood_breakdown_test.md` (C2 ρ = 0.9; signed error > 0 = overshoot):

| Method | `mu_mid` (interp) | `mu_mid` signed px | `mu_xlow` | `mu_xlow` signed px | `mu_xhigh` | `mu_xhigh` signed px |
|---|---|---|---|---|---|---|
| bc | 6.6 | +17.6 | 0.4 | +52.7 | 84.7 | −2.5 |
| bc_cf | 16.9 | +16.1 | 1.3 | +47.5 | 92.3 | −2.9 |
| inv | 10.2 | +18.0 | 2.3 | +46.6 | 92.6 | −1.8 |
| scs | 10.6 | +18.1 | 2.3 | +47.1 | 94.3 | −2.0 |
| inv_all | 30.9 | +1.4 | 2.1 | +52.6 | 90.2 | −4.2 |
| bc, `oracle_mu` | 0.4 | −38.3 | 0.0 | +46.0 | 21.3 | +7.2 |

Every policy learns a two-way switch: `mu_xhigh` is handled like `mu_high`, while `mu_xlow` and
`mu_mid` slide farther than expected and overshoot. Even the true-friction oracle fails (it
undershoots `mu_mid` by 38 px). Training on two friction levels does not teach a continuous
friction-to-action map; `inv_all`'s better `mu_mid` score comes from being friction-blind (it
averages the two behaviors), not from interpolating.

## 8. C3: three training frictions (final experiment)

The abstract specifies three training frictions, so the last experiment trains on `mu_low` 0.06,
`mu_mid` 0.17 and `mu_high` 0.50, sampled equally. Color stays binary: P(red | low) =
P(green | high) = ρ and `mu_mid` is 50/50; `reversed` flips low and high. Each anchor gets physics
twins at the other two frictions (pairs low–mid, mid–high and low–high). `interp` is now 0.10
(`mu_lowmid`) and 0.30 (`mu_midhigh`), and `extrap` is still 0.04 and 0.80. Everything else is as in
Stage 2b: physics twins in the BC pool, pair_frac 0.10, the same 5-value λ grids on `c3_rho09` val
`balanced` (seeds 0–2), and 5 seeds per method. The expert succeeds 100% at every level, including
0.10 and 0.30. Runs: `scripts/c3.sh`; full tables in `results/c3_report_test.md`.

Loss weights chosen on val: `inv` λ_inv = 0.01; `inv_all` λ_inv = 0.001; `scs` λ_resp = 0.01
(tied with 0.001, 59.8 vs. 60.3%, broken by lower median error). As in C2, `scs` success falls as
λ_resp grows (60.3 → 47.8%), and so does its PRE (0.448 → 0.501).

**C3 ρ = 0.9 (test):**

| Method | id | balanced | reversed | unseen_color | reversed PRE |
|---|---|---|---|---|---|
| bc | **65.3 ± 3.1** | 53.3 ± 4.9 | 47.0 ± 2.9 | 61.4 ± 3.1 | 0.706 |
| bc_cf | 62.7 ± 3.4 | 57.6 ± 3.4 | 58.5 ± 2.3 | 62.7 ± 3.9 | 0.458 |
| inv | 62.7 ± 3.6 | 59.0 ± 2.2 | **60.2 ± 1.9** | 62.0 ± 3.7 | 0.452 |
| scs | 61.3 ± 3.4 | 57.5 ± 4.7 | 57.9 ± 1.6 | **63.4 ± 3.0** | **0.451** |
| inv_all | 61.8 ± 4.6 | **59.4 ± 4.9** | 58.5 ± 5.1 | 56.3 ± 3.4 | 0.485 |
| bc, `oracle_mu` | 98.8 | 98.9 | 98.4 | 87.5 | 0.331 |
| bc, `no_probe` | 24.6 | 24.3 | 19.6 | 18.8 | 1.000 |

**C3 ρ = 0.5 (no correlation; `balanced` is in distribution):**

| Method | balanced | unseen_color | balanced PRE |
|---|---|---|---|
| bc | 59.7 ± 5.0 | 62.2 ± 5.3 | 0.678 |
| bc_cf | 56.7 ± 3.2 | 61.3 ± 3.4 | 0.453 |
| inv | 58.0 ± 2.5 | 62.3 ± 3.3 | 0.452 |
| scs | 56.1 ± 0.9 | 61.9 ± 1.7 | 0.452 |
| inv_all | 59.3 ± 3.9 | 54.9 ± 4.1 | 0.481 |

- **`scs` still ties `inv`.** Paired `scs` − `inv` on `reversed`: success −2.3 ± 2.7 points (`scs`
  higher on 0/5 seeds), PRE −0.001 ± 0.004 (lower on 3/5). Paired `scs` − `bc_cf`: −0.6 ± 3.7
  points. `scs` is 4.0 points below `bc` on `id` (`inv` 2.6).
- **The shortcut is smaller but still fixed.** `bc` loses 18 points from `id` to `reversed`.
  `inv` recovers 13 of them, reaching about the level every method gets with no correlation
  (56–60% on ρ = 0.5). So the remaining gap is friction reading, not color.
- **`inv_all` is again the most color-sensitive:** lowest `unseen_color` (56.3 / 54.9%), with the
  highest PRE of the twin methods.
- **Checks:** `oracle_mu` 98.4% on `reversed` (PASS) and `no_probe` − `bc` −27.4 ± 6.5 points
  (PASS). The Stage 2 check "every method ≥ 80% on the uncorrelated condition" **fails** for all
  methods (56–60%). This is a property of C3, not a training failure. At σ = 30 the probe barely
  separates `mu_mid` from `mu_high` (best pairwise accuracy 68.9%; low vs. mid 89.4%, low vs. high
  95.8%). The Bayes-optimal 3-way probe classifier is right 89 / 58 / 69% of the time at low / mid /
  high (about 72% on average), and learned policies get about 60%. With the true friction, BC
  gets 99%. We kept σ = 30 and report the failure as is (no more experiments).

**Success and median signed error per friction level (C3 ρ = 0.9; signed error > 0 = overshoot):**

| Method | `mu_low` | `mu_mid` | `mu_high` | 0.10 (interp) | 0.30 (interp) | 0.04 (extrap) | 0.80 (extrap) |
|---|---|---|---|---|---|---|---|
| bc | 41.0 (+16.6) | 55.4 (+2.5) | 62.7 (−10.5) | 40.4 (+8.2) | 65.7 (−5.7) | 16.8 (+34.9) | 61.7 (−11.4) |
| bc_cf | 49.5 (+10.2) | 52.3 (+2.5) | 70.7 (−6.8) | 46.1 (+4.9) | 72.2 (−2.1) | 23.2 (+21.0) | 76.6 (−5.2) |
| inv | 54.3 (+8.3) | 55.1 (+3.4) | 67.5 (−7.0) | 45.1 (+3.8) | 71.4 (−3.0) | 26.8 (+22.0) | 75.8 (−5.7) |
| scs | 53.3 (+9.1) | 51.4 (+2.5) | 67.8 (−6.9) | 45.1 (+2.9) | 70.3 (−2.4) | 25.3 (+20.2) | 75.8 (−6.2) |
| inv_all | 49.8 (+10.7) | 58.0 (+2.9) | 69.9 (−6.1) | 47.8 (+4.7) | 67.8 (−2.3) | 16.4 (+33.8) | 76.6 (−4.3) |
| bc, `oracle_mu` | 98.7 (+3.5) | 100.0 (+1.5) | 97.9 (+2.3) | 58.1 (−13.9) | 92.8 (−4.7) | 5.3 (+41.6) | 48.5 (+3.4) |
| bc, `no_probe` | 44.1 (+17.1) | 22.9 (−43.5) | 7.2 (−53.2) | 22.7 (−17.8) | 11.4 (−53.8) | 5.1 (+71.6) | 8.9 (−57.5) |

(Training levels on `balanced`; success %, median signed error in px in parentheses. ρ = 0.5 is
similar: `results/c3_report_test.md`.) The learned policies overshoot at low friction and undershoot
at high friction (+8 / −7 px for `inv`). They hedge toward the middle, as expected when the
probe can't tell the frictions apart.

**Comparison with two-level training.** Three-level training largely fixes interpolation for the
true-friction policy. `oracle_mu` goes from 0.4% at μ = 0.17 (two levels, −38 px) to 92.8% at 0.30
and 58.1% at 0.10. Where it still fails, it undershoots by 14 px; slide distance changes fastest
with friction at the low end. The learned policies no longer fall off a cliff between training
levels: 45% at 0.10 and 70–72% at 0.30, against 7–17% at μ = 0.17 with two levels, and close to
their own 51–70% on the training levels. Extrapolation below the range still fails (0.04: 16–27%,
overshooting by 20–35 px; the oracle 5%). Three-level training does **not** make `scs` differ from
`inv`: they tie on every split and on PRE. Per friction level they are within about 4 points
(largest gap 3.7 at `mu_mid`, paired −3.7 ± 5.3), with no significant difference. On ρ = 0.5 the
per-level gaps reach 6.7 points (`mu_low`, −6.7 ± 9.3), and every paired CI still includes 0.
Adding the middle friction made friction harder to read, and that, not the color shortcut or the
response structure, now limits success.

## 9. Deviations and history

- **Two training friction levels, not three, in the main study.** The abstract specifies three
  friction levels in training. Stages 2–3 trained on two (`mu_low`, `mu_high`), which explains the
  out-of-range failures in Section 7. C3 (Section 8) adds the third level. It largely fixes interpolation
  for the true-friction policy, and the learned policies degrade smoothly between levels. But it
  lowers overall success because `mu_mid` and `mu_high` are hard to tell apart at σ = 30, and the
  `scs`–`inv` tie is unchanged. C3 fails the "≥ 80% on the uncorrelated condition" check for every
  method (56–60%), and was not rerun.
- **Summed `L_resp`.** The first Stage 2 run summed the response error over the chunk while
  `bc_loss` took a mean, making `L_resp` about 70× `L_bc` (every λ_resp effectively 16× larger).
  `scs` then lost about 15 points on every split (C1 `balanced` 73.7%, failing the C1 check).
  After the fix to a per-element mean (commit `a0d6078`) and an equal tuning grid, all checks
  pass and `scs` ties `inv`. The old runs' result tables are in `results/archive/summed_resp/`, labeled
  "summed `L_resp`".
- **G3 at σ = 30:** the logistic-regression friction classifier reaches 95.6%, 0.6 points above
  the 80–95% target band. Superseded by the G4 rule at M6 and accepted.
- **`scs`'s `id` cost** is 3.1 points, just over the 3-point criterion (`inv` 2.2).
- `inv_all`'s chosen λ_inv (0.001) sits at the edge of the grid; smaller weights would make it
  closer to `bc_cf`.

## Takeaways

1. In this benchmark, counterfactual *invariance* on nuisance pairs is the useful ingredient; the
   counterfactual *response* loss on physics pairs adds nothing measurable once both sides of each
   pair are in the BC pool.
2. A tie between `scs` and `inv` is the main, reportable negative result.
3. With two training frictions, every policy fails outside them. With three (C3), the
   true-friction policy interpolates and the learned policies degrade smoothly, but friction
   becomes harder to read (about 60% success) and `scs` still ties `inv`. The negative result
   holds in all four conditions.
