# Selective Counterfactual Supervision for Imitation Learning: A Controlled 2D Pushing Study

*CS 59300 project report. Full results: `RESULTS.md`; specification: `docs/SPEC.md`.*

## Abstract

Behavior cloning (BC) cannot tell which features of a scene *should* change the policy's action.
When a nuisance feature (object color) is correlated with a causal one (floor friction) in the
demonstrations, BC learns the shortcut and fails when the correlation is reversed. We test
**Selective Counterfactual Supervision (SCS)**, which trains on paired demonstrations: the policy
is made invariant to nuisance changes (color swaps) and is trained to reproduce the expert's
*action change* under physics changes (friction swaps). We built a controlled 2D pushing benchmark
in which the shortcut, the counterfactual pairs and the evaluation splits are all under our
control. Counterfactual data plus feature invariance removes the shortcut: success on the reversed
split rises from 67% (BC) to 90%, at a cost of about 2 points in distribution. **The physics-response
term of SCS adds nothing measurable:** SCS ties the invariance-only method on every comparison,
the response term never helps at any weight, and a reweighting control explains why larger
weights hurt. An ablation shows the response term does teach the correct friction response when
it is the only source of that information, but on states the policy rarely visits, so success
does not improve. A final run with three training frictions largely fixes interpolation for the
true-friction policy, but leaves the SCS–invariance tie unchanged. We report this as a negative
result and discuss what a task would need for response supervision to matter.

## 1. Problem

An imitation-learning policy should respond to the factors that change the right action and
ignore those that don't. In our task the expert pushes a disk toward a goal and lets go; the
right release point depends on floor friction (a slippery disk slides farther), but not on the
disk's color. If 90% of slippery disks in the demonstrations are red, BC can learn "red means
slippery" and fail on a slippery green disk. Two failure modes bracket the problem:

- **Shortcut learning:** the policy relies on the nuisance (color) instead of the evidence
  (a short friction probe at the start of the episode).
- **Over-invariance:** a policy forced to ignore *all* changes also ignores friction.

**Hypothesis (from the project proposal).** SCS, which is selectively invariant to nuisance
changes and selectively responsive to physics changes, will (i) beat BC trained on the same
counterfactual data by at least 15 points on the reversed split, (ii) have at least 25% lower
Physical Response Error (PRE) than that same baseline (BC on the same counterfactual data), and
(iii) stay within 3 points in distribution.

## 2. Method

### 2.1 Task: FrictionPush2D

A top-down pymunk scene in the style of Push-T. A position-controlled circular pusher pushes a
disk toward a fixed goal; the disk then slides to rest under Coulomb friction, and the episode
succeeds if it stops within 15 px of the goal. Each episode starts with a short scripted probe
push whose noisy trace (40 readings, Gaussian noise σ = 30 px) is the only evidence of friction.
The observation (54-d) holds positions, velocities, the disk color (RGB), the probe trace and a
"released" flag. A scripted expert releases when a disk released now would stop at the goal, so
it releases early on low friction (μ = 0.06) and late on high friction (μ = 0.50). Assuming the
wrong friction makes the disk overshoot or stop short by about 80 px, far beyond the tolerance.

### 2.2 Counterfactual pairs

For a fraction of demonstrations (*anchors*, 10% by default) we generate twins by re-simulating
the same episode (same initial state and noise) with one factor changed:

- **Nuisance pair** `(o⁰, oⁿ)`: color swapped; the expert action is unchanged.
- **Physics pair** `(o⁰, oᵖ)`: friction swapped; the expert is re-run on the same state, so the
  action changes by `Δa* = a*ᵖ − a*⁰`. Pairs are kept only where the first action differs by
  more than 5 px.

### 2.3 Methods compared

All methods share the policy (MLP encoder to 64-d LayerNorm features `f(o)`, then an MLP head
predicting an 8-step action chunk) and the training budget (100k steps, AdamW, lr 1e-3, batch 256).
All twin methods see exactly the same samples; they differ only in how they use the pair labels.

| Method | Data | Loss |
|---|---|---|
| `bc` | demonstrations only | `L_BC` |
| `bc_cf` | + all twin samples as ordinary BC samples | `L_BC` |
| `inv` (invariance only) | same as `bc_cf` | `L_BC + λ_inv ‖f(o⁰) − f(oⁿ)‖²` |
| **`scs`** | same as `bc_cf` | `inv` loss `+ λ_resp ‖(âᵖ − â⁰) − Δa*‖²` |
| `inv_all` (over-invariant) | same as `bc_cf` | `L_BC + λ_inv` (invariance on nuisance *and* physics pairs) |

Controls: BC given the true friction (`oracle_mu`, an upper bound) or no probe (`no_probe`, a
lower bound).

## 3. Experimental setup

- **Conditions.** C1: color independent of friction. C2: P(red | low friction) =
  P(green | high friction) = ρ, with ρ = 0.7 or 0.9 (headline: ρ = 0.9).
- **Test splits** (200 fixed episodes each): `id` (training correlation), `balanced`, `reversed`
  (correlation flipped; the main test), `unseen_color` (blue), and unseen frictions (`interp`
  μ = 0.17; `extrap` μ = 0.04 and 0.80).
- **Metrics.** Success rate; **PRE** = E‖Δâ − Δa*‖ / E‖Δa*‖ on held-out physics pairs (how well the
  policy's action change matches the expert's; lower is better); NIE = action change under a color
  swap.
- **Protocol.** 1,000 demonstrations per dataset; 5 seeds; mean ± 95% CI; paired (same-seed)
  differences for the key comparison. Loss weights were chosen on separate validation episodes
  from the same grid {0.001, 0.01, 0.1, 1, 10} for λ_inv and λ_resp, by a rule fixed in advance.
  The noise level σ = 30 was fixed beforehand as the smallest value at which BC shows a clear
  shortcut (≥ 20 points lost on `reversed`).

## 4. Results

### 4.1 Main result: SCS ties invariance-only

![Success by split, C2 rho = 0.9](report/figures/success_c2_rho09.png)

**Table 1.** C2, ρ = 0.9, test success (%) and reversed PRE, 5 seeds.

| Method | id | reversed | unseen color | reversed PRE |
|---|---|---|---|---|
| bc | **91.4 ± 1.8** | 66.8 ± 7.6 | 62.0 ± 11.8 | 0.519 |
| bc_cf | 87.5 ± 2.5 | 82.6 ± 3.6 | 68.7 ± 15.7 | 0.205 |
| inv | 89.2 ± 1.9 | **89.6 ± 1.7** | 80.0 ± 3.5 | 0.215 |
| **scs** | 88.3 ± 3.1 | 89.1 ± 3.1 | 81.4 ± 5.8 | 0.215 |
| inv_all | 85.9 ± 4.4 | 83.3 ± 4.1 | 56.1 ± 10.9 | 0.224 |
| bc, true friction | 99.8 | 99.5 | 54.7 | – |
| bc, no probe | 80.2 | 15.3 | 26.2 | – |

- **The shortcut is real and fixable.** BC loses 25 points on `reversed`; invariance-only training
  recovers almost all of it (89.6%; for reference, the ideal probe's friction-classification
  accuracy is 95.8%) at a cost of about 2 points on `id`.
- **SCS ties `inv`:** paired difference on `reversed` −0.5 ± 2.2 points, PRE −0.000 ± 0.007. The
  hypothesis fails on all three criteria: +6.5 points over `bc_cf` (target 15), PRE 5% *higher*
  than `bc_cf` (0.215 vs. 0.205; target at least 25% lower), and 3.1 points below BC on `id`.
- **Over-invariance hurts, as predicted:** `inv_all` is the weakest twin method on `id` and
  `unseen_color`, and on C1 (no shortcut) it reaches 81.5% vs. 86–88% for the others. At larger
  weights it becomes friction-blind (validation PRE → 1, success about 50%).
- The same pattern holds on C2 ρ = 0.7 and C1.

### 4.2 Why the response term doesn't help

![Success vs. weight of the pair term](report/figures/lambda_dose_response.png)

On validation, SCS's success falls steadily as λ_resp grows (93% at 0.001 to 59% at 10), so the
tuning rule picks the smallest weight, at which SCS is essentially `inv`. A control that applies
plain BC to the same pair states at the same weight (`inv_pairw`) falls the same way (90% to 64%).
The loss at high weight therefore comes from **overweighting those states, not from the response
structure**. The underlying reason is the data design: both sides of every physics pair are
already ordinary BC samples, so a network that fits its data already reproduces the expert's
response on training pairs; `L_resp` adds no new targets.

### 4.3 Amount of pair data

![Success vs. pair fraction](report/figures/pair_frac.png)

With 5%, 10% or 25% of demonstrations used as anchors, SCS and `inv` tie at every level (paired
differences +1.7, −0.5, −1.5 points; all CIs include 0). `inv` is already near its best at 5%,
while `bc_cf` needs more pairs (78.5% to 85.3%), so the invariance term is what makes scarce pairs
useful.

### 4.4 Ablation: can the response term work on its own?

We removed the physics twins from the BC data, so `L_resp` became the only route by which
friction counterfactuals reach SCS (not a data-matched comparison).

| Method (no physics twins in BC data) | reversed success | reversed PRE |
|---|---|---|
| inv | 91.2 ± 2.0 | 0.50 |
| scs | 89.4 ± 3.0 | **0.22** |

The response term works on what it targets: it halves PRE (lower on 5/5 seeds). Success does not
improve (paired −1.8 ± 2.8). Breaking PRE down by state explains why: 93% of the held-out pairs
are states from the high-friction trajectory *after* the point where a low-friction expert would
already have released. A correct low-friction policy never reaches them, so errors there barely
affect success. In this task, the counterfactual responses that `L_resp` teaches lie mostly off
the states the policy actually visits.

### 4.5 Unseen frictions and three-level training

Trained on two frictions, every policy learns a two-way switch: success is 85–94% at μ = 0.80,
but 0–3% at μ = 0.04 and 7–17% at μ = 0.17 (overshooting by about 50 and 17 px). The exception at
μ = 0.17 is `inv_all` (31%), which is friction-blind and averages the two behaviors rather than
interpolating. Even BC given the true friction fails at μ = 0.17 (0.4%). The proposal specifies three training frictions, so we
ran a final condition, **C3**, training on μ = 0.06, 0.17 and 0.50 (testing at 0.10 and 0.30).
Color is still tied to low and high friction (ρ = 0.9; mid is 50/50), and each anchor gets
physics twins at both other frictions. Weights were retuned on validation, as before.

**Table 2.** C3, ρ = 0.9, test success (%), 5 seeds.

| Method | id | reversed | μ = 0.10 | μ = 0.30 | μ = 0.04 | reversed PRE |
|---|---|---|---|---|---|---|
| bc | 65.3 | 47.0 | 40.4 | 65.7 | 16.8 | 0.706 |
| bc_cf | 62.7 | 58.5 | 46.1 | 72.2 | 23.2 | 0.458 |
| inv | 62.7 | **60.2** | 45.1 | 71.4 | 26.8 | 0.452 |
| **scs** | 61.3 | 57.9 | 45.1 | 70.3 | 25.3 | **0.451** |
| inv_all | 61.8 | 58.5 | 47.8 | 67.8 | 16.4 | 0.485 |
| bc, true friction | 98.8 | 98.4 | 58.1 | 92.8 | 5.3 | 0.331 |

- **Interpolation is largely fixed, at least with the true friction.** The oracle goes from 0.4% at
  μ = 0.17 (two levels) to 93% at 0.30 and 58% at 0.10. The learned policies no longer fall off a
  cliff between training levels: 45–72%, close to their success on the training levels. Below the
  training range (μ = 0.04) they still fail.
- **But friction becomes much harder to read.** At σ = 30 the probe separates mid from high only
  68.9% of the time, and a Bayes-optimal probe classifier is right about 72% of the time over the
  three levels. All learned policies reach only 56–60% even without any color correlation. They
  hedge toward the middle, overshooting at low and undershooting at high friction. This fails our
  pre-set "≥ 80% without correlation" check for every method; we report it rather than retune σ.
- **The shortcut is smaller, and invariance still fixes it:** BC loses 18 points on `reversed`, and
  `inv` recovers 13, reaching the no-correlation level.
- **SCS still ties `inv`:** paired difference on `reversed` −2.3 ± 2.7 points, PRE −0.001 ± 0.004.
  Per friction level the two are within about 4 points (largest gap 3.7 at μ = 0.17) with no
  significant difference; every paired CI includes 0, also at ρ = 0.5, where gaps reach 6.7 points
  at μ = 0.06. A third friction level did not make the response term useful.

## 5. Discussion and limitations

- **What worked:** counterfactual data plus feature invariance on nuisance pairs. It is cheap
  (5% of demonstrations as anchors suffices) and closes most of the shortcut gap.
- **What didn't:** the response term. It is redundant when both sides of each physics pair are
  training samples, and when it is the only source of that information it corrects actions on
  states a successful policy doesn't visit.
- **When response supervision might matter:** tasks where friction changes the action at every
  step along the visited trajectory (continuous force control), rather than one release decision.
- **Invariance generalizes only partly.** In a pilot condition with friction fixed and only
  red/green color pairs (C0), `inv` became exactly invariant to red↔green (NIE 0.00 px), but
  reduced NIE on unseen blue by only 11% (4.51 vs. 5.11 px for BC, lower on 5/5 seeds). Pair-based
  invariance mostly holds along the directions the pairs cover.
- **Limitations:** state-vector observations, not images (the proposal's main learner is a visual
  policy); a single low-dimensional task with a scripted expert; one noise level, chosen
  for two frictions, which makes three frictions hard to read (C3 success about 60%); two
  training frictions in the main study (three in C3); the response loss uses only state-matched
  pairs.
- **Process note:** an early version summed `L_resp` over the action chunk (about 16× too large),
  which made SCS look much worse (73%); after the fix and an equal tuning budget, SCS ties `inv`.

## 6. Conclusion

In a controlled benchmark where the color shortcut is real, counterfactual data plus invariance
fixes it, and the selective physics-response term of SCS adds nothing to success. The negative
result is robust across correlation strengths, pair budgets, loss weights and the number of
training frictions, and an ablation
locates the reason in the task: the extra information the response term carries concerns states
that do not affect success. Testing SCS on a task with continuous, per-step dependence on the
physical parameter is the natural next step.
