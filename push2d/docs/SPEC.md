# SCS-Push2D: a 2D friction-and-color pushing benchmark for Selective Counterfactual Supervision

A small, fully scripted 2D pushing environment for testing the main hypothesis of the CS 59300 project
*"Learning What Should Change: Paired Counterfactual Supervision for Selectively Sensitive Imitation Learning"*
before (or instead of) the ManiSkill3 setup.

This document is the implementation spec. Build it milestone by milestone (Section 10), and do not move on
until that milestone's checks pass.

---

## 1. Background (read this first)

### 1.1 Research question

Can an imitation-learning policy learn **which** changes in the scene should change its behavior?

- Changing the object's **color** should **not** change the expert's action. Color is a *nuisance*.
- Changing the floor **friction** **should** change the expert's action. Friction is *causal*.

Plain behavior cloning (BC) is never told which is which. When color and friction are correlated in the
training data (for example, 90% of slippery pucks are red), BC can learn "red means slippery" and fail when
the correlation is reversed at test time. Methods that make the policy invariant to everything can fail the
other way: they also ignore the physical evidence the policy needs.

### 1.2 Hypothesis

**SCS (Selective Counterfactual Supervision)** trains on paired demonstrations. It is invariant to nuisance
changes and reproduces the expert's action change under physics changes. That should give:

- higher success on **reversed color–friction correlation** than BC with the same counterfactual data,
- lower **Physical Response Error** than invariant-only BC,
- about the same **in-distribution** success.

### 1.3 Definitions

| Symbol | Meaning |
|---|---|
| `o⁰`, `a*⁰` | Reference observation and its expert action chunk |
| `oⁿ` | **Nuisance twin**: same state and friction, different color. The expert action is unchanged (`a*⁰`). |
| `oᵖ`, `a*ᵖ` | **Physics twin**: same state and color, different friction. The expert is re-run, so the action changes. |
| `f(o)` | Policy encoder features (64-d, LayerNorm) |
| `â` | Predicted action chunk |
| `Δâ = âᵖ − â⁰` | The policy's action change under the physics change |
| `Δa* = a*ᵖ − a*⁰` | The expert's action change under the physics change |

Losses:

```
L_BC   = || â − a* ||²                       (every sample)
L_inv  = || f(o⁰) − f(oⁿ) ||²                (nuisance pairs)
L_resp = || (âᵖ − â⁰) − (a*ᵖ − a*⁰) ||²      (physics pairs)
```

### 1.4 Methods

| ID | Name | Training data | Loss |
|---|---|---|---|
| `bc` | BC | Biased base data only | `L_BC` |
| `bc_cf` | BC + counterfactual data | Base data + all twin samples, mixed in as independent samples | `L_BC` |
| `inv` | Invariant-only | Same data as `bc_cf` | `L_BC + λ_inv L_inv` |
| `scs` | SCS (ours) | Same data as `bc_cf` | `L_BC + λ_inv L_inv + λ_resp L_resp` |
| `inv_all` | Invariant-to-everything (ablation) | Same data as `bc_cf` | `L_BC + λ_inv (L_inv + ‖f(o⁰) − f(oᵖ)‖²)` |

`bc_cf`, `inv`, `scs` and `inv_all` must see **exactly the same observations and labels**, drawn in the same
order with the same seed. They differ only in how they use the pair metadata.

> With no physics pairs (condition C0), `L_resp` has nothing to act on and `scs` is identical to `inv`.
> The code must detect this case and log a warning instead of failing silently.

### 1.5 Conditions (run in this order)

| Condition | Friction in training | Color–friction correlation | Purpose |
|---|---|---|---|
| **C0** color only | Fixed at `mu_mid` | None (color is random) | Sanity check: all methods should tie, and the invariance loss should cost nothing |
| **C1** friction, no shortcut | `{mu_low, mu_high}` | ρ = 0.5 | Physics sensitivity with no shortcut available |
| **C2** friction + shortcut | `{mu_low, mu_high}` | ρ ∈ {0.7, 0.9} | Main test: train with the correlation, test with it reversed |

The environment, network, demo count and pair budget stay the same across C0–C2. Only the factor
distribution changes.

---

## 2. The task: FrictionPush2D

A top-down 2D scene in the style of Push-T, built on **pymunk**. A circular pusher (kinematic, controlled by
target position with a PD controller, as in gym-pusht) pushes a **disk** toward a fixed goal and then lets go.
The disk slides to a stop under Coulomb floor friction. **Success means the disk comes to rest within
`success_tol` of the goal.**

Friction matters because of when the pusher has to let go. A slippery disk keeps sliding a long way after
release, so the expert lets go early. A sticky disk stops almost immediately, so the expert pushes nearly all
the way. Releasing at the wrong time makes the disk overshoot or stop short.

### 2.1 Episode structure

1. **Reset.** Sample the friction `mu` and `color` from the condition's factor distribution (Section 4).
   Put the disk at rest at a random point **150–190 px** from the goal, in a random direction. Put the
   pusher just behind the disk on the disk→goal line, with a 2 px gap. (At 190 px the pusher center sits
   232 px from the goal, 18 px from the wall's center line, so its edge clears the wall's inner face by
   1 px. 190 px is the largest start distance that fits in every direction.)
2. **Probe (scripted; not controlled by the policy).** For `probe_push_steps` control steps the pusher
   pushes toward the goal at about 60 px/s (default `probe_push_steps = 6`, 0.3 s). It then holds still
   (its velocity is set to zero) for `probe_coast_steps` (default 34, 1.7 s) while the disk slides to a
   stop. The coast window must be long
   enough for the disk to stop at every friction level (about 1.5 s at `mu_xlow`), so the disk is always at
   rest when the control phase starts. The disk's displacement along the push direction at each probe step is recorded as
   `probe_context` (length `probe_push_steps + probe_coast_steps` = 40). This is how friction becomes
   observable: after the probe push the disk slides 23.3 px at `mu_low` and 2.86 px at `mu_high`
   (measured; a ratio of about 8×).
3. **Control.** The policy (or expert) outputs a pusher target every control step.
   The environment tracks two flags, which are part of the state:
   - `in_contact = ‖pusher − disk‖ < r_disk + r_pusher + release_gap`, a geometric test. It doesn't depend
     on the push direction `u`, which flips when the disk passes the goal, and it doesn't use pymunk's
     contact callbacks, which can flicker.
   - `released`, a **latched** flag. It starts `False` and becomes `True` at the first control step where
     the pusher was in contact earlier in the control phase and now isn't. Once `True`, it stays `True`
     for the rest of the episode. The probe never sets it.
4. **Termination.** The episode ends when `released` is `True` and the disk has been at rest
   (`speed < v_rest`) for `n_rest` consecutive steps. It also ends at `max_steps`. Termination is effectively "one push", so a wrong release time can't be
   fixed with a second push. That is intentional. An episode cut off at `max_steps` (truncated) counts as a
   failure even if the disk is inside the tolerance; the truncation rate is logged as its own metric.

### 2.2 Physics

| Parameter | Value | Notes |
|---|---|---|
| Arena | 512 × 512 px, static walls | Same as Push-T |
| Goal | (256, 256), fixed | |
| Disk | radius 25 px, mass 1 | Dynamic body |
| Pusher | radius 15 px | **Kinematic** body |
| Space | `gravity = (0, 0)`, `damping = 1.0` | In pymunk, `damping = 1.0` means **no** viscous damping. Note that gym-pusht uses `0.0`, which removes all velocity every step. Do not copy that value. |
| Floor friction | `PivotJoint(static_body, disk, (0,0), (0,0))` with `max_bias = 0`, `max_force = mu · m · g` | Standard pymunk top-down friction (as in pymunk's "tank" example). Optionally add a `GearJoint` with `max_bias = 0` for rotational friction. |
| `g` | 1000 px/s² | So the friction deceleration is `mu · g` px/s² |
| Contact friction (shapes) | 0.3 | Disk–pusher contact |
| Elasticity (shapes) | 0.0 | So the disk doesn't bounce off the pusher and trigger `released` too early |
| Physics dt | 0.005 s | |
| Control rate | 20 Hz (10 physics substeps per action) | 10 Hz is too coarse for timing the release |
| Pusher PD | `k_p = 100`, `k_v = 20` | Same as gym-pusht: `vel += (k_p (target − pos) − k_v vel) · dt` |
| `max_steps` | 200 (10 s) | Counts **control** steps only. The 40 probe steps come before and are not counted. |
| `success_tol` | 15 px | |
| `v_rest`, `n_rest` | 1 px/s, 3 steps | |

**Friction levels** (`mu`, deceleration `mu·g`, approximate slide distance after release at 120 px/s, which is
`v² / (2 mu g)`):

| Name | `mu` | Decel (px/s²) | Slide distance from 120 px/s | Use |
|---|---|---|---|---|
| `mu_xlow` | 0.04 | 40 | ~180 px | Extrapolation test only |
| `mu_low` | 0.06 | 60 | ~120 px | Train (C1, C2) |
| `mu_mid` | 0.17 | 170 | ~42 px | C0 fixed value; interpolation test in C1/C2 |
| `mu_high` | 0.50 | 500 | ~14 px | Train (C1, C2) |
| `mu_xhigh` | 0.80 | 800 | ~9 px | Extrapolation test only |

An expert that assumes `mu_low` on a `mu_high` disk stops about 100 px short. One that assumes `mu_high` on a
`mu_low` disk overshoots by about 100 px. Both errors are far larger than the 15 px tolerance.

### 2.3 Observation (state mode, built first)

A flat float vector, normalized with training-set statistics:

| Field | Dim | Notes |
|---|---|---|
| `pusher_pos` | 2 | px |
| `pusher_vel` | 2 | px/s, plus Gaussian noise `sigma_vel` |
| `disk_pos` | 2 | px |
| `disk_vel` | 2 | px/s, plus Gaussian noise `sigma_vel` |
| `goal_pos` | 2 | Constant; kept for generality |
| `color_rgb` | 3 | Red `(0.9, 0.15, 0.15)`, green `(0.15, 0.8, 0.2)`, unseen blue `(0.2, 0.3, 0.9)` |
| `probe_context` | 40 | Disk displacement along the probe direction at each probe step (px), with probe noise (below) |
| `released` | 1 | The latched flag from Section 2.1, as 0/1. The expert's behavior depends on it, so the policy must see it; otherwise BC would have to guess a hidden switch between push and release. |

Total dimension: 54.

**Probe noise** is independent per reading:

```
probe_obs = probe_true + ε,   ε ~ N(0, sigma_read²) independently for each of the 40 readings
```

Defaults: `sigma_read = 50 px`, `sigma_gain = 0` (off), `sigma_vel = 2 px/s`.

The noise-free probe is the same in every episode at a given friction (the start is rotation-symmetric),
and the `mu_low` and `mu_high` probes differ by `‖Δ‖ = 103.6 px` over the 40 readings. With per-reading
Gaussian noise the best possible low/high classifier is linear, with accuracy `Φ(‖Δ‖ / 2σ)`:
`sigma_read` = 61.5 / 50.0 / 40.4 / 31.5 px gives 80 / 85 / 90 / 95%. The default 50 px gives 85%, and
Gate G3 measured logistic regression at 84.9% and a 2×256 MLP at 84.0%.

A per-episode gain `g ~ LogNormal(0, sigma_gain)` (`probe_obs = g · probe_true + ε`) is still in the code,
but off. Gain noise can be undone: the trace's shape (push phase vs. coast phase) identifies friction
regardless of scale, so a nonlinear model could read friction that a linear probe can't. Gate G3 checks
for exactly that.

`sigma_read` sets how hard the hidden friction is to read, which makes color an attractive shortcut while
friction stays inferable. It is tuned **once**, using BC only (Gate G4), and then frozen. Leave
`sigma_vel` small.

Friction is visible only through the probe. While the disk is being pushed, the kinematic pusher sets its
speed, so friction doesn't show there.

Image mode (96×96 RGB render plus `probe_context`) is a later extension (Section 11). Keep the rendering
code separate so it can be added without touching the rest.

### 2.4 Action

- **In the environment:** an absolute pusher target position in px (the Push-T convention).
- **In the policy:** a **delta target** `target − pusher_pos`, normalized. The dataset stores both forms.
  Every entry `k` of a chunk predicted at step `t` is relative to the **current** pusher position:
  `act_chunk[t, k] = target_{t+k} − pusher_pos_t`.
- **Chunks:** the policy predicts `chunk_len = 8` future actions. At evaluation it **re-plans every step
  and executes only the first action**. (Executing several actions per prediction makes the release timing
  too coarse.) Temporal ensembling can be a config option.
- **Chunk padding:** for steps near the end of an episode, where `t + k` goes past the last step, pad the
  chunk by repeating the last recorded action. Store a `chunk_mask [8]` alongside it so padding can be
  excluded from the loss later if needed. By default the loss uses all 8 entries.

---

## 3. Scripted expert

The expert is a **pure function** `act(state, mu) -> target`. It keeps no memory of its own; the only
history it uses is the environment's latched `released` flag, which is part of the state. So it can label
any state under any friction, which the physics twins depend on.

```python
def expert_act(state, mu, cfg):
    disk, v_disk, pusher = state.disk_pos, state.disk_vel, state.pusher_pos
    u       = unit(cfg.goal - disk)                       # push direction (for aiming)
    w       = unit(disk - pusher)                         # direction the pusher pushes; doesn't flip at the goal
    d_rem   = dot(cfg.goal - disk, w)                     # remaining distance; < 0 once past the goal
    speed   = max(dot(v_disk, w), 0.0)
    d_stop  = speed**2 / (2 * mu * cfg.g)                 # where the disk would stop if released now
    contact = disk - (cfg.r_disk + cfg.r_pusher) * u      # pusher position that touches the back of the disk

    if state.released or d_stop >= d_rem - cfg.release_margin:
        away = unit(pusher - disk)                        # RELEASE: retreat_point, on the pusher's side
        return disk + (cfg.r_disk + cfg.r_pusher + cfg.retreat_dist) * away
    v_cap = sqrt(2 * mu * cfg.g * cfg.max_release_dist)   # PUSH at cruise speed, capped so release <= R
    lead  = cfg.push_lead * min(1, v_cap / (cfg.k_p * cfg.push_lead / cfg.k_v))
    step  = contact + lead * u - pusher
    return pusher + clip_norm(step, lead)                 # target at most `lead` from the pusher
```

Two details matter for precision and robustness:

- **Speed-limited push.** The target is never more than `lead` from the pusher, so the pusher approaches
  the disk at cruise speed and hits it at the speed it should travel. Without this, the 23–35 px gap left by
  a slippery probe makes the PD controller hit the disk at ~150 px/s, already past the release point.
  The cruise speed is capped at `sqrt(2·mu·g·max_release_dist)` (`max_release_dist = 120 px`), so even at
  `mu_xlow` the disk reaches a constant speed before the release point; the cap binds only at `mu_xlow`.
- **Flip-free release test.** Distance and speed are measured along `w = unit(disk − pusher)`, not `u`.
  `u` flips when the disk passes the goal; at `mu_xhigh` the disk can cross the goal before `released`
  latches, and a `u`-based test would switch back to PUSH from the far side.

The release target (`retreat_point`) is a point `retreat_dist` beyond contact on the **pusher's side** of
the disk, so the pusher trails the sliding disk at a fixed distance. It is **not**
`pusher − retreat_dist·u`: that target moves back every step, so the pusher would keep retreating until it
hit a wall. It is also **not** `contact − retreat_dist·u`: `u` flips when the disk slides past the goal,
which puts that target ahead of the disk and drives the pusher through it.

Starting values: `push_lead = 24 px` (about 120 px/s at steady state, since `v ≈ k_p · lead / k_v`;
measured ~105 px/s because the target is held for a whole control step), `max_release_dist = 120 px`,
`release_gap = 6 px` (env config), `release_margin = 0`, `retreat_dist = 40 px`.

The probe uses the same `contact + lead·u` rule with `probe_lead = 12 px` (about 60 px/s).

Requirements:

- The expert has to work at **every** friction level in Section 2.2, including both extrapolation levels.
  If it fails at `mu_xlow` because the start is too close for a full-speed push, it should simply release
  earlier at a lower speed. The `d_stop` rule already does this.
- Tune `release_margin` so the median final error is below 5 px at every level (Gate G1).

---

## 4. Factor sampling and correlation

`src/scs/data/factors.py`

```python
@dataclass
class FactorSpec:
    mu_levels: list[str]          # e.g. ["mu_low", "mu_high"]
    colors: list[str]             # e.g. ["red", "green"]
    rho: float | None             # None = independent; else P(red | mu_low) = P(green | mu_high) = rho
    fixed_mu: str | None = None   # C0 only
```

| Condition | `mu` | `color` |
|---|---|---|
| C0 | always `mu_mid` | red/green, 50/50 |
| C1 | `mu_low`/`mu_high`, 50/50 | independent, 50/50 (ρ = 0.5) |
| C2-ρ | `mu_low`/`mu_high`, 50/50 | `P(red | mu_low) = P(green | mu_high) = ρ`, with ρ ∈ {0.7, 0.9} |

Sampling must use an explicit `np.random.Generator` passed in, never global RNG state.

---

## 5. Data generation

`src/scs/data/generate.py`, called by `scripts/generate_data.py`.

### 5.1 Base dataset

`n_base_episodes = 1000` per condition per seed. Each episode is: sample the initial state → sample `(mu,
color)` from the `FactorSpec` → run the probe → run the expert until termination. Record one sample per
control step.

### 5.2 Paired anchors

A fixed random fraction `pair_frac` of base episodes (default 0.10; sweep {0.05, 0.10, 0.25}) are **anchors**.
The anchor set is the same for every method. For each anchor episode with factors `(mu, c)`:

**Nuisance twin.** Same initial state and `mu`, other training color `c'`.

- The trajectory and actions are identical, so build `oⁿ` by swapping `color_rgb` in each `o⁰`.
- In the unit tests, also re-simulate it and assert the actions match.
- C0 has nuisance twins only.

**Physics twin (C1, C2).** Same initial state and color, other training friction `mu'`.

1. **Full re-rolled trajectory.** Run the probe and expert from the same initial state under `mu'`. These
   samples are added to the BC pool for `bc_cf`, `inv`, `scs` and `inv_all`.
2. **State-matched pairs for `L_resp`, built in both directions.** Relabel the states of **both**
   trajectories: each step of the anchor trajectory (`mu`) under `mu'`, and each step of the re-rolled twin
   trajectory (`mu'`) under `mu`. For a state `s_t` from a trajectory with friction `m`, the other friction
   is `m'`:
   - The pair is `(o_t under m, o_t under m')`. The two observations are identical except for
     `probe_context`, which is the probe recorded under each friction from the same initial state.
     Position, velocity, color and the `released` flag stay the same.
   - Each side's label is the expert chunk from `env.set_state(s_t)`, `env.set_mu(·)`, then rolling the
     expert out for `chunk_len` steps.
   - Store each pair as (`mu_low` side, `mu_high` side), so `Δa*` always means "high minus low".
   - Keep the pair only if the first-action difference is greater than `resp_threshold` (default 5 px).
     Log the fraction kept, separately for pairs from `mu_low` and `mu_high` trajectories.
   - **Why both directions:** the two experts disagree in the "release zone", between where the
     `mu_low` expert would let go and where the `mu_high` expert does. Only a `mu_high` trajectory
     reaches that zone before `released` is set, so a `mu_low` anchor alone contributes about one
     disagreeing step. Relabeling both trajectories means every anchor contributes those states,
     whichever friction it was sampled with. This is what the physics implies, not a bug, but without
     it the number of pairs would depend on the anchor's friction.
   - **Noise:** the two sides of a pair (and the nuisance twin) use the **same noise draws**: the same
     per-reading probe noise `ε` and velocity noise (Section 2.3). Only friction differs. The draws are
     a function of the episode seed only, and `episodes.npz` stores them.
   - Relabeling uses the full environment state, including `released`, contact history and the rest
     counter, so relabeling a state under its own friction reproduces the recorded chunk exactly
     (tested).
   - All kept `oᵖ_t` with labels `a*ᵖ_t` are **also** added to the shared BC pool, so the data-identity rule
     in Section 1.4 holds.

**Log the effective correlation.** In C2, twins are anti-correlated with the base data by construction.
`generate.py` must report the color–friction correlation of the final BC pool, so it's clear how much
decorrelation `bc_cf` gets for free.

### 5.3 Storage

One `.npz` file per (condition, seed) under `data/<condition>/seed<k>/`:

| File | Contents |
|---|---|
| `bc_pool.npz` | `obs [N,54]`, `act_chunk [N,8,2]` (delta, px), `target_chunk [N,8,2]` (absolute, px), `chunk_mask [N,8]`, `episode_id`, `t`, `mu`, `color_id`, `source ∈ {base, nuisance_twin, physics_twin_traj, physics_pair}` |
| `nuisance_pairs.npz` | `obs0 [P,54]`, `obsn [P,54]`, `act0 [P,8,2]`, `mask0`, `episode_id`, `t` |
| `physics_pairs.npz` | `obs0`, `obsp`, `act0`, `actp`, `mask0`, `maskp` (side 0 = `mu_low`), `origin_mu_id`, `episode_id`, `t` |
| `episodes.npz` | Per base episode: `seed`, `mu_id`, `color_id`, `is_anchor`, `success`, `truncated`, `probe_true`, and the noise draws `probe_eps`, `gain`, `vel_eps` |
| `meta.json` | Config hash, factor counts, effective correlation (base episodes, base samples, final pool), pair counts, fraction of physics pairs kept by origin friction, mean first-action `‖Δa*‖` |
| `norm_stats.json` | Observation and action mean/std, computed on `bc_pool` with `source == base`. Any feature with std < 1e-6 (such as `goal_pos`) gets std = 1, so it is only centered. Don't use a tiny floor like 1e-6: a feature that is constant in training but varies at test time would blow up. `color_rgb` uses a fixed mean 0.5 / std 0.5: its blue channel is 0.15 or 0.2 in training (std 0.025), which would put the unseen blue at +29 std. |

`bc` trains only on `source == base`.

---

## 6. Model and training

### 6.1 Policy

`src/scs/models/policy.py`

```
obs (54) → MLP [256, 256] (GELU) → Linear 64 → LayerNorm(elementwise_affine=False) = f(o)
f(o) → MLP [256] (GELU) → Linear (8 × 2) = â
```

LayerNorm without learnable scale stops `L_inv` from being satisfied by shrinking all features toward zero.
`forward` returns `(features, action_chunk)`.

Variants, selected by config:

- `input_mode=oracle_mu`: append the true normalized `mu`. Upper bound.
- `input_mode=no_probe`: zero out `probe_context`. Shows that friction can't be inferred without the probe.
- `input_mode=no_color`: drop `color_rgb`. A color-blind upper bound for invariance.

### 6.2 Losses

`src/scs/methods/losses.py`. Each loss is a pure function of tensors, with no data loading inside.

```python
def bc_loss(pred, target):                       # MSE on normalized action chunks
def inv_loss(f0, fn):                            # mean ||f0 - fn||^2
def resp_loss(pred0, predp, act0, actp):         # mean ||(predp - pred0) - (actp - act0)||^2
```

`src/scs/methods/registry.py` maps each method name to a `MethodSpec`:

```python
@dataclass(frozen=True)
class MethodSpec:
    use_twin_samples: bool     # include twin samples in the BC pool
    lambda_inv: float          # 0 = off
    lambda_resp: float         # 0 = off
    inv_on_physics: bool       # True only for inv_all
```

### 6.3 Training loop

`src/scs/train.py`

- Each step draws one BC batch (256) from the pool. If the method uses pairs, it also draws one nuisance
  pair batch (256) and one physics pair batch (256).
- **Fairness:** the BC batch stream depends only on the seed, not the method. Pair batches are drawn
  from separate generators, so turning a loss on or off doesn't change which BC samples are seen.
- Optimizer: AdamW, lr 1e-3, weight decay 1e-4, 100k steps, 1k-step linear warmup then cosine,
  gradient-norm clipping at 1.0 (about 3 min per run on the A100 alone). M4 measured lr 3e-4 / 30k steps leaving `bc` at 78–85% `id` success on C0, because release
  timing has to land on the exact control step; lr 1e-3 / 100k gives 100% on `id` and `unseen_color`
  for seeds 0–2. The same budget applies to every method.
- Logging: the value of each loss term, saved to `outputs/runs/<cond>/<method>/seed<k>/log.csv`. Save the
  final checkpoint and the resolved config.

### 6.4 Hyperparameter selection (protocol, not code)

- Choose `λ_inv` and `λ_resp` from {0.1, 1, 10} using the **balanced** validation split only. Never use
  the reversed split for selection.
- Give `inv` and `scs` the same tuning budget.
- Fix `sigma_read` and `sigma_vel` before any method comparison (Gate G4) and keep them for all
  conditions (`sigma_gain` stays 0).

---

## 7. Evaluation

`src/scs/evaluate.py` and `src/scs/metrics.py`

### 7.1 Test splits

Each split has 200 episodes with fixed initial-state seeds, shared across all methods.

| Split | `mu` | Color | Conditions |
|---|---|---|---|
| `id` | Training distribution | Training distribution | All |
| `unseen_color` | Training distribution | blue | All |
| `balanced` | low/high, 50/50 | Independent | C1, C2 |
| `reversed` | low/high, 50/50 | `P(green | mu_low) = P(red | mu_high) = ρ` | C2 |
| `interp` | `mu_mid` | red/green, 50/50 | C1, C2 |
| `extrap` | `mu_xlow` / `mu_xhigh` | red/green, 50/50 | C1, C2 |

(In C1, `id`, `balanced` and `reversed` are the same split, so run `balanced` only.)

### 7.2 Metrics

| Metric | Definition | Better |
|---|---|---|
| Success rate | Disk at rest within 15 px of the goal | Higher |
| Final error | Median distance from disk to goal at termination (px) | Lower |
| Overshoot / undershoot | Signed final error along the push line; shows which way a policy fails | Closer to 0 |
| Truncation rate | Fraction of episodes cut off at `max_steps` (all counted as failures) | Lower |
| **NIE** (Nuisance Invariance Error) | Mean `‖π(o) − π(oⁿ)‖` (first action, px) on held-out nuisance pairs | Lower |
| **PRE** (Physical Response Error) | `E‖Δâ − Δa*‖ / E‖Δa*‖` on held-out physics pairs (C1, C2) | Lower |

Held-out pairs are built from evaluation episodes with the same procedure as in Section 5.2.

### 7.3 Outputs

- Each run appends one JSON line per split to `outputs/results.jsonl`, with fields `condition, rho,
  pair_frac, method, input_mode, seed, split, success, final_err, signed_err, truncated, nie, pre`.
- `scripts/aggregate_results.py` writes a mean ± 95% CI table over 5 seeds, as CSV and Markdown.
- `scripts/plot_results.py` draws success by split and method for each condition, plus PRE and NIE bars.

### 7.4 Expected results (to compare against, not to tune toward)

| Condition | Expected pattern |
|---|---|
| C0 | All methods tie on `id` and `unseen_color`. `inv` has lower NIE. |
| C1 | All methods do reasonably well. `inv_all` should lose physics sensitivity (high PRE, overshoot or undershoot). `scs` should have the lowest PRE. |
| C2, ρ = 0.9 | `bc` drops sharply on `reversed`. `bc_cf` and `inv` recover part of it. The project's hypothesis is that `scs` recovers the most: at least 15 points over `bc_cf` on `reversed`, PRE at least 25% lower, and within 3 points on `id`. |

**Treat the 15-point target as the hypothesis being tested, not a likely outcome.** Both sides of every
physics pair are also in the BC pool, so a network that fits the pool exactly already has `Δâ = Δa*` on
those samples, and `L_resp` adds nothing there. Any benefit of `L_resp` has to come from generalization:
weighting pairs more heavily, and tying the two sides together through shared features. Much of any gain
over `bc_cf` may come from `L_inv`, which `inv` also has. So:

- **The key comparison is `scs` vs. `inv`**, on `reversed` success and on PRE for held-out pairs. A tie is a
  valid, reportable result. The abstract allows for a negative result.
- **Optional control `bc_cf_pairw`:** `bc_cf` with physics-pair samples upweighted so their share of the
  gradient matches `scs`. If `scs` beats `inv` but not `bc_cf_pairw`, the gain comes from reweighting, not
  from the pair structure.

A negative result is still a valid result. Report it as it comes out.

---

## 8. Repository structure

```
scs-push2d/
├── README.md
├── pyproject.toml                 # package "scs", Python >= 3.10
├── configs/
│   ├── env/default.yaml           # Section 2 parameters
│   ├── expert/default.yaml        # Section 3 parameters
│   ├── condition/
│   │   ├── c0.yaml
│   │   ├── c1.yaml
│   │   ├── c2_rho07.yaml
│   │   └── c2_rho09.yaml
│   ├── method/{bc,bc_cf,inv,scs,inv_all}.yaml
│   └── train/default.yaml
├── src/scs/
│   ├── __init__.py
│   ├── config.py                  # dataclass configs + YAML loading + CLI overrides
│   ├── envs/
│   │   ├── __init__.py
│   │   ├── physics.py             # pymunk space, bodies, floor-friction joints
│   │   ├── friction_push.py       # FrictionPush2D (gymnasium.Env): reset/step/get_state/set_state/set_mu
│   │   ├── probe.py               # scripted probe, returns probe_context
│   │   └── render.py              # RGB rendering (debug GIFs now, image obs later)
│   ├── experts/
│   │   └── scripted.py            # expert_act(state, mu, cfg), rollout helpers
│   ├── data/
│   │   ├── factors.py             # FactorSpec, sampling with rho
│   │   ├── generate.py            # base episodes, anchors, twins, pairs
│   │   ├── dataset.py             # BCPool, NuisancePairs, PhysicsPairs (torch Datasets)
│   │   └── splits.py              # test split definitions
│   ├── models/
│   │   └── policy.py
│   ├── methods/
│   │   ├── losses.py
│   │   └── registry.py
│   ├── train.py
│   ├── evaluate.py
│   ├── metrics.py
│   └── utils/
│       ├── seeding.py
│       ├── normalization.py
│       └── io.py
├── scripts/
│   ├── check_env.py               # Gates G1–G3; writes debug GIFs
│   ├── generate_data.py
│   ├── check_shortcut.py          # Gate G4
│   ├── run_condition.sh           # all methods × seeds for one condition
│   ├── aggregate_results.py
│   └── plot_results.py
├── tests/
│   ├── test_physics.py
│   ├── test_expert.py
│   ├── test_factors.py
│   ├── test_pairs.py
│   └── test_losses.py
├── data/                          # generated, gitignored
└── outputs/                       # runs, results, plots; gitignored
```

### Code conventions

- **One responsibility per module.** The environment knows nothing about datasets, losses know nothing
  about the environment, and the training loop reads all method behavior from `MethodSpec`.
- **All randomness comes from explicit `np.random.Generator` or `torch.Generator` objects** derived from
  the run seed in `utils/seeding.py`. No global `np.random` calls.
- **Configs are typed dataclasses** loaded from YAML, with `key=value` CLI overrides (for example
  `train.steps=10000`). Every run saves its resolved config.
- **Units:** px, s and px/s inside the environment. Normalization happens only in `utils/normalization.py`.
- Type hints on public functions, short docstrings, `ruff` for lint and format, `pytest` for tests.
- Dependencies: `pymunk>=6.6`, `numpy`, `torch`, `gymnasium`, `pyyaml`, `imageio`, `opencv-python`
  (rendering), `pandas`, `matplotlib`, `pytest`. Do not depend on pygame.

---

## 9. Acceptance gates

`scripts/check_env.py` and `scripts/check_shortcut.py` print PASS or FAIL for each gate.

| Gate | Check | Pass criterion | If it fails |
|---|---|---|---|
| **G1** Expert works | Expert success at every `mu` level, 200 episodes each | ≥ 98% at `mu_low/mid/high`, ≥ 95% at `mu_xlow/xhigh`; median error < 5 px | Tune `release_margin`, `push_lead`, start distance |
| **G2** Friction changes the action | (a) Mismatched expert: `mu_low` assumed on a `mu_high` disk, and the reverse. (b) Fraction of physics pairs kept. | (a) Success ≤ 20% both ways. (b) ≥ 10% of relabeled steps kept, and mean `‖Δa*‖` ≥ 20 px on kept pairs, measured on the **first action** (delta target, px). | Widen the gap between `mu_low` and `mu_high`, or raise the push speed |
| **G3** Probe reveals friction, without a nonlinear leak | Logistic regression and a small MLP (2×256) from `probe_context` to `mu` class (`mu_low` vs. `mu_high`; 8k train / 2k val / 4k test probes from env resets) | ≥ 99% accuracy with no noise; 80–95% for logistic regression at the chosen `sigma_read`; the MLP at most 2 points above logistic regression | Lengthen or strengthen the probe; adjust noise. If the MLP beats logistic regression, the noise model can be undone. |
| **G4** The shortcut exists | Train `bc` on C2 with ρ = 0.9 | `reversed` success is at least 20 points below `id` | Increase `sigma_read` once, re-check G3, then **freeze** |
| **G5** C0 sanity | Run C0 for all methods | `bc`, `bc_cf` and `inv` within CI on `id` and `unseen_color` | Look for a bug in the pair or loss code |

Also run `oracle_mu` (should pass `reversed`) and `no_probe` (should fail `reversed`) as checks that the
benchmark measures what it is meant to.

### Unit tests

- `test_physics.py`: a disk launched at speed `v` slides `v² / (2 mu g)` within 5%. With no push, the disk
  doesn't move (static friction holds). `set_state` followed by a step is deterministic. After the probe, the disk is at rest at every `mu`
  level.
- `test_expert.py`: `expert_act` is pure (same input gives the same output). The expert succeeds on 20
  fixed seeds at each level.
- `test_factors.py`: the empirical `P(red | mu_low)` is within ±0.02 of ρ over 10k samples.
- `test_pairs.py`: nuisance-twin trajectories, when re-simulated, have actions identical to the anchor's.
  Physics pairs differ only in `probe_context` and labels, and share the anchor's noise. Relabeling any
  mid-episode state under its own friction gives the recorded chunk, padding and mask included.
- `test_losses.py`: `resp_loss` is zero when `Δâ = Δa*`. `inv_loss` is zero for identical features.
  `scs` with no physics pairs produces the same gradients as `inv`.

---

## 10. Milestones

The work is grouped into three stages (rev 7). Stages 2 and 3 run straight through and stop only
if an automatic check fails.

**Stage 1: build and calibrate** (done)

| # | Milestone | Done when |
|---|---|---|
| M0 | Scaffolding: package, configs, seeding, ruff, pytest | `pytest` runs (empty) |
| M1 | Physics, environment, probe, render | `test_physics.py` passes; debug GIF of one episode at each `mu` |
| M2 | Scripted expert | `test_expert.py` passes; G1 and G2(a) pass |
| M3 | Factors, data generation, twins, pairs | `test_factors.py` and `test_pairs.py` pass; G2(b) and G3 pass; `meta.json` shows the effective correlation |
| M4 | Dataset loaders, policy, losses, train/evaluate for `bc` | `test_losses.py` passes; `bc` reaches ≥ 90% `id` success on C0 |
| M5 | **C0** with `bc`, `bc_cf`, `inv` × 5 seeds | G5 passes; results table produced |
| M6 | Shortcut calibration on C2 with ρ = 0.9 using `bc` only, val episodes (`scripts/m6_sigma_sweep.sh`, `scripts/check_shortcut.py`) | Smallest σ ∈ {30, 40, 50} with val `reversed` ≥ 20 points below val `id` (G4); frozen in `configs/env/default.yaml` |

**Stage 2: main experiment** (`scripts/stage2.sh`)

| Step | Contents | Done when |
|---|---|---|
| λ | On C2 ρ = 0.9, val `balanced`, seeds 0–2: λ_inv ∈ {0.1, 1, 10} for `inv` and `inv_all`; λ_resp ∈ {0.1, 1, 10} for `scs` at `inv`'s λ_inv. Highest mean success, ties (within 1 point) broken by median error (`scripts/check_lambda.py`) | λ frozen in `configs/method/*.yaml` for C1 and C2 |
| Main | C1, C2 ρ = 0.7, C2 ρ = 0.9 × all five methods × 5 seeds, test and val; `bc` with `oracle_mu` and `no_probe` on C2 ρ = 0.9 | Tables per condition; headline: `reversed` success and PRE at ρ = 0.9, `scs` vs. `inv` |
| Checks | `scripts/check_stage2.py`: `oracle_mu` ≥ 90% on `reversed`; `no_probe` clearly below `bc` on `reversed` (paired CI < 0); C1 `balanced` ≥ 80% for every method except `inv_all` (reported, but exempt: losing friction sensitivity is its expected failure) | All pass, otherwise stop and report |

**Stage 3: extra analysis and results**

| Step | Contents |
|---|---|
| `pair_frac` | {0.05, 0.10, 0.25} on C2 ρ = 0.9 for `bc_cf`, `inv`, `scs` × 5 seeds |
| Control | `bc_cf_pairw` (physics pairs upweighted to `scs`'s gradient share) at the default `pair_frac` |
| Outputs | Success by split and method per condition; PRE and NIE bar charts; success vs. `pair_frac`; `RESULTS.md` |

### Example commands

```bash
pip install -e ".[dev]"
pytest -q

python scripts/check_env.py                            # G1–G3 + debug GIFs
python scripts/generate_data.py condition=c0 seed=0

python -m scs.train    condition=c0 method=bc seed=0
python -m scs.evaluate run=outputs/runs/c0/bc/seed0

bash scripts/run_condition.sh c0                       # all methods × 5 seeds
python scripts/check_shortcut.py                       # G4 (C2, rho=0.9, bc)
bash scripts/run_condition.sh c1
bash scripts/run_condition.sh c2_rho07
bash scripts/run_condition.sh c2_rho09

python scripts/aggregate_results.py
python scripts/plot_results.py
```

---

## 11. Later extensions (not in the first build)

- **Image observations:** 96×96 RGB render (disk color, goal marker, pusher) plus `probe_context` as a
  vector, with a small CNN encoder in place of the first MLP. The rest of the pipeline is unchanged.
- **Push-T color check on real demos:** recolor the T in `lerobot/pusht` frames (the actions stay valid) and
  compare `bc`, `bc_cf` and `inv` on a color shortcut. This is supporting evidence only, not a baseline for
  C1/C2.
- **A second physics factor:** disk mass, or an offset center of mass (`block_cog`).
- **Moving to ManiSkill3:** the same `FactorSpec`, pair builders, losses and metrics should carry over. Only
  `envs/` and `experts/` need replacing.

---

## 12. Running

Python 3.11 with `pip install -e ".[dev]"`; the versions used for the reported results are in
`requirements.lock`. All experiments ran on one A100 80GB; see `README.md` for the commands.

Configs: one YAML per group under `configs/` (`env`, `expert`, `data`, `condition`, `method`, `train`).
`configs/data/default.yaml` holds the dataset sizes and pairing parameters shared by all conditions.
Method YAMLs hold only the tunable `lambda_*` weights; the structural flags of each method live in
`scs.methods.registry`. `release_gap` lives in `configs/env/default.yaml`, because the environment's
`in_contact` test uses it.

---

## Changelog

**Rev 2** (answers to the pre-M1 review):

1. Start distance is now 150–190 px, so the disk and pusher fit inside the walls (Section 2.1).
2. The release target is `contact − retreat_dist·u`, a fixed point behind the disk, not `pusher − retreat_dist·u` (Section 3).
3. Added geometric `in_contact` and a latched `released` flag to the state. `released` is also in the observation, which is now 54-d. Termination and the expert both use it. Shape elasticity is 0 (Sections 2.1–2.3, 3).
4. Action chunks past the end of an episode are padded by repeating the last action, with a `chunk_mask` (Section 2.4).
5. Physics pairs are built by relabeling **both** trajectories, so every anchor contributes release-zone states. Kept fractions are logged separately for each friction (Section 5.2).
6. Probe noise is now mainly a per-episode gain (`sigma_gain`) plus small per-reading noise. Both sides of a pair share the same noise draws (Sections 2.3, 5.2).
7. Normalization gives features with std < 1e-6 std = 1. `max_steps` counts control steps only. G2(b) is measured on the first action (Sections 5.3, 2.2, 9).
8. Expected results revised: the main comparison is `scs` vs. `inv`, and there is an optional `bc_cf_pairw` control (Section 7.4).

**Rev 3** (answers to the M1 review):

1. The expert's release target is `retreat_point`: `retreat_dist` beyond contact on the pusher's side of the disk. `contact − retreat_dist·u` flipped when the disk passed the goal (Section 3).
2. `in_contact` is direction-independent: `‖pusher − disk‖ < r_disk + r_pusher + release_gap` (Section 2.1).
3. The probe coast zeroes the pusher's velocity (Section 2.1).
4. Truncated episodes count as failures; the truncation rate is its own metric (Sections 2.1, 7.2, 7.3).
5. Probe slide numbers are the measured 23.3 vs. 2.86 px; the wall clearance is 18 px (Section 2.1).
6. Expert, from the M2 run of G1 (Section 3): the PUSH target is speed-limited (at most `lead` from the
   pusher; cruise speed capped by `max_release_dist`), and the release test uses `w = unit(disk − pusher)`.
   Before these, G1 failed: +48 px overshoot at `mu_low` (overspeed approach) and 278 px error at
   `mu_xhigh` (re-push after `u` flipped). After: 100% success at every level, median error 2.2–3.2 px.

**Rev 4** (answers to the M2 review; M3):

1. Probe noise is per reading: `probe_obs = probe_true + ε`, `ε ~ N(0, sigma_read²)`. `sigma_gain = 0` by
   default, because an MLP can undo a per-episode gain from the trace shape. `sigma_read` is the
   difficulty knob, default 50 px (85% Bayes accuracy), tuned once in G4 (Sections 2.3, 6.4, 9).
2. G3 adds a 2×256 MLP next to logistic regression; it passes only if the MLP is within 2 points of
   logistic regression (Section 9).
3. Each episode's noise draws are stored in `episodes.npz`; pairs and twins reuse the anchor's draws.
   Relabeling restores the full environment state (Section 5.2).
4. Chunk deltas are relative to the current pusher position (Section 2.4). Storage lists the stored
   fields (Section 5.3).
5. M3 measurements (C1, seed 0, 100 anchors): physics pairs kept 2.0% of relabeled steps from `mu_low`
   trajectories (100 / 5073, one release step per trajectory), 42.4% from `mu_high` (1510 / 3565),
   18.6% overall; `‖Δa*‖` = 64 px on every kept pair (retreat vs. push target). Effective color–friction
   correlation, `P(color | mu)`, base samples → final pool: C1 0.53 → 0.52, ρ = 0.7: 0.68 → 0.62,
   ρ = 0.9: 0.89 → 0.75 (φ 0.77 → 0.48).

**Rev 5** (M4):

1. `color_rgb` is scaled by a fixed 0.5 ± 0.5 instead of training statistics (Section 5.3). With
   training stats, the unseen blue normalized to +29 std and `bc` got 22.5% on `unseen_color`.
2. Training defaults are lr 1e-3 and 100k steps (Section 6.3). With lr 3e-4 / 30k, `bc` on C0 got
   78.5% `id`: its release came on the right control step but too weakly, or a step late (one step
   late overshoots 5–15 px). lr 1e-3 / 100k gives 100% `id` and `unseen_color` on seeds 0–2.
3. Ideal-policy reference (`scripts/bayes_reference.py`, `scs.reference`): the best possible
   friction-classification accuracy for probe-only and probe + color classifiers on every split,
   included as reference rows by `scripts/aggregate_results.py`. At σ = 50, ρ = 0.9: probe-only
   85.0%; probe + color 93.3% `id`, 73.6% `balanced`, 53.9% `reversed`. `sigma_read` is chosen at
   M6 from {30, 40, 50} with this table in view; the in-distribution "within 3 points" claim
   depends on that choice.
4. Evaluation: every split uses the same 200 fixed initial-state seeds; splits differ only in
   factors. NIE and PRE use the first action (px) on held-out pairs built from the split's expert
   episodes; for `unseen_color` the nuisance twin is the first training color.

**Rev 6** (M4 review; M5):

1. Validation split: `val` evaluation episodes with the same split types as test, but initial-state
   seeds and factor draws from separate streams (`scs.data.splits`, `phase="val"`). Results go to
   `outputs/results_val.jsonl`. All tuning from M5 on (λ_inv, λ_resp, `sigma_read` at M6) uses `val`
   only. The lr/steps choice in rev 5 was made on C0 test splits, as a one-time pipeline
   calibration; lr and steps are frozen from now on.
2. Stability: a 1k-step linear warmup and global gradient-norm clipping at 1.0, identical for every
   method. The pre-clip gradient norm is logged.
3. `scripts/run_condition.sh` runs methods × seeds in parallel on the GPU, with test and val
   evaluation; `scripts/check_g5.py` reports G5.

**Rev 7** (M6; regrouped milestones):

1. Milestones are grouped into Stage 1 (M0–M6, done), Stage 2 (λ choice, C1 and C2 main runs,
   controls) and Stage 3 (`pair_frac` sweep, `bc_cf_pairw`, final outputs) (Section 10).
2. M6 chose `sigma_read = 30` px by a rule fixed in advance: the smallest σ ∈ {30, 40, 50} at which
   `bc`'s val `reversed` success on C2 ρ = 0.9 is ≥ 20 points below val `id` (seeds 0–2). Val
   success, id / reversed: σ = 30: 93.5 / 69.2%; σ = 40: 88.3 / 49.3%; σ = 50: 81.8 / 32.5%. Table
   in `outputs/m6/g4_val.md`.
3. G3 at σ = 30: logistic regression 95.6%, MLP 95.6% (Bayes 95.8%). The no-leak part passes; the
   80–95% band for logistic regression is exceeded by 0.6 points. That band existed to make sure a
   color shortcut is worth taking; G4 now measures this directly, so G4 supersedes the upper bound.
4. The C0 datasets and M5 results were made at σ = 50. C0 has a fixed friction, so its conclusions
   (color invariance) don't depend on the probe noise; they are not rerun.

Repo-side decisions accepted as made in M0:
- The repo name stays `imitation_learning`.
- `configs/data/default.yaml` is kept.
- Method YAMLs hold only λ values; the fixed flags live in `registry.py`.
- `pytest` and `ruff` are in the dev extra.
