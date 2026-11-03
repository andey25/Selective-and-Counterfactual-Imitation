# G5 (C0 sanity), test episodes

## id

| method | seeds | success % | median final err px | NIE px |
|---|---|---|---|---|
| bc | 5 | 100.0 ± 0.0 | 2.41 ± 0.54 | 0.33 ± 0.03 |
| bc_cf | 5 | 100.0 ± 0.0 | 2.19 ± 0.13 | 0.08 ± 0.01 |
| inv | 5 | 100.0 ± 0.0 | 2.71 ± 0.24 | 0.00 ± 0.00 |

final_err: bc_cf and inv CIs do not overlap

Paired NIE difference, inv − baseline (same seed), mean ± 95% CI:

- vs. bc: -0.33 ± 0.03 px (inv/bc = 0.00×; lower; inv lower on 5/5 seeds)
- vs. bc_cf: -0.08 ± 0.01 px (inv/bc_cf = 0.00×; lower; inv lower on 5/5 seeds)

## unseen_color

| method | seeds | success % | median final err px | NIE px |
|---|---|---|---|---|
| bc | 5 | 100.0 ± 0.0 | 3.31 ± 0.74 | 5.11 ± 0.48 |
| bc_cf | 5 | 100.0 ± 0.0 | 3.69 ± 0.78 | 5.08 ± 0.38 |
| inv | 5 | 99.5 ± 0.6 | 3.59 ± 1.01 | 4.51 ± 0.27 |

Paired NIE difference, inv − baseline (same seed), mean ± 95% CI:

- vs. bc: -0.60 ± 0.33 px (inv/bc = 0.89×; lower; inv lower on 5/5 seeds)
- vs. bc_cf: -0.57 ± 0.37 px (inv/bc_cf = 0.89×; lower; inv lower on 5/5 seeds)

G5 FAIL: success and median error overlap within 95% CI for all method pairs on id, unseen_color.
