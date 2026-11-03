# G5 (C0 sanity), val episodes

## id

| method | seeds | success % | median final err px | NIE px |
|---|---|---|---|---|
| bc | 5 | 100.0 ± 0.0 | 2.44 ± 0.70 | 0.33 ± 0.02 |
| bc_cf | 5 | 100.0 ± 0.0 | 2.30 ± 0.25 | 0.09 ± 0.01 |
| inv | 5 | 100.0 ± 0.0 | 2.83 ± 0.27 | 0.00 ± 0.00 |

final_err: bc_cf and inv CIs do not overlap

Paired NIE difference, inv − baseline (same seed), mean ± 95% CI:

- vs. bc: -0.33 ± 0.02 px (inv/bc = 0.00×; lower; inv lower on 5/5 seeds)
- vs. bc_cf: -0.09 ± 0.01 px (inv/bc_cf = 0.00×; lower; inv lower on 5/5 seeds)

## unseen_color

| method | seeds | success % | median final err px | NIE px |
|---|---|---|---|---|
| bc | 5 | 99.9 ± 0.3 | 3.38 ± 1.01 | 5.10 ± 0.46 |
| bc_cf | 5 | 100.0 ± 0.0 | 3.68 ± 0.92 | 5.05 ± 0.40 |
| inv | 5 | 99.9 ± 0.3 | 3.62 ± 0.86 | 4.50 ± 0.25 |

Paired NIE difference, inv − baseline (same seed), mean ± 95% CI:

- vs. bc: -0.60 ± 0.33 px (inv/bc = 0.88×; lower; inv lower on 5/5 seeds)
- vs. bc_cf: -0.55 ± 0.40 px (inv/bc_cf = 0.89×; lower; inv lower on 5/5 seeds)

G5 FAIL: success and median error overlap within 95% CI for all method pairs on id, unseen_color.
