## c2_rho09

| method | input | pair_frac | split | seeds | success % | final err px | signed err px | truncated % | NIE px | PRE |
|---|---|---|---|---|---|---|---|---|---|---|
| bc_cf | full | 0.1 | id | 5 | 89.3 ± 2.2 | 3.54 ± 0.54 | 1.46 ± 0.43 | 0.0 ± 0.0 | 1.92 ± 0.58 | 0.43 ± 0.08 |
| bc_cf | full | 0.1 | unseen_color | 5 | 53.3 ± 7.3 | 11.18 ± 2.68 | 7.31 ± 2.09 | 1.5 ± 3.5 | 5.13 ± 0.54 | 0.50 ± 0.06 |
| bc_cf | full | 0.1 | balanced | 5 | 85.3 ± 3.5 | 3.88 ± 0.65 | 1.42 ± 0.59 | 0.0 ± 0.0 | 1.78 ± 0.51 | 0.42 ± 0.08 |
| bc_cf | full | 0.1 | reversed | 5 | 78.9 ± 5.1 | 4.57 ± 1.03 | 1.36 ± 0.54 | 0.0 ± 0.0 | 1.94 ± 0.64 | 0.44 ± 0.08 |
| bc_cf | full | 0.1 | interp | 5 | 8.5 ± 3.8 | 24.82 ± 1.07 | 18.10 ± 1.69 | 0.0 ± 0.0 | 5.16 ± 1.21 | – |
| bc_cf | full | 0.1 | extrap | 5 | 48.6 ± 1.1 | 28.39 ± 7.72 | 1.18 ± 1.26 | 0.1 ± 0.3 | 1.12 ± 0.35 | – |
| inv | full | 0.1 | id | 5 | 91.3 ± 2.4 | 3.44 ± 0.63 | 1.17 ± 0.79 | 1.2 ± 1.2 | 0.00 ± 0.00 | 0.50 ± 0.06 |
| inv | full | 0.1 | unseen_color | 5 | 78.8 ± 8.1 | 6.97 ± 1.13 | 2.40 ± 2.05 | 0.6 ± 0.7 | 3.36 ± 0.44 | 0.49 ± 0.08 |
| inv | full | 0.1 | balanced | 5 | 90.8 ± 1.7 | 3.60 ± 0.72 | 1.15 ± 0.93 | 1.3 ± 1.4 | 0.00 ± 0.00 | 0.50 ± 0.06 |
| inv | full | 0.1 | reversed | 5 | 91.2 ± 2.0 | 3.57 ± 0.47 | 1.02 ± 0.48 | 0.9 ± 1.0 | 0.00 ± 0.00 | 0.50 ± 0.06 |
| inv | full | 0.1 | interp | 5 | 6.7 ± 4.3 | 22.74 ± 1.37 | 19.64 ± 0.35 | 0.0 ± 0.0 | 0.00 ± 0.00 | – |
| inv | full | 0.1 | extrap | 5 | 49.9 ± 2.2 | 8.45 ± 2.27 | 4.60 ± 1.58 | 1.8 ± 2.0 | 0.00 ± 0.00 | – |
| scs | full | 0.1 | id | 5 | 88.5 ± 3.1 | 3.67 ± 0.32 | 1.08 ± 0.45 | 1.5 ± 2.1 | 0.00 ± 0.00 | 0.22 ± 0.02 |
| scs | full | 0.1 | unseen_color | 5 | 78.2 ± 5.7 | 6.58 ± 0.79 | 1.84 ± 0.71 | 0.4 ± 1.1 | 3.48 ± 0.27 | 0.33 ± 0.04 |
| scs | full | 0.1 | balanced | 5 | 89.3 ± 1.6 | 3.77 ± 0.31 | 1.07 ± 0.48 | 1.1 ± 1.3 | 0.00 ± 0.00 | 0.22 ± 0.02 |
| scs | full | 0.1 | reversed | 5 | 89.4 ± 3.0 | 3.75 ± 0.37 | 0.95 ± 0.54 | 1.5 ± 1.9 | 0.00 ± 0.00 | 0.22 ± 0.02 |
| scs | full | 0.1 | interp | 5 | 9.2 ± 3.5 | 23.10 ± 0.83 | 18.68 ± 0.92 | 0.0 ± 0.0 | 0.00 ± 0.00 | – |
| scs | full | 0.1 | extrap | 5 | 48.8 ± 2.1 | 11.92 ± 3.30 | 3.91 ± 2.14 | 1.9 ± 1.6 | 0.00 ± 0.00 | – |

Ideal-policy reference (friction-classification accuracy at sigma_read = 30; a bound on reading friction, not a success rate):

| reference | split | accuracy % |
|---|---|---|
| ideal_probe_only | id | 95.8 |
| ideal_probe_color | id | 97.8 |
| ideal_probe_only | balanced | 95.8 |
| ideal_probe_color | balanced | 92.7 |
| ideal_probe_only | reversed | 95.8 |
| ideal_probe_color | reversed | 87.5 |
