# Loss-weight choice (C2 rho = 0.9, val balanced split)

Rule: highest mean success; within 1 point(s) of the best counts as a tie, broken by the lowest median final error. `scs` uses `inv`'s lambda_inv.

| method | lambda_inv | lambda_resp | seeds | success % | median final err px | PRE | NIE px | chosen |
|---|---|---|---|---|---|---|---|---|
| inv | 0.1 | 0 | 3.0 | 85.8 ± 6.1 | 4.28 ± 0.20 | 0.208 | 0.00 |  |
| inv | 1 | 0 | 3.0 | 85.8 ± 3.1 | 4.63 ± 1.10 | 0.193 | 0.00 |  |
| inv | 10 | 0 | 3.0 | 93.2 ± 1.4 | 3.78 ± 0.16 | 0.213 | 0.00 | **yes** |
| inv_all | 0.1 | 0 | 3.0 | 74.0 ± 25.8 | 7.03 ± 6.23 | 0.235 | 0.05 | **yes** |
| inv_all | 1 | 0 | 3.0 | 47.0 ± 20.0 | 17.85 ± 13.49 | 0.752 | 0.03 |  |
| inv_all | 10 | 0 | 3.0 | 52.2 ± 4.7 | 13.64 ± 1.38 | 1.000 | 0.00 |  |
| scs | 10 | 0.1 | 3.0 | 72.3 ± 4.7 | 6.12 ± 1.23 | 0.204 | 0.00 | **yes** |
| scs | 10 | 1 | 3.0 | 64.5 ± 15.3 | 7.93 ± 1.53 | 0.230 | 0.00 |  |
| scs | 10 | 10 | 3.0 | 51.5 ± 25.8 | 15.32 ± 13.77 | 0.256 | 0.00 |  |
