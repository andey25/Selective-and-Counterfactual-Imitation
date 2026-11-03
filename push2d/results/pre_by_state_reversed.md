# PRE by state type (C2 rho = 0.9, test, split `reversed`)

3211 held-out pairs from 200 episodes. Pair share and ||Δa*|| share:

| type | pairs % | share of Σ‖Δa*‖ % | mean ‖Δa*‖ px |
|---|---|---|---|
| shared | 7.1 | 7.1 | 64.0 |
| high_between | 92.9 | 92.9 | 64.0 |
| high_after | 0.0 | 0.0 | nan |
| low_after | 0.0 | 0.0 | nan |

PRE contribution by type (adds up to the total PRE), mean over seeds; within-type PRE in parentheses:

| run | seeds | total PRE | shared | high_between | high_after | low_after |
|---|---|---|---|---|---|---|
| bc | 5 | 0.519 | 0.034 (0.48) | 0.485 (0.52) | 0.000 (nan) | 0.000 (nan) |
| inv | 5 | 0.215 | 0.022 (0.31) | 0.193 (0.21) | 0.000 (nan) | 0.000 (nan) |
| scs | 5 | 0.215 | 0.022 (0.32) | 0.192 (0.21) | 0.000 (nan) | 0.000 (nan) |
| inv (no physics twins) | 5 | 0.499 | 0.023 (0.32) | 0.476 (0.51) | 0.000 (nan) | 0.000 (nan) |
| scs (no physics twins) | 5 | 0.220 | 0.021 (0.29) | 0.199 (0.21) | 0.000 (nan) | 0.000 (nan) |
