# Stage 2 checks (test episodes)

1. oracle_mu reversed success 99.5 ± 0.4% over 5 seeds (need ≥ 90%): PASS
2. no_probe reversed 15.3 ± 2.9% vs. bc 66.8 ± 7.6%; paired no_probe − bc -51.5 ± 5.8 pts over 5 seeds (need CI < 0): PASS
3. C1 balanced success ≥ 80% for every method (inv_all exempt):
   - bc: 86.1 ± 1.2% over 5 seeds, PRE 0.415 ± 0.087: PASS
   - bc_cf: 86.3 ± 3.6% over 5 seeds, PRE 0.190 ± 0.005: PASS
   - inv: 86.9 ± 4.5% over 5 seeds, PRE 0.212 ± 0.013: PASS
   - scs: 73.7 ± 4.4% over 5 seeds, PRE 0.197 ± 0.014: FAIL
   - inv_all: 73.0 ± 8.1% over 5 seeds, PRE 0.232 ± 0.014: below 80% (exempt: expected failure mode)

## Headline: C2 rho = 0.9 (mean ± 95% CI over seeds)

| method | reversed success % | reversed PRE | balanced success % | id success % |
|---|---|---|---|---|
| bc | 66.8 ± 7.6 | 0.519 ± 0.044 | 81.9 ± 4.3 | 91.4 ± 1.8 |
| bc_cf | 82.6 ± 3.6 | 0.205 ± 0.007 | 86.3 ± 3.0 | 87.5 ± 2.5 |
| inv | 89.6 ± 1.7 | 0.215 ± 0.018 | 88.6 ± 2.3 | 89.2 ± 1.9 |
| scs | 73.5 ± 7.1 | 0.196 ± 0.012 | 73.0 ± 6.2 | 73.4 ± 7.4 |
| inv_all | 73.8 ± 9.8 | 0.233 ± 0.011 | 75.0 ± 9.4 | 75.1 ± 10.2 |

Paired scs − inv on reversed: success -16.1 ± 8.6 pts (scs higher on 0/5 seeds), PRE -0.019 ± 0.026 (scs lower on 3/5 seeds).
In-distribution cost: scs id 73.4 ± 7.4% vs. best other (bc) 91.4 ± 1.8%: +18.0 pts (more than 3 points).

## C1 (balanced = in distribution): does blanket invariance hurt?

| method | balanced success % | balanced PRE |
|---|---|---|
| bc | 86.1 ± 1.2 | 0.415 ± 0.087 |
| bc_cf | 86.3 ± 3.6 | 0.190 ± 0.005 |
| inv | 86.9 ± 4.5 | 0.212 ± 0.013 |
| scs | 73.7 ± 4.4 | 0.197 ± 0.014 |
| inv_all | 73.0 ± 8.1 | 0.232 ± 0.014 |

Stage 2 checks: FAIL
