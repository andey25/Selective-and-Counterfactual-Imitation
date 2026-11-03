# Stage 2 checks (test episodes)

1. oracle_mu reversed success 99.5 ± 0.4% over 5 seeds (need ≥ 90%): PASS
2. no_probe reversed 15.3 ± 2.9% vs. bc 66.8 ± 7.6%; paired no_probe − bc -51.5 ± 5.8 pts over 5 seeds (need CI < 0): PASS
3. C1 balanced success ≥ 80% for every method (inv_all exempt):
   - bc: 86.1 ± 1.2% over 5 seeds, PRE 0.415 ± 0.087: PASS
   - bc_cf: 86.3 ± 3.6% over 5 seeds, PRE 0.190 ± 0.005: PASS
   - inv: 86.9 ± 4.5% over 5 seeds, PRE 0.212 ± 0.013: PASS
   - scs: 87.8 ± 5.7% over 5 seeds, PRE 0.214 ± 0.020: PASS
   - inv_all: 81.5 ± 4.0% over 5 seeds, PRE 0.226 ± 0.011: PASS

## Headline: C2 rho = 0.9 (mean ± 95% CI over seeds)

| method | reversed success % | reversed PRE | balanced success % | id success % |
|---|---|---|---|---|
| bc | 66.8 ± 7.6 | 0.519 ± 0.044 | 81.9 ± 4.3 | 91.4 ± 1.8 |
| bc_cf | 82.6 ± 3.6 | 0.205 ± 0.007 | 86.3 ± 3.0 | 87.5 ± 2.5 |
| inv | 89.6 ± 1.7 | 0.215 ± 0.018 | 88.6 ± 2.3 | 89.2 ± 1.9 |
| scs | 89.1 ± 3.1 | 0.215 ± 0.015 | 88.4 ± 3.9 | 88.3 ± 3.1 |
| inv_all | 83.3 ± 4.1 | 0.224 ± 0.008 | 85.2 ± 3.9 | 85.9 ± 4.4 |

Paired scs − inv on reversed: success -0.5 ± 2.2 pts (scs higher on 1/5 seeds), PRE -0.000 ± 0.007 (scs lower on 2/5 seeds).
In-distribution cost: scs id 88.3 ± 3.1% vs. best other (bc) 91.4 ± 1.8%: +3.1 pts (more than 3 points).

## C1 (balanced = in distribution): does blanket invariance hurt?

| method | balanced success % | balanced PRE |
|---|---|---|
| bc | 86.1 ± 1.2 | 0.415 ± 0.087 |
| bc_cf | 86.3 ± 3.6 | 0.190 ± 0.005 |
| inv | 86.9 ± 4.5 | 0.212 ± 0.013 |
| scs | 87.8 ± 5.7 | 0.214 ± 0.020 |
| inv_all | 81.5 ± 4.0 | 0.226 ± 0.011 |

Stage 2 checks: PASS
