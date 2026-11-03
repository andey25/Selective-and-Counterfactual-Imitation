# Out-of-range friction (test episodes), mean ± 95% CI over seeds

Training uses mu_low (0.06) and mu_high (0.50) only. interp = mu_mid (0.17); extrap = mu_xlow (0.04) and mu_xhigh (0.80). Signed error > 0 = overshoot.

## c2_rho09

| method | seeds | interp mu_mid success % | interp mu_mid signed px | extrap mu_xlow success % | extrap mu_xlow signed px | extrap mu_xhigh success % | extrap mu_xhigh signed px |
|---|---|---|---|---|---|---|---|
| bc | 5 | 6.6 ± 4.0 | 17.6 ± 1.3 | 0.4 ± 0.7 | 52.7 ± 1.7 | 84.7 ± 7.5 | -2.5 ± 0.5 |
| bc_cf | 5 | 16.9 ± 11.2 | 16.1 ± 2.4 | 1.3 ± 1.7 | 47.5 ± 3.5 | 92.3 ± 2.3 | -2.9 ± 0.4 |
| inv | 5 | 10.2 ± 2.1 | 18.0 ± 1.6 | 2.3 ± 2.2 | 46.6 ± 3.0 | 92.6 ± 4.2 | -1.8 ± 0.4 |
| scs | 5 | 10.6 ± 2.3 | 18.1 ± 0.9 | 2.3 ± 1.7 | 47.1 ± 1.2 | 94.3 ± 5.0 | -2.0 ± 0.3 |
| inv_all | 5 | 30.9 ± 8.2 | 1.4 ± 3.1 | 2.1 ± 2.6 | 52.6 ± 3.7 | 90.2 ± 5.2 | -4.2 ± 0.6 |
| bc_cf_pairw | 5 | 15.1 ± 12.1 | 15.4 ± 4.1 | 1.3 ± 2.4 | 48.4 ± 2.9 | 91.1 ± 3.4 | -2.9 ± 0.4 |
| inv_pairw | 5 | 10.6 ± 2.2 | 18.1 ± 1.3 | 2.6 ± 1.5 | 48.8 ± 3.6 | 91.1 ± 4.9 | -1.9 ± 0.3 |
| bc_oracle_mu | 5 | 0.4 ± 0.5 | -38.3 ± 4.2 | 0.0 ± 0.0 | 46.0 ± 2.8 | 21.3 ± 43.3 | 7.2 ± 8.7 |
| bc_no_probe | 5 | 2.1 ± 1.2 | -28.6 ± 13.0 | 1.9 ± 2.5 | 84.4 ± 27.4 | 47.0 ± 1.9 | -47.0 ± 16.4 |

## c2_rho07

| method | seeds | interp mu_mid success % | interp mu_mid signed px | extrap mu_xlow success % | extrap mu_xlow signed px | extrap mu_xhigh success % | extrap mu_xhigh signed px |
|---|---|---|---|---|---|---|---|
| bc | 5 | 10.0 ± 7.8 | 18.8 ± 0.9 | 0.4 ± 0.7 | 50.3 ± 2.4 | 90.2 ± 2.9 | -2.2 ± 0.6 |
| bc_cf | 5 | 18.1 ± 16.2 | 16.2 ± 4.0 | 2.3 ± 1.1 | 48.7 ± 3.0 | 92.3 ± 3.5 | -3.0 ± 0.5 |
| inv | 5 | 10.1 ± 2.9 | 18.4 ± 1.3 | 1.5 ± 1.5 | 48.5 ± 3.5 | 93.2 ± 3.1 | -1.9 ± 0.2 |
| scs | 5 | 11.6 ± 1.2 | 17.9 ± 1.3 | 2.8 ± 2.9 | 47.1 ± 3.7 | 92.8 ± 3.8 | -1.8 ± 0.3 |
| inv_all | 5 | 32.6 ± 11.8 | 2.6 ± 0.4 | 1.3 ± 1.7 | 53.0 ± 2.3 | 91.5 ± 1.9 | -4.1 ± 0.5 |

## c1

| method | seeds | interp mu_mid success % | interp mu_mid signed px | extrap mu_xlow success % | extrap mu_xlow signed px | extrap mu_xhigh success % | extrap mu_xhigh signed px |
|---|---|---|---|---|---|---|---|
| bc | 5 | 11.7 ± 6.5 | 17.4 ± 2.1 | 0.9 ± 1.7 | 49.4 ± 2.3 | 90.6 ± 1.4 | -2.4 ± 0.4 |
| bc_cf | 5 | 25.8 ± 7.1 | 16.4 ± 1.4 | 0.9 ± 1.1 | 47.6 ± 3.9 | 91.5 ± 2.5 | -2.9 ± 0.3 |
| inv | 5 | 9.7 ± 5.0 | 18.0 ± 1.5 | 2.3 ± 2.5 | 48.9 ± 1.2 | 92.5 ± 4.1 | -1.9 ± 0.4 |
| scs | 5 | 11.3 ± 4.9 | 18.3 ± 2.1 | 1.5 ± 1.2 | 47.5 ± 3.3 | 92.8 ± 5.0 | -1.8 ± 0.3 |
| inv_all | 5 | 31.0 ± 3.0 | 2.3 ± 4.4 | 1.3 ± 2.2 | 54.0 ± 1.8 | 91.1 ± 2.7 | -4.4 ± 0.7 |

