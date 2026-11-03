# Archived: Stage 2 `scs` results with the summed `L_resp`

Until commit 61a992f, `resp_loss` summed the squared response error over the chunk (8 steps x 2
dims) instead of the per-element mean used by `bc_loss`, so `L_resp` started at about 70x `L_bc`
and every tested lambda_resp was effectively 16x larger. These are the `scs` runs made with it:
`runs/<condition>/scs/seed<k>` (lambda_inv 10, lambda_resp 0.1), the lambda_resp grid in `lambda/`,
their rows from `results{,_val}.jsonl`, and the Stage 2 tables and checks as reported then.
