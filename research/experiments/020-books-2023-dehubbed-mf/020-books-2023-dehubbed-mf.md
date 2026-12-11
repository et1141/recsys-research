---
status: done
---

# 020 — De-hubbed Graph (`abtt3+csls`), IDF Edge Weighting, and Degree-Weighted Penalty (`λ / deg(u)`) on Books 2023 MF

TL;DR: On `books-2023-rich5-l2o-v1`, does removing 10× power-user hubness (`abtt3+csls`,
which boosted `qwen3_06b` co-interaction Jaccard by +80% to 43× random and cut `zero_in`
from 47.5% to 0%), downweighting high-degree neighbours (`idf_similarity`: `w_{u,v} ∝ sim(u,v) / log(1 + deg(v))`),
and/or weighting the MSE penalty inversely by anchor degree (`λ_u = λ / deg(u)`)
finally enable `mf` with text profiles to beat both the baseline and matched `+shuffle` controls?

## Why

- In [019](../019-books-2023-5core-mf/019-books-2023-5core-mf.md), `qwen3_06b/raw` did not
  beat `+shuffle` on Stage-1 VALID (`0.02923` vs `0.02956`, baseline `0.02892`).
- Zero-training graph audit (`hubness_audit.json`) showed severe hubness in `qwen3_06b/raw`
  (`top1%hub = 24.33%`, `max_in = 1,287`, `zero_in = 47.5%`, `mean_nbr_deg = 69.0` vs dataset
  mean `13.7`). Applying All-but-the-Top (`abtt3`) + `CSLS` cut `top1%hub` 10× to `2.48%`,
  `zero_in` to `0.0%`, `mean_nbr_deg` to `17.1`, and jumped co-interaction Jaccard +80%
  (`0.00837 → 0.01508`).
- This bounded test (150 Stage-1 + 27 Stage-2 runs) isolates whether de-hubbing (`abtt3+csls`),
  BM25/TF-IDF-style neighbour-degree edge downweighting (`idf_similarity`), and anchor-degree
  penalty scaling (`λ / deg(u)`) rescue the MSE neighbour penalty on MF.

## Compared variants (`books-2023-rich5-l2o-v1`, `emb=64`, `lr=1e-3`, `l2 ∈ {1e-4, 1e-3}`)

1. `mf` (baseline, `λ = 0`)
2. `mf+qwen3_06b` (`raw`, uniform `λ ∈ {1e-3, 3e-3, 1e-2}`) + `mf+qwen3_06b+shuffle`
3. `mf+qwen3_06b-abtt3-csls` (`abtt3+csls`, uniform `λ ∈ {1e-3, 3e-3, 1e-2}`) + `+shuffle`
4. `mf+qwen3_06b-abtt3-csls-idf` (`abtt3+csls` + `idf_similarity` `sim(u,v) / log(1 + deg(v))`, uniform `λ ∈ {1e-3, 3e-3, 1e-2}`) + `+shuffle`
5. `mf-invdeg+qwen3_06b-abtt3-csls` (`abtt3+csls`, `λ_u = λ / deg(u)`, `λ ∈ {3e-3, 1e-2, 3e-2}`) + `+shuffle`

## Done when

- All 150 Stage-1 and 27 Stage-2 runs are `done = true` in W&B (group `020-books-2023-dehubbed-mf`).
- Paired per-user TEST analysis (`N = 14,562`) answers whether `abtt3+csls`, `idf_similarity`,
  and/or `inv_degree` deliver real semantic gain over matched `+shuffle` controls.

## Result

See [report](report.md). On Amazon Books 2023 rich 5-core (`books-2023-rich5-l2o-v1`,
14,562 users, 150/150 Stage-1 + 27/27 Stage-2 runs), de-hubbing (`abtt3+csls`) unlocks a
statistically significant semantic gain over matched `+shuffle` controls on TEST NDCG@10
(**+4.91%**, `p = 3.79e-4`; `abtt3+csls-idf` **+3.18%**, `p = 2.98e-2`; strongest in
`len <= 5` at `p = 1.07e-3`), reversing raw cosine's loss (`−1.39%`, `p = 0.322`). However,
no variant significantly beats unpenalized `mf` on primary TEST NDCG@10 (`p ≥ 0.692`).
Both degree-weighted arms (`-idf` and `inv_degree`) numerically beat both `mf` and
`+shuffle`, with `mf-invdeg+qwen3_06b-abtt3-csls` leading overall (`0.02394` NDCG@10,
`+3.08%` NDCG@20, `+4.96%` Recall@20 vs `mf`).
