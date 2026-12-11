# 020 — Report

TL;DR: On text-rich Amazon Books 2023 5-core (`books-2023-rich5-l2o-v1`, 229,055 rows,
14,562 users), removing extreme power-user hubness from `Qwen3-Embedding-0.6B` user-profile
graphs via All-but-the-Top + CSLS (`abtt3+csls`) cuts top-1% hub share 9.8× (`24.33% → 2.48%`),
boosts co-interaction Jaccard +80% (`0.00837 → 0.01508`, 43× random), and **reverses the
019/014 failure of raw cosine against matched shuffle controls**: on Stage-2 TEST NDCG@10
(`N = 14,562` users, 3 confirm seeds), raw `qwen3_06b` still trails its shuffle control
(`−1.39%`, `p = 0.322`), whereas `abtt3+csls` beats its shuffle by **+4.91%**
(`Δ = +0.00111`, `t = +3.55`, `p = 3.79e-4`) and `abtt3+csls-idf` (neighbour-degree
TF-IDF/BM25 edge weighting `sim(u,v) / log(1 + deg(v))`) beats its shuffle by **+3.18%**
(`Δ = +0.00074`, `t = +2.17`, `p = 2.98e-2`), concentrated in short-history users
(`len <= 5`: `+0.00187`, `p = 1.07e-3`). However, **no variant delivers a statistically
significant gain over unpenalized BPR-MF on primary TEST NDCG@10** (`mf` `0.02383` vs best
`mf-invdeg+qwen3_06b-abtt3-csls` `0.02394`, `+0.49%`, `p = 0.728`). Both degree-weighted
arms (`-idf` and `inv_degree`) are the only variants to numerically beat both `mf` and
`+shuffle` simultaneously, with `inv_degree` (`λ_u = λ / deg(u)`) achieving the strongest
overall profile including `+3.08%` TEST NDCG@20 (`0.03092` vs `0.03000`) and `+4.96%`
TEST Recall@20 (`0.07426` vs `0.07075`). All profile variants selected the lower edge of
their λ grid (`1e-3` uniform; `3e-3` `inv_degree`).

## Context & Dataset (`019 → 020`)

Experiment [014](../014-unified-run-books/report.md) showed that MiniLM text profiles
degraded MF by `−15.0%` on Amazon Books 2018 10-core (`books-2018-l2o-v1`, `λ ≥ 0.01`).
Experiment [019](../019-books-2023-5core-mf/019-books-2023-5core-mf.md) introduced a
newer, sparser, text-rich split — **`books-2023-rich5-l2o-v1`** — built from Amazon
Reviews 2023 `Books.jsonl.gz` (29.48M rows) via a deterministic 20% user sample
(`salt = "books-2023-rich5-019"`), row-level text-richness filtering (`min_words >= 50`
normalized words per review), per-user normalized-text de-duplication, iterative **5-core**
on `(user_id, parent_asin)`, and leave-last-two splitting ([docs/datasets.md](../../../docs/datasets.md)).

| Split | Core | Rows | Users | Items | Density | Rows / user | Mean TRAIN words / user | Valid–test ties |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `instruments-2018-l2o-v1` (013) | 5 | 165,181 | 20,146 | 8,919 | 0.00092 | 8.2 | — | 38.0% |
| `books-2018-l2o-v1` (014) | 10 | 569,550 | 22,859 | 24,443 | 0.00102 | 24.9 | — | 9.4% |
| `books-2023-rich5-l2o-v1` (019 / 020) | 5 | 229,055 | 14,562 | 24,582 | 0.00064 | 15.7 | 3,384 | 0.00% |

In 019, Stage 1 was stopped early by user decision after **572 / 1,488** runs (`0` errors)
because neither `all-MiniLM-L6-v2` nor `Qwen/Qwen3-Embedding-0.6B` beat its matched
`+shuffle` control on Stage-1 VALID NDCG@10 (`emb=64, lr=1e-3`: `mf` `0.02892`,
`mf+minilm` `0.02931` vs `+shuffle` `0.02961`, `mf+qwen3_06b` `0.02923` vs `+shuffle`
`0.02956`). A zero-training audit of the 019 neighbour graphs (`hubness_audit.json`) then
identified severe power-user hubness as the structural bottleneck and motivated bounded
Experiment 020 (150 Stage-1 + 27 Stage-2 runs on `books-2023-rich5-l2o-v1`, reusing the
pinned dataset and cached `qwen3_06b` CUDA embeddings).

## Zero-Training Graph Audit (Hubness & De-hubbing)

Evaluated on Stage-1 TRAIN (`N = 14,562` users, `k = 20`, mean user TRAIN degree `13.74`;
source: `hubness_audit.json`):

| Graph | Co-interaction Jaccard | Any overlap | Valid hit in nbrs | Mean nbr deg | Top-1% hub share | Max in-deg | Zero-in frac | Future leakage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `minilm+shuffle` | 0.00036 | 15.4% | 1.6% | 14.01 | 22.10% | 960 | 36.99% | 59.6% |
| `minilm/raw` | 0.00790 | 83.0% | 27.1% | 63.92 | 22.10% | 960 | 36.99% | 61.8% |
| `minilm/centered` | 0.01111 | 80.4% | 22.1% | 34.73 | 9.21% | 324 | 5.60% | 52.8% |
| `minilm/abtt3` | 0.01199 | 78.8% | 20.3% | 32.57 | 8.69% | 345 | 1.85% | 52.3% |
| `minilm/csls` | 0.01102 | 81.3% | 21.9% | 33.06 | 7.03% | 261 | 2.23% | 53.1% |
| `minilm/centered+csls` | 0.01191 | 75.8% | 17.2% | 18.51 | 2.79% | 77 | 0.01% | 46.3% |
| `minilm/abtt3+csls` | 0.01213 | 74.1% | 15.1% | 16.63 | 2.33% | 67 | 0.01% | 45.7% |
| `qwen3_06b+shuffle` | 0.00035 | 15.2% | 1.7% | 13.74 | 24.33% | 1,287 | 47.49% | 60.5% |
| `qwen3_06b/raw` | 0.00837 | 86.4% | 29.4% | 68.99 | 24.33% | 1,287 | 47.49% | 63.1% |
| `qwen3_06b/centered` | 0.01257 | 83.8% | 24.7% | 35.87 | 10.57% | 404 | 8.34% | 53.8% |
| `qwen3_06b/abtt3` | 0.01433 | 84.8% | 23.9% | 35.64 | 9.99% | 394 | 3.34% | 52.5% |
| `qwen3_06b/csls` | 0.01235 | 85.1% | 25.0% | 37.05 | 8.53% | 310 | 5.70% | 54.7% |
| `qwen3_06b/centered+csls` | 0.01407 | 80.5% | 19.1% | 18.91 | 2.97% | 93 | 0.01% | 46.0% |
| **`qwen3_06b/abtt3+csls`** | **0.01508** | 80.7% | 17.7% | **17.06** | **2.48%** | **65** | **0.01%** | **45.2%** |

Raw cosine graphs suffer extreme hubness: in `qwen3_06b/raw`, the top 1% of users absorb
24.33% of all incoming edges (max in-degree 1,287), 47.49% of users receive zero incoming
edges, and mean neighbour degree is 68.99 (5× the dataset mean of 13.74). Combining
All-but-the-Top (`abtt3`: mean-centering + removing top-3 principal components) with
Cross-Domain Similarity Local Scaling (`csls`) eliminates hub concentration (`top1%` 9.8×
lower, `max in-deg` 19.8× lower, `zero-in` 0.01%) and lifts co-interaction Jaccard by +80%
(`0.00837 → 0.01508`, +24% ahead of `minilm/abtt3+csls` at `0.01213`).

## Method Interventions

All 020 arms train BPR-MF (`ProfileBPR`, `embedding_size = 64`, `learning_rate = 1e-3`,
`l2 ∈ {1e-4, 1e-3}`, `k = 20`) on `books-2023-rich5-l2o-v1` with matched `+shuffle` controls
(exact same de-hubbed graph topology because `abtt3` and `csls` run after profile
permutation inside `neighbours()`):

| Intervention | Graph ranking | Edge weights `w_{u,v}` (normalized) | Penalty scale `λ_u` | `λ` grid |
|---|---|---|---|---|
| `mf` (baseline) | — | — | `0` | `{0}` |
| `qwen3_06b` (`raw`) | Raw cosine `cos(p_u, p_v)` | `cos(p_u, p_v)` | `λ` (uniform) | `{1e-3, 3e-3, 1e-2}` |
| `qwen3_06b-abtt3-csls` | `2·cos_abtt3(u,v) − r_k(u) − r_k(v)` over `cos > 0` | `cos_abtt3(u, v)` | `λ` (uniform) | `{1e-3, 3e-3, 1e-2}` |
| `qwen3_06b-abtt3-csls-idf` | Same as `abtt3+csls` | `cos_abtt3(u, v) / log(1 + deg_train(v))` | `λ` (uniform) | `{1e-3, 3e-3, 1e-2}` |
| `mf-invdeg+qwen3_06b-abtt3-csls` | Same as `abtt3+csls` | `cos_abtt3(u, v)` | `λ / deg_train(u)` | `{3e-3, 1e-2, 3e-2}` |

## Results (stage 2, TEST, mean ± std over seeds 7, 123, 2024)

Std is the sample std (`ddof = 1`). Per-seed values: [`results-stage2.csv`](results-stage2.csv)
(27 Stage-2 runs and 150 Stage-1 runs, all `done = true` in W&B group
`020-books-2023-dehubbed-mf`, implementation commit `64c1cfb`, selection/Stage-2 commit
`26a6b00`, clean tree; per-user `test-topk.jsonl` saved for all 14,562 users in all 27 runs).

| Variant | Selected `(l2, λ, ep)` | NDCG@1 | NDCG@3 | NDCG@10 | NDCG@20 | Recall@10 | Recall@20 | MRR@10 | Δ@10 vs mf | Δ@10 vs shuf | Δ@20 vs mf |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mf` | `1e-3, 0, 80` | 0.0077 ± 0.0006 | 0.0145 ± 0.0007 | 0.02383 ± 0.00050 | 0.03000 ± 0.00056 | 0.04612 ± 0.00075 | 0.07075 ± 0.00179 | 0.01710 ± 0.00047 | — | — | — |
| `mf+qwen3_06b` | `1e-4, 1e-3, 111` | 0.0074 ± 0.0002 | 0.0141 ± 0.0002 | 0.02321 ± 0.00050 | 0.03025 ± 0.00036 | 0.04509 ± 0.00147 | 0.07309 ± 0.00105 | 0.01662 ± 0.00023 | −2.59% | −1.39% | +0.85% |
| `mf+qwen3_06b+shuffle` | `1e-3, 1e-3, 105` | 0.0071 ± 0.0004 | 0.0140 ± 0.0003 | 0.02354 ± 0.00040 | 0.03016 ± 0.00030 | 0.04642 ± 0.00169 | 0.07282 ± 0.00111 | 0.01663 ± 0.00009 | −1.22% | — | +0.55% |
| `mf+qwen3_06b-abtt3-csls` | `1e-4, 1e-3, 79` | 0.0074 ± 0.0008 | 0.0142 ± 0.0005 | 0.02373 ± 0.00055 | 0.02988 ± 0.00038 | 0.04638 ± 0.00129 | 0.07080 ± 0.00172 | 0.01689 ± 0.00048 | −0.43% | **+4.91%** | −0.40% |
| `mf+qwen3_06b-abtt3-csls+shuffle` | `1e-3, 1e-3, 67` | 0.0070 ± 0.0001 | 0.0134 ± 0.0004 | 0.02262 ± 0.00063 | 0.02902 ± 0.00052 | 0.04443 ± 0.00126 | 0.06986 ± 0.00087 | 0.01603 ± 0.00046 | −5.08% | — | −3.27% |
| `mf+qwen3_06b-abtt3-csls-idf` | `1e-3, 1e-3, 88` | 0.0074 ± 0.0006 | 0.0141 ± 0.0004 | 0.02391 ± 0.00053 | 0.03032 ± 0.00044 | **0.04718 ± 0.00143** | 0.07277 ± 0.00086 | 0.01691 ± 0.00031 | +0.35% | **+3.18%** | +1.08% |
| `mf+qwen3_06b-abtt3-csls-idf+shuffle` | `1e-3, 1e-3, 77` | 0.0072 ± 0.0005 | 0.0138 ± 0.0003 | 0.02318 ± 0.00066 | 0.02959 ± 0.00040 | 0.04548 ± 0.00181 | 0.07103 ± 0.00074 | 0.01644 ± 0.00031 | −2.74% | — | −1.36% |
| **`mf-invdeg+qwen3_06b-abtt3-csls`** | `1e-3, 3e-3, 105` | 0.0076 ± 0.0004 | **0.0145 ± 0.0003** | **0.02394 ± 0.00025** | **0.03092 ± 0.00039** | 0.04649 ± 0.00096 | **0.07426 ± 0.00116** | **0.01714 ± 0.00024** | +0.49% | +1.33% | **+3.08%** |
| `mf-invdeg+qwen3_06b-abtt3-csls+shuffle` | `1e-4, 3e-3, 79` | 0.0076 ± 0.0006 | 0.0141 ± 0.0004 | 0.02363 ± 0.00024 | 0.02986 ± 0.00008 | 0.04606 ± 0.00060 | 0.07089 ± 0.00065 | 0.01687 ± 0.00018 | −0.84% | — | −0.45% |

Selected cells, epochs, and Stage-1 run keys are in [`selection.json`](selection.json).
All VALID and TEST metrics (`@1, @3, @5, @10, @20`) are in the appendix.

### Paired per-user TEST comparison (`test-topk.jsonl`, N = 14,562 users)

Each user's TEST NDCG@10 is averaged over the 3 confirm seeds before taking paired
differences (`A − B`). Two-sided normal-approximation p-values (`df = 14,561`).

| Comparison (`A` vs `B`) | Mean Δ NDCG@10 | SE | t-stat | p-value | Users W / L / T |
|---|---:|---:|---:|---:|---:|
| `mf+qwen3_06b` vs `mf` | −0.00062 | 0.00037 | −1.65 | 9.85e-02 | 624 / 634 / 13,304 |
| `mf+qwen3_06b+shuffle` vs `mf` | −0.00029 | 0.00032 | −0.90 | 3.67e-01 | 626 / 595 / 13,341 |
| `mf+qwen3_06b-abtt3-csls` vs `mf` | −0.00010 | 0.00026 | −0.40 | 6.92e-01 | 501 / 551 / 13,510 |
| `mf+qwen3_06b-abtt3-csls+shuffle` vs `mf` | −0.00121 | 0.00028 | −4.26 | **2.02e-05** | 489 / 649 / 13,424 |
| `mf+qwen3_06b-abtt3-csls-idf` vs `mf` | +0.00008 | 0.00032 | +0.26 | 7.95e-01 | 573 / 597 / 13,392 |
| `mf+qwen3_06b-abtt3-csls-idf+shuffle` vs `mf` | −0.00065 | 0.00024 | −2.71 | **6.79e-03** | 498 / 574 / 13,490 |
| `mf-invdeg+qwen3_06b-abtt3-csls` vs `mf` | +0.00012 | 0.00033 | +0.35 | 7.28e-01 | 623 / 592 / 13,347 |
| `mf-invdeg+qwen3_06b-abtt3-csls+shuffle` vs `mf` | −0.00020 | 0.00021 | −0.96 | 3.39e-01 | 450 / 525 / 13,587 |
| `mf+qwen3_06b` vs `mf+qwen3_06b+shuffle` | −0.00033 | 0.00033 | −0.99 | 3.22e-01 | 581 / 611 / 13,370 |
| **`mf+qwen3_06b-abtt3-csls` vs `+shuffle`** | **+0.00111** | 0.00031 | **+3.55** | **3.79e-04** | **656 / 498 / 13,408** |
| **`mf+qwen3_06b-abtt3-csls-idf` vs `+shuffle`** | **+0.00074** | 0.00034 | **+2.17** | **2.98e-02** | **613 / 601 / 13,348** |
| `mf-invdeg+qwen3_06b-abtt3-csls` vs `+shuffle` | +0.00032 | 0.00036 | +0.87 | 3.82e-01 | 631 / 614 / 13,317 |

Stratified by TRAIN+VALID history length (`len_short <= 5`, `n = 5,299`; `len_mid 6–10`,
`n = 4,483`; `len_long > 10`, `n = 4,780`):
- `abtt3+csls` vs `+shuffle` decays monotonically with history length:
  short **`+0.00187`** (`t = +3.27`, `p = 1.07e-3`, 287 W / 210 L),
  mid `+0.00087` (`p = 0.144`), long `+0.00049` (`p = 0.262`).
- `abtt3+csls-idf` vs `+shuffle` is likewise significant in short histories:
  short **`+0.00153`** (`t = +2.42`, `p = 1.55e-2`), mid `+0.00013` (`p = 0.852`),
  long `+0.00043` (`p = 0.306`).
- Against `mf`, all three de-hubbed arms are numerically positive in `len_short(<=5)`
  (`abtt3+csls` `+0.00053`, `idf` `+0.00063`, `invdeg` `+0.00091`, `p ≥ 0.141`) and
  slightly negative in `len_mid(6-10)` (`−0.00072` to `−0.00046`).

Stratified by TRAIN word-count tertiles (`words_low <= 770`, `n = 4,862`;
`words_mid 771–2,057`, `n = 4,847`; `words_high > 2,057`, `n = 4,853`):
- Real vs `+shuffle` is significant in `words_low` for both `abtt3+csls` (`+0.00138`,
  `p = 2.37e-2`) and `abtt3+csls-idf` (`+0.00151`, `p = 2.75e-2`), and in `words_mid` for
  `abtt3+csls` (`+0.00120`, `p = 2.51e-2`), while `words_high` (correlated with long
  interaction histories) shows no significant differences (`p ≥ 0.108`).

## Figures

Made by [`figures/plot.py`](figures/plot.py).

![Zero-training graph audit: MiniLM vs Qwen3-0.6B, Raw vs ABTT3+CSLS](figures/hubness.png)

![Stage 1: VALID NDCG@10 against the penalty weight λ across the 4 interventions](figures/lambda.png)

![Stage 1: VALID NDCG@10 of the selected cells](figures/valid.png)

![Stage 2: TEST NDCG@10 and NDCG@20, baseline vs Qwen3-0.6B vs shuffled profiles](figures/test.png)

![Paired per-user TEST Δ NDCG@10 across history-length strata](figures/paired.png)

## Findings, ranked

Ranked by an independent subagent reviewing the computed tables, paired tests, and
protocol caveats:

1. **No statistically significant gain over unpenalized MF on primary TEST NDCG@10 across
   all four Qwen3-0.6B variants** (high confidence). Against `mf` (`0.02383 ± 0.00050`,
   `N = 14,562` users, 3 confirm seeds), raw `mf+qwen3_06b` degrades (`−2.59%`,
   `0.02321 ± 0.00050`, `p = 9.85e-2`), while all three de-hubbed variants merely reach
   parity: `mf+qwen3_06b-abtt3-csls` (`0.02373 ± 0.00055`, `−0.43%`, `p = 0.692`),
   `mf+qwen3_06b-abtt3-csls-idf` (`0.02391 ± 0.00053`, `+0.35%`, `p = 0.795`), and
   `mf-invdeg+qwen3_06b-abtt3-csls` (`0.02394 ± 0.00025`, `+0.49%`, `p = 0.728`).
   De-hubbing removes the raw-cosine penalty on MF but does not yet deliver a headline
   `@10` win over standard BPR-MF.
2. **De-hubbing (`ABTT3+CSLS`) unlocks statistically significant semantic signal over
   matched shuffle controls, reversing the 019 failure of raw cosine** (high confidence
   for effect, moderate for mechanism). On TEST NDCG@10, raw `qwen3_06b` still trails its
   shuffle control (`0.02321` vs `0.02354`, `−1.39%`, `p = 0.322`), whereas `abtt3+csls`
   beats its matched shuffle by **+4.91%** (`Δ = +0.00111`, `t = +3.55`, `p = 3.79e-4`,
   656 W / 498 L) and `abtt3+csls-idf` beats its shuffle by **+3.18%** (`Δ = +0.00074`,
   `t = +2.17`, `p = 2.98e-2`). Mechanistically, de-hubbing exposes a topology asymmetry
   in the shuffle control: `raw+shuffle` barely hurts MF (`−1.22%`, `p = 0.367`) because
   hubbed random neighbours still approximate benign shrinkage toward a few hubs, whereas
   `abtt3+csls+shuffle` pulls each user toward 20 arbitrary distinct users and degrades MF
   sharply (`−5.08%`, `t = −4.26`, `p = 2.02e-5`). Real `abtt3+csls` neighbours recover
   virtually all of that `−5.08%` noise penalty.
3. **Zero-training graph audit confirms extreme hubness in raw cosine graphs for both
   encoders and large structural gains from `ABTT3+CSLS`** (high confidence). On Stage-1
   TRAIN (`hubness_audit.json`), `qwen3_06b/raw` concentrates 24.33% of all incoming edges
   in the top 1% of users (max in-degree 1,287; 47.49% zero-in-degree users; mean
   neighbour degree 68.99), with `minilm/raw` showing the same pathology (22.10%, 960,
   36.99%, 63.92). `ABTT3+CSLS` cuts `qwen3_06b` top-1% hub share 9.8× (`24.33% → 2.48%`),
   max in-degree 19.8× (`1,287 → 65`), and zero-in fraction (`47.49% → 0.01%`), while
   raising co-interaction Jaccard by +80% (`0.00837 → 0.01508`, 43× shuffle's `0.00035`;
   `minilm`: `0.00790 → 0.01213`, +54%). The drop in `Valid hit in nbrs` (`29.4% → 17.7%`)
   shows that raw hit-in-neighbours was inflated by high-degree hubs rather than true
   taste alignment.
4. **Anchor-side `inv_degree` weighting yields the strongest overall arm and a promising
   deeper-cutoff lift at `@20`** (moderate confidence; no per-user paired p-values at
   `@20`). `mf-invdeg+qwen3_06b-abtt3-csls` ranks first on both Stage-1 VALID NDCG@10
   (`0.02991 ± 0.00055` vs `mf` `0.02871 ± 0.00199`) and Stage-2 TEST NDCG@10
   (`0.02394 ± 0.00025`). At `@20`, it achieves TEST NDCG@20 `0.03092 ± 0.00039`
   (`+3.08%` vs `mf` `0.03000 ± 0.00056`; `+3.55%` vs shuffle `0.02986 ± 0.00008`) and
   TEST Recall@20 `0.07426 ± 0.00116` (`+4.96%` vs `mf` `0.07075 ± 0.00179`; `+4.75%` vs
   shuffle `0.07089 ± 0.00065`), with non-overlapping 3-seed standard deviations. On
   NDCG@10 vs its own shuffle, the margin is smaller and non-significant (`+1.33%`,
   `p = 0.382`) because `1 / deg(u)` weakens the penalty on high-degree users for both
   real and shuffled arms.
5. **Semantic benefit concentrates in short-history users (`≤ 5` items) and fades with
   longer histories** (high confidence for shuffle gap, low for gain over `mf`).
   Stratified by history length, `abtt3+csls` vs shuffle decays monotonically:
   `len_short(<=5)` (`n = 5,299`) `+0.00187` (`p = 1.07e-3`, 287 W / 210 L) →
   `len_mid(6-10)` (`n = 4,483`) `+0.00087` (`p = 0.144`) → `len_long(>10)` (`n = 4,780`)
   `+0.00049` (`p = 0.262`); `abtt3+csls-idf` vs shuffle is likewise significant only in
   `len_short` (`+0.00153`, `p = 1.55e-2`). Against `mf`, all three de-hubbed arms are
   numerically positive only in `len_short` (`+0.00053` to `+0.00091`, `p ≥ 0.141`) and
   negative in `len_mid` (`−0.00072` to `−0.00046`), consistent with the 013 (5-core) vs
   014 (10-core) contrast. Word-count stratification mirrors this (`words_low(<=770)`
   significant vs shuffle for `abtt3+csls` `p = 2.37e-2` and `idf` `p = 2.75e-2`;
   `words_high(>2057)` all non-significant).
6. **Every profile variant hit the lower λ grid edge, though de-hubbing substantially
   slows degradation at larger λ** (high confidence). All 8 profile arms (real and
   shuffle) selected their smallest tested λ (`1e-3` for uniform arms; `3e-3` for
   `inv_degree`), with monotonic VALID NDCG@10 decline as λ increased. Still,
   `abtt3+csls` is much more robust to stronger penalties than `raw` or `shuffle` (VALID
   NDCG@10 at `λ = 0.003`: `0.02912` vs `raw` `0.02789` and `abtt3+csls+shuffle`
   `0.02672`; at `λ = 0.01`: `0.02688` vs `0.02482` and `0.02302`), confirming that 014's
   `λ ≥ 0.01` grid was far too strong for static MF.

## Do not claim

- That de-hubbed Qwen3-0.6B profiles beat unpenalized MF on Books 2023: none of the four
  profile variants significantly improves over `mf` on primary TEST NDCG@10 (`p ≥ 0.692`
  for de-hubbed arms; `p = 9.85e-2` negative for raw).
- That the `+3.08%` NDCG@20 / `+4.96%` Recall@20 lift of `mf-invdeg+qwen3_06b-abtt3-csls`
  is statistically established: paired per-user significance tests were computed only for
  `NDCG@10`, not for `NDCG@20` or `Recall@20`.
- That the `+4.91%` `abtt3+csls` vs shuffle margin represents a `+4.91%` gain over
  baseline: most of that gap arises because `abtt3+csls+shuffle` hurts MF by `−5.08%`
  (`p = 2.02e-5`), while real `abtt3+csls` recovers baseline parity (`−0.43%`).
- That λ was optimally tuned for MF on Books 2023: every profile variant selected the
  lower edge of its λ grid (`1e-3` for uniform arms; `3e-3` for `inv_degree`).
- Temporal validity of the neighbour graph: Stage-2 `future_leakage/edges` remains high
  at 57.9% (`raw` real) / 56.2% (`raw` shuffle) and 42.2% (`abtt3+csls` real) / 43.8%
  (`abtt3+csls` shuffle).
- That `inv_degree` and `idf_similarity` cannot compose, or that these findings generalize
  beyond BPR-MF on this single 5-core Books split: the two degree-weighting terms were
  never combined, and only `ProfileBPR` on one split (3 confirm seeds) was tested.

## Limitations

- **Future-review leakage.** Each user's own profile uses only the stage's training
  reviews, but 42.2% of Stage-2 `abtt3+csls` graph edges (57.9% for `raw`) still connect
  to a neighbour whose profile includes a review written on or after the anchor's test
  date (matched within ~1.6 pp by `+shuffle`: 43.8% / 56.2%). Strict temporal cutoffs
  remain necessary before final thesis claims.
- **Lower λ grid edge.** All 8 profile arms selected their smallest tested λ (`1e-3`
  uniform; `3e-3` `inv_degree`). Smaller values (`1e-4`, `3e-4`) were not tested in 020.
- **Uncombined degree terms.** Neighbour-side `idf_similarity` and anchor-side
  `inv_degree` were evaluated separately, not jointly.
- **Single split, 3 confirm seeds, BPR-MF only.** Sequential and graph backbones
  (SASRec, GRU4Rec, LightGCN) and LLM-extracted structured features were not part of 020.

## Next experiments (ranked)

1. **Leak-free (`future_leakage/edges = 0`), lower-λ confirmation of `ABTT3+CSLS` with
   combined `inv_degree + idf_similarity` and paired `@10`/`@20` tests on MF:** Enforce
   strict per-anchor temporal cutoffs on neighbour reviews, extend the λ grid downward
   (`{1e-4, 3e-4, 1e-3}` uniform; `{3e-4, 1e-3, 3e-3}` for `inv_degree`) to bracket the
   optimum, test `inv_degree + idf_similarity` jointly, and run paired per-user
   significance tests on both `NDCG@10` and `NDCG@20`/`Recall@20`.
2. **Sparsity-targeted evaluation (cold/near-cold users and 013 Instruments 5-core
   check):** Because semantic gains concentrate in `len_short(<=5)` (`p = 1.07e-3` vs
   shuffle), evaluate leak-free `ABTT3+CSLS` (+ `inv_degree`) on a split that retains
   1–4 interaction users (rather than 5-core filtering them out) and on Instruments 5-core
   (013) to map the exact sparsity regime where text-profile regularization beats
   unpenalized CF.
3. **Transfer `ABTT3+CSLS` to sequential backbones (SASRec / GRU4Rec) with a graph-free
   query-regularization control:** Test whether de-hubbing turns the null/negative
   sequential semantic results from 014 into genuine gains over both matched shuffle and
   a matched-budget graph-free query-centering/L2 regularizer.
4. **Structured LLM-extracted user features vs dense mean-pooled embeddings:** Compare
   custom structured review features (extracted via JEV fleet on `books-2023-rich5-l2o-v1`)
   against `qwen3_06b` + `abtt3+csls`, since even after de-hubbing mean-pooled review
   embeddings reach only `0.01508` co-interaction Jaccard.

## Reproduction

- Branch: `experiment/020-books-2023-dehubbed-mf` (branched from `experiment/019-books-2023-5core-mf`
  @ `26951be`).
- Stage 1 (150/150 runs): commit `64c1cfb`. Selection: commit `26a6b00`. Stage 2
  (27/27 runs): commit `26a6b00` (all on lab RTX 3060s via `--executor queue`; no RTX
  3090s used).
- Dataset provenance (`books-2023-rich5-l2o-v1`):
  - Raw sample SHA-256: `bf0d9e5f3eab21ff2ff3bdce02cfd95ddced800948bc8892b5890112c31ad542`
  - Split manifest SHA-256: `af4a30a196e7ebbab787431521c38d24aaae258d469c80239f032186a2d3bec6`
- Commands on `cymes`:
  - `recsysup exp run research/experiments/020-books-2023-dehubbed-mf/spec.toml --executor queue --wandb online`
  - `recsysup exp select research/experiments/020-books-2023-dehubbed-mf/spec.toml --wandb online`
  - `recsysup exp run research/experiments/020-books-2023-dehubbed-mf/spec.toml --stage 2 --executor queue --wandb online`
- W&B: project `recsysup`, group `020-books-2023-dehubbed-mf`.
- Run records & saved TEST rankings on `cymes`:
  `/Ziob/333490/recsys-runs/020-books-2023-dehubbed-mf/<run_key>/{record.json,test-topk.jsonl}`.

## Appendix: all metrics

Mean ± std (`ddof = 1`) over 3 seeds. VALID: Stage 1, selected cell, seeds 0, 1, 42
(optimistic: cells were selected on it). TEST: Stage 2, seeds 7, 123, 2024. Hit rate
equals recall here (one target item per user), so it is omitted.

### VALID ndcg

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| `mf` | 0.0101 ± 0.0004 | 0.0182 ± 0.0019 | 0.0224 ± 0.0017 | 0.0287 ± 0.0020 | 0.0353 ± 0.0022 |
| `mf+qwen3_06b` | 0.0100 ± 0.0007 | 0.0186 ± 0.0010 | 0.0227 ± 0.0011 | 0.0292 ± 0.0007 | 0.0361 ± 0.0009 |
| `mf+qwen3_06b+shuffle` | 0.0098 ± 0.0004 | 0.0187 ± 0.0003 | 0.0230 ± 0.0003 | 0.0296 ± 0.0003 | 0.0360 ± 0.0003 |
| `mf+qwen3_06b-abtt3-csls` | 0.0103 ± 0.0011 | 0.0185 ± 0.0013 | 0.0228 ± 0.0014 | 0.0293 ± 0.0016 | 0.0357 ± 0.0021 |
| `mf+qwen3_06b-abtt3-csls+shuffle` | 0.0100 ± 0.0011 | 0.0180 ± 0.0010 | 0.0220 ± 0.0013 | 0.0284 ± 0.0008 | 0.0349 ± 0.0009 |
| `mf+qwen3_06b-abtt3-csls-idf` | 0.0103 ± 0.0008 | 0.0191 ± 0.0012 | 0.0232 ± 0.0010 | 0.0296 ± 0.0013 | 0.0365 ± 0.0015 |
| `mf+qwen3_06b-abtt3-csls-idf+shuffle` | 0.0094 ± 0.0009 | 0.0175 ± 0.0007 | 0.0217 ± 0.0011 | 0.0280 ± 0.0010 | 0.0344 ± 0.0011 |
| `mf-invdeg+qwen3_06b-abtt3-csls` | 0.0103 ± 0.0003 | 0.0189 ± 0.0003 | 0.0233 ± 0.0003 | 0.0299 ± 0.0006 | 0.0367 ± 0.0003 |
| `mf-invdeg+qwen3_06b-abtt3-csls+shuffle` | 0.0100 ± 0.0008 | 0.0179 ± 0.0009 | 0.0222 ± 0.0010 | 0.0286 ± 0.0012 | 0.0349 ± 0.0016 |

### VALID recall

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| `mf` | 0.0101 ± 0.0004 | 0.0244 ± 0.0031 | 0.0345 ± 0.0025 | 0.0542 ± 0.0033 | 0.0803 ± 0.0044 |
| `mf+qwen3_06b` | 0.0100 ± 0.0007 | 0.0250 ± 0.0012 | 0.0352 ± 0.0012 | 0.0553 ± 0.0003 | 0.0828 ± 0.0010 |
| `mf+qwen3_06b+shuffle` | 0.0098 ± 0.0004 | 0.0254 ± 0.0003 | 0.0359 ± 0.0004 | 0.0564 ± 0.0007 | 0.0822 ± 0.0007 |
| `mf+qwen3_06b-abtt3-csls` | 0.0103 ± 0.0011 | 0.0246 ± 0.0015 | 0.0353 ± 0.0023 | 0.0556 ± 0.0025 | 0.0810 ± 0.0048 |
| `mf+qwen3_06b-abtt3-csls+shuffle` | 0.0100 ± 0.0011 | 0.0241 ± 0.0010 | 0.0338 ± 0.0017 | 0.0537 ± 0.0009 | 0.0794 ± 0.0010 |
| `mf+qwen3_06b-abtt3-csls-idf` | 0.0103 ± 0.0008 | 0.0257 ± 0.0016 | 0.0359 ± 0.0011 | 0.0556 ± 0.0020 | 0.0832 ± 0.0031 |
| `mf+qwen3_06b-abtt3-csls-idf+shuffle` | 0.0094 ± 0.0009 | 0.0236 ± 0.0007 | 0.0338 ± 0.0017 | 0.0534 ± 0.0015 | 0.0789 ± 0.0019 |
| `mf-invdeg+qwen3_06b-abtt3-csls` | 0.0103 ± 0.0003 | 0.0254 ± 0.0004 | 0.0360 ± 0.0005 | 0.0566 ± 0.0013 | 0.0838 ± 0.0006 |
| `mf-invdeg+qwen3_06b-abtt3-csls+shuffle` | 0.0100 ± 0.0008 | 0.0238 ± 0.0013 | 0.0342 ± 0.0015 | 0.0541 ± 0.0019 | 0.0794 ± 0.0037 |

### VALID mrr

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| `mf` | 0.0101 ± 0.0004 | 0.0161 ± 0.0016 | 0.0184 ± 0.0014 | 0.0210 ± 0.0016 | 0.0228 ± 0.0016 |
| `mf+qwen3_06b` | 0.0100 ± 0.0007 | 0.0164 ± 0.0010 | 0.0187 ± 0.0010 | 0.0213 ± 0.0008 | 0.0232 ± 0.0009 |
| `mf+qwen3_06b+shuffle` | 0.0098 ± 0.0004 | 0.0164 ± 0.0003 | 0.0188 ± 0.0003 | 0.0214 ± 0.0003 | 0.0232 ± 0.0003 |
| `mf+qwen3_06b-abtt3-csls` | 0.0103 ± 0.0011 | 0.0163 ± 0.0012 | 0.0188 ± 0.0012 | 0.0214 ± 0.0013 | 0.0231 ± 0.0015 |
| `mf+qwen3_06b-abtt3-csls+shuffle` | 0.0100 ± 0.0011 | 0.0160 ± 0.0010 | 0.0182 ± 0.0012 | 0.0208 ± 0.0010 | 0.0225 ± 0.0010 |
| `mf+qwen3_06b-abtt3-csls-idf` | 0.0103 ± 0.0008 | 0.0168 ± 0.0011 | 0.0191 ± 0.0009 | 0.0217 ± 0.0011 | 0.0236 ± 0.0011 |
| `mf+qwen3_06b-abtt3-csls-idf+shuffle` | 0.0094 ± 0.0009 | 0.0154 ± 0.0007 | 0.0177 ± 0.0010 | 0.0203 ± 0.0009 | 0.0221 ± 0.0009 |
| `mf-invdeg+qwen3_06b-abtt3-csls` | 0.0103 ± 0.0003 | 0.0167 ± 0.0003 | 0.0191 ± 0.0002 | 0.0218 ± 0.0004 | 0.0237 ± 0.0003 |
| `mf-invdeg+qwen3_06b-abtt3-csls+shuffle` | 0.0100 ± 0.0008 | 0.0159 ± 0.0008 | 0.0182 ± 0.0009 | 0.0209 ± 0.0010 | 0.0226 ± 0.0011 |

### TEST ndcg

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| `mf` | 0.0077 ± 0.0006 | 0.0145 ± 0.0007 | 0.0182 ± 0.0008 | 0.0238 ± 0.0005 | 0.0300 ± 0.0006 |
| `mf+qwen3_06b` | 0.0074 ± 0.0002 | 0.0141 ± 0.0002 | 0.0176 ± 0.0002 | 0.0232 ± 0.0005 | 0.0303 ± 0.0004 |
| `mf+qwen3_06b+shuffle` | 0.0071 ± 0.0004 | 0.0140 ± 0.0003 | 0.0178 ± 0.0002 | 0.0235 ± 0.0004 | 0.0302 ± 0.0003 |
| `mf+qwen3_06b-abtt3-csls` | 0.0074 ± 0.0008 | 0.0142 ± 0.0005 | 0.0181 ± 0.0006 | 0.0237 ± 0.0005 | 0.0299 ± 0.0004 |
| `mf+qwen3_06b-abtt3-csls+shuffle` | 0.0070 ± 0.0001 | 0.0134 ± 0.0004 | 0.0172 ± 0.0005 | 0.0226 ± 0.0006 | 0.0290 ± 0.0005 |
| `mf+qwen3_06b-abtt3-csls-idf` | 0.0074 ± 0.0006 | 0.0141 ± 0.0004 | 0.0179 ± 0.0004 | 0.0239 ± 0.0005 | 0.0303 ± 0.0004 |
| `mf+qwen3_06b-abtt3-csls-idf+shuffle` | 0.0072 ± 0.0005 | 0.0138 ± 0.0003 | 0.0176 ± 0.0006 | 0.0232 ± 0.0007 | 0.0296 ± 0.0004 |
| `mf-invdeg+qwen3_06b-abtt3-csls` | 0.0076 ± 0.0004 | 0.0145 ± 0.0003 | 0.0184 ± 0.0003 | 0.0239 ± 0.0002 | 0.0309 ± 0.0004 |
| `mf-invdeg+qwen3_06b-abtt3-csls+shuffle` | 0.0076 ± 0.0006 | 0.0141 ± 0.0004 | 0.0181 ± 0.0004 | 0.0236 ± 0.0002 | 0.0299 ± 0.0001 |

### TEST recall

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| `mf` | 0.0077 ± 0.0006 | 0.0195 ± 0.0014 | 0.0286 ± 0.0014 | 0.0461 ± 0.0008 | 0.0708 ± 0.0018 |
| `mf+qwen3_06b` | 0.0074 ± 0.0002 | 0.0191 ± 0.0005 | 0.0274 ± 0.0003 | 0.0451 ± 0.0015 | 0.0731 ± 0.0011 |
| `mf+qwen3_06b+shuffle` | 0.0071 ± 0.0004 | 0.0192 ± 0.0004 | 0.0286 ± 0.0007 | 0.0464 ± 0.0017 | 0.0728 ± 0.0011 |
| `mf+qwen3_06b-abtt3-csls` | 0.0074 ± 0.0008 | 0.0193 ± 0.0005 | 0.0288 ± 0.0012 | 0.0464 ± 0.0013 | 0.0708 ± 0.0017 |
| `mf+qwen3_06b-abtt3-csls+shuffle` | 0.0070 ± 0.0001 | 0.0183 ± 0.0006 | 0.0277 ± 0.0011 | 0.0444 ± 0.0013 | 0.0699 ± 0.0009 |
| `mf+qwen3_06b-abtt3-csls-idf` | 0.0074 ± 0.0006 | 0.0192 ± 0.0009 | 0.0285 ± 0.0009 | 0.0472 ± 0.0014 | 0.0728 ± 0.0009 |
| `mf+qwen3_06b-abtt3-csls-idf+shuffle` | 0.0072 ± 0.0005 | 0.0189 ± 0.0009 | 0.0283 ± 0.0015 | 0.0455 ± 0.0018 | 0.0710 ± 0.0007 |
| `mf-invdeg+qwen3_06b-abtt3-csls` | 0.0076 ± 0.0004 | 0.0197 ± 0.0003 | 0.0291 ± 0.0006 | 0.0465 ± 0.0010 | 0.0743 ± 0.0012 |
| `mf-invdeg+qwen3_06b-abtt3-csls+shuffle` | 0.0076 ± 0.0006 | 0.0190 ± 0.0008 | 0.0287 ± 0.0008 | 0.0461 ± 0.0006 | 0.0709 ± 0.0007 |

### TEST mrr

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| `mf` | 0.0077 ± 0.0006 | 0.0127 ± 0.0005 | 0.0148 ± 0.0006 | 0.0171 ± 0.0005 | 0.0188 ± 0.0004 |
| `mf+qwen3_06b` | 0.0074 ± 0.0002 | 0.0124 ± 0.0001 | 0.0143 ± 0.0001 | 0.0166 ± 0.0002 | 0.0185 ± 0.0002 |
| `mf+qwen3_06b+shuffle` | 0.0071 ± 0.0004 | 0.0122 ± 0.0003 | 0.0143 ± 0.0002 | 0.0166 ± 0.0001 | 0.0184 ± 0.0002 |
| `mf+qwen3_06b-abtt3-csls` | 0.0074 ± 0.0008 | 0.0124 ± 0.0005 | 0.0146 ± 0.0005 | 0.0169 ± 0.0005 | 0.0186 ± 0.0004 |
| `mf+qwen3_06b-abtt3-csls+shuffle` | 0.0070 ± 0.0001 | 0.0117 ± 0.0004 | 0.0138 ± 0.0004 | 0.0160 ± 0.0005 | 0.0178 ± 0.0004 |
| `mf+qwen3_06b-abtt3-csls-idf` | 0.0074 ± 0.0006 | 0.0124 ± 0.0002 | 0.0145 ± 0.0003 | 0.0169 ± 0.0003 | 0.0186 ± 0.0003 |
| `mf+qwen3_06b-abtt3-csls-idf+shuffle` | 0.0072 ± 0.0005 | 0.0121 ± 0.0002 | 0.0142 ± 0.0003 | 0.0164 ± 0.0003 | 0.0182 ± 0.0002 |
| `mf-invdeg+qwen3_06b-abtt3-csls` | 0.0076 ± 0.0004 | 0.0128 ± 0.0004 | 0.0149 ± 0.0004 | 0.0171 ± 0.0002 | 0.0190 ± 0.0003 |
| `mf-invdeg+qwen3_06b-abtt3-csls+shuffle` | 0.0076 ± 0.0006 | 0.0124 ± 0.0003 | 0.0146 ± 0.0003 | 0.0169 ± 0.0002 | 0.0186 ± 0.0001 |
