# 014 — Report

TL;DR: On Amazon Books 10-core (`books-2018-l2o-v1`, 569,550 interactions), the MiniLM
text-profile neighbour penalty delivers **zero semantic gain** over the shuffled-profile
control across all four model families (MF, LightGCN, SASRec, GRU4Rec). In 3 of 6
`(method, mode)` pairs on TEST NDCG@10 (`N = 22,859` users, 3 confirm seeds), real
MiniLM profiles perform significantly **worse** than shuffled profiles (`mf`,
`sasrec-query-mean`, `gru4rec-query-mean`); in the other 3 they tie (`lightgcn`,
`sasrec-query`, `gru4rec-query`). This reverses [013](../013-unified-rerun/report.md)
on sparser Instruments 5-core, where MF and SASRec-query beat shuffle by +14.4% and
+16.0%. For sequential models (SASRec and GRU4Rec), testing smaller λ ∈ {0.003, 0.01,
0.03, 0.1} reveals a large +16% to +29.5% gain over unpenalized baselines—but shuffled
neighbours match or beat real MiniLM profiles, showing that the gain comes from
non-semantic query-space regularization rather than review semantics. For static CF
(MF, LightGCN), the penalty degrades TEST NDCG@10 by −15.0% and −28.5% at the smallest
tested λ = 0.01. `query-mean` does not improve over `query` for real MiniLM profiles
(and loses on SASRec, `p = 4.3e-6`), though it maximizes the shuffled-control gain.

## Dataset (`books-2018-l2o-v1` vs `013` Instruments)

Built from `Books_5.json.gz` (27.16M rows) via a deterministic 10% user sample
(`salt = "books-014"`) followed by duplicate-pair removal, per-user normalized-text
de-duplication, iterative **10-core**, and leave-last-two splitting
([docs/datasets.md](../../../docs/datasets.md)).

| Split | Core | Rows | Users | Items | Density | Rows / user | Valid–test same-day ties |
|---|---:|---:|---:|---:|---:|---:|---:|
| `instruments-2018-l2o-v1` (013) | 5 | 165,181 | 20,146 | 8,919 | 0.00092 | 8.2 | 38.0% |
| `books-2018-l2o-v1` (014) | 10 | 569,550 | 22,859 | 24,443 | 0.00102 | 24.9 | 9.4% |

With 3× longer histories per user (≥ 8 TRAIN items per user), unpenalized sequential
baselines now outperform static CF on TEST NDCG@10: **SASRec (0.0284) > GRU4Rec (0.0227)
> LightGCN (0.0191) > MF (0.0159)**, reversing 013's ordering (LightGCN 0.0352 >
SASRec 0.0273 ≈ MF 0.0272 > GRU4Rec 0.0203).

## Results (stage 2, TEST, mean ± std over seeds 7, 123, 2024)

Std is the sample std (ddof = 1). Per-seed values: [`results-stage2.csv`](results-stage2.csv)
(48 stage-2 runs, all `done = true` in W&B group `014-unified-run-books`, commit
`ab3ec5a`, code frozen at `ec751dc`, clean tree; per-user `test-topk.jsonl` saved for
all 22,859 users in all 48 runs).

| Variant | NDCG@1 | NDCG@3 | NDCG@10 | NDCG@20 | Recall@10 | MRR@10 | Δ@10 vs base | Δ@10 vs shuffle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mf | 0.0051 ± 0.0001 | 0.0092 ± 0.0002 | **0.0159 ± 0.0002** | **0.0218 ± 0.0002** | **0.0317 ± 0.0003** | **0.0112 ± 0.0001** | — | — |
| mf+minilm | 0.0040 ± 0.0005 | 0.0076 ± 0.0003 | 0.0135 ± 0.0002 | 0.0186 ± 0.0004 | 0.0274 ± 0.0003 | 0.0094 ± 0.0003 | −15.0% | −7.6% |
| mf+minilm+shuffle | 0.0043 ± 0.0005 | 0.0083 ± 0.0004 | 0.0146 ± 0.0005 | 0.0201 ± 0.0005 | 0.0295 ± 0.0005 | 0.0102 ± 0.0005 | −8.0% | — |
| lightgcn | 0.0060 ± 0.0003 | 0.0108 ± 0.0002 | **0.0191 ± 0.0002** | **0.0255 ± 0.0002** | **0.0382 ± 0.0006** | **0.0133 ± 0.0002** | — | — |
| lightgcn+minilm | 0.0039 ± 0.0000 | 0.0075 ± 0.0003 | 0.0136 ± 0.0003 | 0.0186 ± 0.0003 | 0.0278 ± 0.0008 | 0.0094 ± 0.0001 | −28.5% | +0.0% |
| lightgcn+minilm+shuffle | 0.0038 ± 0.0002 | 0.0076 ± 0.0002 | 0.0136 ± 0.0004 | 0.0185 ± 0.0003 | 0.0277 ± 0.0007 | 0.0094 ± 0.0003 | −28.5% | — |
| sasrec | 0.0099 ± 0.0002 | 0.0177 ± 0.0004 | 0.0284 ± 0.0003 | 0.0359 ± 0.0006 | 0.0539 ± 0.0005 | 0.0207 ± 0.0003 | — | — |
| sasrec-query+minilm | 0.0111 ± 0.0002 | **0.0206 ± 0.0006** | 0.0334 ± 0.0011 | 0.0424 ± 0.0015 | **0.0641 ± 0.0024** | 0.0241 ± 0.0007 | +17.7% | +1.4% |
| sasrec-query+minilm+shuffle | 0.0113 ± 0.0005 | 0.0203 ± 0.0005 | 0.0329 ± 0.0001 | 0.0418 ± 0.0002 | 0.0631 ± 0.0010 | 0.0238 ± 0.0001 | +16.1% | — |
| sasrec-query-mean+minilm | 0.0109 ± 0.0004 | 0.0192 ± 0.0005 | 0.0308 ± 0.0005 | 0.0392 ± 0.0004 | 0.0585 ± 0.0009 | 0.0224 ± 0.0004 | +8.5% | −8.1% |
| sasrec-query-mean+minilm+shuffle | **0.0120 ± 0.0005** | 0.0205 ± 0.0006 | **0.0335 ± 0.0004** | **0.0426 ± 0.0005** | 0.0639 ± 0.0008 | **0.0244 ± 0.0004** | +18.0% | — |
| gru4rec | 0.0067 ± 0.0003 | 0.0130 ± 0.0004 | 0.0227 ± 0.0009 | 0.0299 ± 0.0009 | 0.0454 ± 0.0019 | 0.0158 ± 0.0006 | — | — |
| gru4rec-query+minilm | 0.0088 ± 0.0002 | 0.0163 ± 0.0002 | 0.0271 ± 0.0005 | 0.0353 ± 0.0003 | 0.0527 ± 0.0013 | 0.0193 ± 0.0003 | +19.5% | −3.1% |
| gru4rec-query+minilm+shuffle | 0.0087 ± 0.0001 | 0.0161 ± 0.0005 | 0.0279 ± 0.0006 | 0.0363 ± 0.0002 | 0.0554 ± 0.0014 | 0.0197 ± 0.0005 | +23.2% | — |
| gru4rec-query-mean+minilm | 0.0083 ± 0.0003 | 0.0157 ± 0.0004 | 0.0264 ± 0.0003 | 0.0348 ± 0.0004 | 0.0522 ± 0.0011 | 0.0187 ± 0.0002 | +16.7% | −9.9% |
| gru4rec-query-mean+minilm+shuffle | **0.0097 ± 0.0007** | **0.0176 ± 0.0008** | **0.0293 ± 0.0010** | **0.0383 ± 0.0014** | **0.0571 ± 0.0012** | **0.0210 ± 0.0009** | +29.5% | — |

Selected cells, epochs, and stage-1 run keys are in [`selection.json`](selection.json).
All VALID and TEST metrics (`@1, @3, @5, @10, @20`) are in the appendix.

### Paired per-user TEST comparison (`test-topk.jsonl`, N = 22,859 users)

Each user's TEST NDCG@10 is averaged over the 3 confirm seeds before taking paired
differences (`A − B`). Two-sided normal-approximation p-values (`df = 22,858`).

| Comparison (`A` vs `B`) | Mean Δ NDCG@10 | SE | t-stat | p-value | Users W / L / T |
|---|---:|---:|---:|---:|---:|
| `mf+minilm` vs `mf` | −0.00239 | 0.00039 | −6.14 | 8.0e-10 | 626 / 967 / 21,266 |
| `mf+minilm` vs `mf+minilm+shuffle` | −0.00112 | 0.00034 | −3.33 | 8.8e-04 | 652 / 829 / 21,378 |
| `lightgcn+minilm` vs `lightgcn` | −0.00542 | 0.00051 | −10.55 | 5.1e-26 | 491 / 1,019 / 21,349 |
| `lightgcn+minilm` vs `lightgcn+minilm+shuffle` | +0.00000 | 0.00029 | +0.01 | 9.9e-01 | 481 / 525 / 21,853 |
| `sasrec-query+minilm` vs `sasrec` | +0.00502 | 0.00060 | +8.31 | 9.8e-17 | 1,962 / 1,564 / 19,333 |
| `sasrec-query+minilm` vs `sasrec-query+minilm+shuffle` | +0.00046 | 0.00056 | +0.82 | 4.2e-01 | 1,778 / 1,703 / 19,378 |
| `sasrec-query-mean+minilm` vs `sasrec` | +0.00241 | 0.00051 | +4.72 | 2.3e-06 | 1,794 / 1,603 / 19,462 |
| `sasrec-query-mean+minilm` vs `sasrec-query-mean+minilm+shuffle` | −0.00271 | 0.00052 | −5.23 | 1.7e-07 | 1,598 / 1,804 / 19,457 |
| `sasrec-query-mean+minilm` vs `sasrec-query+minilm` | −0.00260 | 0.00057 | −4.60 | 4.3e-06 | 1,664 / 1,810 / 19,385 |
| `gru4rec-query+minilm` vs `gru4rec` | +0.00441 | 0.00053 | +8.30 | 1.0e-16 | 1,716 / 1,417 / 19,726 |
| `gru4rec-query+minilm` vs `gru4rec-query+minilm+shuffle` | −0.00086 | 0.00052 | −1.64 | 1.0e-01 | 1,553 / 1,589 / 19,717 |
| `gru4rec-query-mean+minilm` vs `gru4rec` | +0.00379 | 0.00054 | +7.03 | 2.1e-12 | 1,741 / 1,468 / 19,650 |
| `gru4rec-query-mean+minilm` vs `gru4rec-query-mean+minilm+shuffle` | −0.00289 | 0.00050 | −5.79 | 7.0e-09 | 1,440 / 1,625 / 19,794 |
| `gru4rec-query-mean+minilm` vs `gru4rec-query+minilm` | −0.00062 | 0.00053 | −1.18 | 2.4e-01 | 1,573 / 1,634 / 19,652 |

Stratified by TRAIN+VALID history length (`short` 9–13, `n = 10,649`; `medium` 14–26,
`n = 7,567`; `long` 27+, `n = 4,643`):
- `gru4rec-query-mean+minilm` vs `shuffle` worsens monotonically with history length:
  short `−0.00137` (`p = 0.069`), medium `−0.00360` (`p = 2.4e-5`), long `−0.00521`
  (`p = 7.2e-7`).
- `sasrec-query-mean+minilm` vs `shuffle` is negative across all three strata:
  short `−0.00268` (`p = 3.6e-4`), medium `−0.00282` (`p = 1.5e-3`), long `−0.00256`
  (`p = 0.031`).
- `mf+minilm` vs `mf` hurts in every stratum, including the shortest 10-core users:
  short `−0.00325` (`p = 1.2e-7`), medium `−0.00171` (`p = 0.011`), long `−0.00150`
  (`p = 0.027`).

## Figures

Made by [`figures/plot.py`](figures/plot.py) (also logged to W&B run
`014-unified-run-books-figures`).

![Stage 1: VALID NDCG@10 against the penalty weight λ, per method](figures/lambda.png)

![Stage 1: VALID NDCG@10 of the selected cells](figures/valid.png)

![Stage 2: TEST NDCG@10, baseline vs MiniLM vs shuffled profiles](figures/test.png)

## Penalty forms

The three penalty forms are not directly comparable by λ scale, and `query` vs
`query-mean` bundles four implementation differences (documented before training):

| | MF, LightGCN | SASRec, GRU4Rec (`query`) | SASRec, GRU4Rec (`query-mean`) |
|---|---|---|---|
| Pull target | weighted mean of k = 20 neighbours | 1 sampled neighbour per row | weighted mean of k = 20 neighbours |
| Gradient path | both anchor and neighbours | both anchor and neighbour | anchor only (`@torch.no_grad()` targets) |
| Neighbour mode | static embeddings (LightGCN: post-prop) | `train()` mode (with dropout) | `eval()` mode (no dropout) |
| Freshness | live per batch | live per batch | cached once per epoch (`start_epoch`) |
| Distance | squared L2, sum over dims | squared L2, mean over dims (÷ 64) | squared L2, mean over dims (÷ 64) |

## Findings, ranked

Ranked by an independent subagent reviewing the tables, paired tests, and protocol
caveats (without code access):

1. **Zero semantic benefit from MiniLM text profiles on Amazon Books 10-core across all
   four model families** (high confidence). Across all 6 `(method, mode)` pairs on TEST
   NDCG@10, `+minilm` never significantly beats `+minilm+shuffle`; it is significantly
   worse in 3 pairs (`mf`, `sasrec-query-mean`, `gru4rec-query-mean`) and statistically
   tied in 3 (`lightgcn`, `sasrec-query`, `gru4rec-query`). The positive 013 signal on
   Instruments 5-core does not generalize to Books 10-core.
2. **Strong non-semantic regularization gains on sequential models (+16% to +29.5%) vs
   severe degradation on static CF (−8% to −28.5%)** (high confidence for effect,
   moderate for mechanism). Small λ ∈ {0.003, 0.01, 0.03, 0.1} strongly boosts both
   SASRec and GRU4Rec over unpenalized baselines (`p ≤ 2.3e-6`), **even when neighbours
   are randomly shuffled**. In `query-mean+shuffle`, pulling `q_u` toward the mean of
   20 random cached `eval()` queries approximates L2 shrinkage toward the global mean
   query, acting as a generic representation regularizer. Conversely, MF (−15.0% / −8.0%)
   and LightGCN (−28.5%) degrade sharply at λ ≥ 0.01.
3. **Methodological finding: the shuffled-profile control prevented a major false
   positive** (high confidence). Comparing only against unpenalized baselines would have
   falsely reported +17.7% (SASRec) and +19.5% (GRU4Rec) as large semantic wins for
   MiniLM profiles.
4. **Real MiniLM profiles hurt more than random shrinkage in `query-mean`, especially
   for longer histories on GRU4Rec** (high confidence for effect, moderate for
   explanation). Pulling rich-history users toward text-neighbour centroids overrides
   collaborative/sequential signal more than neutral shrinkage.
5. **`query-mean` does not improve over `query` for real MiniLM profiles, though it
   maximizes the shuffled-control gain** (high confidence for empirical ordering, low
   for causal attribution due to the four bundled differences above). `query-mean` is
   ~2× faster per run (~46 min vs ~89 min for SASRec), and loses to `query` on SASRec
   (`p = 4.3e-6`) while tying on GRU4Rec (`p = 0.239`).
6. **Sequential baselines outperform static CF on Books 10-core** (high confidence).
   Unpenalized TEST NDCG@10: SASRec 0.0284 > GRU4Rec 0.0227 > LightGCN 0.0191 > MF
   0.0159, reversing 013's baseline ranking on sparser Instruments.

## Do not claim

- That density or history length alone caused the 013 → 014 reversal: 013 and 014 differ
  simultaneously in domain (Instruments vs Books), core threshold (5-core vs 10-core),
  catalogue size (8.9k vs 24.4k), and sequential λ grids.
- That MiniLM text profiles "never work" or cannot help cold-start users: the shortest
  stratum in Books 10-core still has 9–13 interactions; sparse users (< 10 interactions)
  were filtered out.
- That sequential gains over unpenalized baselines prove a neighbour-graph benefit:
  shuffled neighbours match or beat real neighbours, and baselines had a 4× smaller
  tuning budget (2 vs 8 cells) without a matched query-space regularizer.
- That `query-mean` differs from `query` solely because of k = 20 averaging: four
  mechanisms (averaging, stop-grad, `eval()` mode, per-epoch caching) are bundled.
- That MF or LightGCN cannot tolerate *any* neighbour penalty on Books: both selected
  λ = 0.01, the lower edge of their grid; smaller λ (e.g. `1e-3`, `1e-4`) was not tested.
- Temporal validity of the profile graph: `future_leakage/edges` is 0.5347 (`minilm`) and
  0.5359 (`minilm+shuffle`) in Stage 2 (0.597 in Stage 1).

## Limitations

- **Future-review leakage.** Each user's own profile uses only the stage's training
  reviews, but 53.5% of Stage-2 graph edges link to a neighbour whose profile contains a
  review written on or after the anchor's test date (identical for MiniLM and shuffle).
  Even though MiniLM failed to beat shuffle despite this leakage, future reviews can also
  introduce taste-drift noise; temporal cutoffs remain necessary.
- **Tuning budget & grid edges.** Baselines get 2–4 cells vs 6–12 for profile variants.
  MF and LightGCN profile variants all hit the lower λ edge (`0.01`); `gru4rec-query-mean+minilm+shuffle`
  hit the upper sequential λ edge (`0.1`).
- **Bundled `query-mean` differences.** Averaging, stop-grad, `eval()` mode, and
  per-epoch caching cannot be separated from this run alone.
- **Single split, 3 seeds per stage, BPR loss only.** CE-trained sequential models and
  temporal splits are not covered.

## Next experiments (ranked)

1. **Graph-free query-space regularization baseline on SASRec & GRU4Rec:** test query
   centering (`λ ||q_u − q̄||²`), query L2 (`λ ||q_u||²`), and weight decay with an 8-cell
   budget matched to the profile grid, to confirm whether the +18–30% gain from
   `query-mean+shuffle` is purely representation shrinkage.
2. **Zero-training neighbour-graph audit + bounded 5-core / small-λ check:** measure
   co-interaction Jaccard overlap and popularity bias of MiniLM neighbours vs random
   neighbours on Books 10-core vs Instruments 5-core, and test MF on Books 5-core and/or
   Books 10-core at λ ∈ {1e-4, 1e-3} to separate domain/profile-quality effects from
   10-core saturation and λ-edge effects.
3. **Eliminate temporal leakage (`future_leakage/edges = 0`)** before any further
   profile-graph experiments (e.g. JEV features on Books).

## Reproduction

- Branch: `experiment/014-unified-run-books`. Stage 1 (330/330 runs): commit `ec751dc`.
  Selection: commit `ab3ec5a`. Stage 2 (48/48 runs): commit `ab3ec5a`.
- Commands on `cymes` (lab RTX 3060 queue, no RTX 3090s used):
  - `recsysup sample-users Books_5.json.gz Books_5_sample_014.json.gz --fraction 0.10 --salt books-014`
  - `recsysup prepare-split books-2018-l2o-v1`
  - `recsysup exp run research/experiments/014-unified-run-books/spec.toml --executor queue --wandb online`
  - `recsysup exp select research/experiments/014-unified-run-books/spec.toml --wandb online`
  - `recsysup exp run research/experiments/014-unified-run-books/spec.toml --stage 2 --executor queue --wandb online`
- W&B: project `recsysup`, group `014-unified-run-books`; figures run
  `014-unified-run-books-figures`.
- Run records & saved TEST rankings:
  `/Ziob/333490/recsys-runs/014-unified-run-books/<run_key>/{record.json,test-topk.jsonl}`.

## Appendix: all metrics

Mean ± std over 3 seeds. VALID: stage 1, selected cell, seeds 0, 1, 42 (optimistic:
cells were selected on it). TEST: stage 2, seeds 7, 123, 2024. Hit rate equals recall
here (one target item per user), so it is omitted.

### VALID ndcg

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| mf | 0.0061 ± 0.0008 | 0.0114 ± 0.0010 | 0.0145 ± 0.0010 | 0.0196 ± 0.0013 | 0.0259 ± 0.0015 |
| mf+minilm | 0.0056 ± 0.0004 | 0.0100 ± 0.0002 | 0.0126 ± 0.0003 | 0.0174 ± 0.0006 | 0.0228 ± 0.0006 |
| mf+minilm+shuffle | 0.0053 ± 0.0002 | 0.0102 ± 0.0007 | 0.0130 ± 0.0007 | 0.0181 ± 0.0010 | 0.0237 ± 0.0012 |
| lightgcn | 0.0069 ± 0.0006 | 0.0130 ± 0.0007 | 0.0167 ± 0.0009 | 0.0229 ± 0.0008 | 0.0298 ± 0.0009 |
| lightgcn+minilm | 0.0048 ± 0.0002 | 0.0089 ± 0.0006 | 0.0114 ± 0.0008 | 0.0160 ± 0.0014 | 0.0210 ± 0.0021 |
| lightgcn+minilm+shuffle | 0.0050 ± 0.0005 | 0.0091 ± 0.0006 | 0.0121 ± 0.0008 | 0.0169 ± 0.0010 | 0.0225 ± 0.0011 |
| sasrec | 0.0120 ± 0.0011 | 0.0204 ± 0.0015 | 0.0251 ± 0.0015 | 0.0318 ± 0.0016 | 0.0392 ± 0.0020 |
| sasrec-query+minilm | 0.0128 ± 0.0011 | 0.0227 ± 0.0017 | 0.0280 ± 0.0014 | 0.0364 ± 0.0015 | 0.0456 ± 0.0019 |
| sasrec-query+minilm+shuffle | 0.0137 ± 0.0022 | 0.0238 ± 0.0028 | 0.0291 ± 0.0028 | 0.0373 ± 0.0031 | 0.0459 ± 0.0036 |
| sasrec-query-mean+minilm | 0.0139 ± 0.0012 | 0.0241 ± 0.0012 | 0.0291 ± 0.0009 | 0.0368 ± 0.0010 | 0.0454 ± 0.0016 |
| sasrec-query-mean+minilm+shuffle | 0.0138 ± 0.0010 | 0.0245 ± 0.0022 | 0.0302 ± 0.0021 | 0.0385 ± 0.0017 | 0.0479 ± 0.0019 |
| gru4rec | 0.0078 ± 0.0002 | 0.0143 ± 0.0008 | 0.0181 ± 0.0011 | 0.0246 ± 0.0012 | 0.0317 ± 0.0017 |
| gru4rec-query+minilm | 0.0090 ± 0.0008 | 0.0167 ± 0.0011 | 0.0214 ± 0.0014 | 0.0284 ± 0.0019 | 0.0367 ± 0.0019 |
| gru4rec-query+minilm+shuffle | 0.0097 ± 0.0011 | 0.0184 ± 0.0023 | 0.0230 ± 0.0023 | 0.0305 ± 0.0031 | 0.0396 ± 0.0038 |
| gru4rec-query-mean+minilm | 0.0096 ± 0.0010 | 0.0174 ± 0.0015 | 0.0218 ± 0.0021 | 0.0291 ± 0.0025 | 0.0376 ± 0.0028 |
| gru4rec-query-mean+minilm+shuffle | 0.0098 ± 0.0012 | 0.0185 ± 0.0013 | 0.0236 ± 0.0018 | 0.0312 ± 0.0023 | 0.0405 ± 0.0025 |

### VALID recall

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| mf | 0.0061 ± 0.0008 | 0.0154 ± 0.0011 | 0.0229 ± 0.0011 | 0.0392 ± 0.0023 | 0.0641 ± 0.0030 |
| mf+minilm | 0.0056 ± 0.0004 | 0.0135 ± 0.0001 | 0.0197 ± 0.0005 | 0.0348 ± 0.0012 | 0.0563 ± 0.0014 |
| mf+minilm+shuffle | 0.0053 ± 0.0002 | 0.0140 ± 0.0011 | 0.0208 ± 0.0009 | 0.0367 ± 0.0019 | 0.0589 ± 0.0030 |
| lightgcn | 0.0069 ± 0.0006 | 0.0175 ± 0.0009 | 0.0265 ± 0.0012 | 0.0460 ± 0.0011 | 0.0735 ± 0.0022 |
| lightgcn+minilm | 0.0048 ± 0.0002 | 0.0121 ± 0.0010 | 0.0181 ± 0.0015 | 0.0326 ± 0.0033 | 0.0527 ± 0.0061 |
| lightgcn+minilm+shuffle | 0.0050 ± 0.0005 | 0.0123 ± 0.0007 | 0.0196 ± 0.0015 | 0.0347 ± 0.0019 | 0.0569 ± 0.0026 |
| sasrec | 0.0120 ± 0.0011 | 0.0268 ± 0.0019 | 0.0381 ± 0.0020 | 0.0591 ± 0.0030 | 0.0887 ± 0.0046 |
| sasrec-query+minilm | 0.0128 ± 0.0011 | 0.0301 ± 0.0022 | 0.0431 ± 0.0015 | 0.0693 ± 0.0020 | 0.1057 ± 0.0033 |
| sasrec-query+minilm+shuffle | 0.0137 ± 0.0022 | 0.0314 ± 0.0033 | 0.0442 ± 0.0033 | 0.0700 ± 0.0041 | 0.1041 ± 0.0060 |
| sasrec-query-mean+minilm | 0.0139 ± 0.0012 | 0.0317 ± 0.0011 | 0.0439 ± 0.0005 | 0.0679 ± 0.0010 | 0.1022 ± 0.0032 |
| sasrec-query-mean+minilm+shuffle | 0.0138 ± 0.0010 | 0.0325 ± 0.0031 | 0.0464 ± 0.0028 | 0.0725 ± 0.0020 | 0.1095 ± 0.0028 |
| gru4rec | 0.0078 ± 0.0002 | 0.0192 ± 0.0014 | 0.0285 ± 0.0019 | 0.0486 ± 0.0024 | 0.0770 ± 0.0042 |
| gru4rec-query+minilm | 0.0090 ± 0.0008 | 0.0226 ± 0.0013 | 0.0339 ± 0.0021 | 0.0557 ± 0.0036 | 0.0890 ± 0.0035 |
| gru4rec-query+minilm+shuffle | 0.0097 ± 0.0011 | 0.0249 ± 0.0032 | 0.0362 ± 0.0031 | 0.0594 ± 0.0057 | 0.0957 ± 0.0086 |
| gru4rec-query-mean+minilm | 0.0096 ± 0.0010 | 0.0233 ± 0.0020 | 0.0341 ± 0.0033 | 0.0568 ± 0.0044 | 0.0905 ± 0.0058 |
| gru4rec-query-mean+minilm+shuffle | 0.0098 ± 0.0012 | 0.0251 ± 0.0015 | 0.0374 ± 0.0029 | 0.0614 ± 0.0044 | 0.0982 ± 0.0051 |

### VALID mrr

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| mf | 0.0061 ± 0.0008 | 0.0100 ± 0.0009 | 0.0117 ± 0.0009 | 0.0138 ± 0.0011 | 0.0155 ± 0.0011 |
| mf+minilm | 0.0056 ± 0.0004 | 0.0089 ± 0.0002 | 0.0103 ± 0.0003 | 0.0122 ± 0.0004 | 0.0137 ± 0.0004 |
| mf+minilm+shuffle | 0.0053 ± 0.0002 | 0.0090 ± 0.0006 | 0.0105 ± 0.0006 | 0.0126 ± 0.0007 | 0.0141 ± 0.0008 |
| lightgcn | 0.0069 ± 0.0006 | 0.0114 ± 0.0007 | 0.0134 ± 0.0008 | 0.0160 ± 0.0007 | 0.0178 ± 0.0007 |
| lightgcn+minilm | 0.0048 ± 0.0002 | 0.0079 ± 0.0005 | 0.0092 ± 0.0006 | 0.0111 ± 0.0008 | 0.0124 ± 0.0010 |
| lightgcn+minilm+shuffle | 0.0050 ± 0.0005 | 0.0080 ± 0.0005 | 0.0097 ± 0.0006 | 0.0116 ± 0.0007 | 0.0131 ± 0.0007 |
| sasrec | 0.0120 ± 0.0011 | 0.0182 ± 0.0014 | 0.0208 ± 0.0014 | 0.0235 ± 0.0014 | 0.0256 ± 0.0015 |
| sasrec-query+minilm | 0.0128 ± 0.0011 | 0.0201 ± 0.0015 | 0.0231 ± 0.0013 | 0.0265 ± 0.0014 | 0.0290 ± 0.0015 |
| sasrec-query+minilm+shuffle | 0.0137 ± 0.0022 | 0.0212 ± 0.0027 | 0.0241 ± 0.0027 | 0.0275 ± 0.0028 | 0.0298 ± 0.0029 |
| sasrec-query-mean+minilm | 0.0139 ± 0.0012 | 0.0215 ± 0.0012 | 0.0242 ± 0.0010 | 0.0274 ± 0.0011 | 0.0297 ± 0.0012 |
| sasrec-query-mean+minilm+shuffle | 0.0138 ± 0.0010 | 0.0217 ± 0.0019 | 0.0249 ± 0.0018 | 0.0283 ± 0.0017 | 0.0308 ± 0.0017 |
| gru4rec | 0.0078 ± 0.0002 | 0.0126 ± 0.0006 | 0.0148 ± 0.0008 | 0.0174 ± 0.0008 | 0.0193 ± 0.0009 |
| gru4rec-query+minilm | 0.0090 ± 0.0008 | 0.0147 ± 0.0010 | 0.0173 ± 0.0012 | 0.0202 ± 0.0014 | 0.0224 ± 0.0014 |
| gru4rec-query+minilm+shuffle | 0.0097 ± 0.0011 | 0.0162 ± 0.0020 | 0.0187 ± 0.0020 | 0.0217 ± 0.0023 | 0.0242 ± 0.0025 |
| gru4rec-query-mean+minilm | 0.0096 ± 0.0010 | 0.0154 ± 0.0014 | 0.0178 ± 0.0017 | 0.0208 ± 0.0019 | 0.0231 ± 0.0019 |
| gru4rec-query-mean+minilm+shuffle | 0.0098 ± 0.0012 | 0.0163 ± 0.0013 | 0.0190 ± 0.0016 | 0.0222 ± 0.0017 | 0.0247 ± 0.0018 |

### TEST ndcg

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| mf | 0.0051 ± 0.0001 | 0.0092 ± 0.0002 | 0.0116 ± 0.0001 | 0.0159 ± 0.0002 | 0.0218 ± 0.0002 |
| mf+minilm | 0.0040 ± 0.0005 | 0.0076 ± 0.0003 | 0.0098 ± 0.0003 | 0.0135 ± 0.0002 | 0.0186 ± 0.0004 |
| mf+minilm+shuffle | 0.0043 ± 0.0005 | 0.0083 ± 0.0004 | 0.0107 ± 0.0004 | 0.0146 ± 0.0005 | 0.0201 ± 0.0005 |
| lightgcn | 0.0060 ± 0.0003 | 0.0108 ± 0.0002 | 0.0139 ± 0.0003 | 0.0191 ± 0.0002 | 0.0255 ± 0.0002 |
| lightgcn+minilm | 0.0039 ± 0.0000 | 0.0075 ± 0.0003 | 0.0099 ± 0.0001 | 0.0136 ± 0.0003 | 0.0186 ± 0.0003 |
| lightgcn+minilm+shuffle | 0.0038 ± 0.0002 | 0.0076 ± 0.0002 | 0.0100 ± 0.0003 | 0.0136 ± 0.0004 | 0.0185 ± 0.0003 |
| sasrec | 0.0099 ± 0.0002 | 0.0177 ± 0.0004 | 0.0219 ± 0.0003 | 0.0284 ± 0.0003 | 0.0359 ± 0.0006 |
| sasrec-query+minilm | 0.0111 ± 0.0002 | 0.0206 ± 0.0006 | 0.0256 ± 0.0009 | 0.0334 ± 0.0011 | 0.0424 ± 0.0015 |
| sasrec-query+minilm+shuffle | 0.0113 ± 0.0005 | 0.0203 ± 0.0005 | 0.0252 ± 0.0003 | 0.0329 ± 0.0001 | 0.0418 ± 0.0002 |
| sasrec-query-mean+minilm | 0.0109 ± 0.0004 | 0.0192 ± 0.0005 | 0.0237 ± 0.0006 | 0.0308 ± 0.0005 | 0.0392 ± 0.0004 |
| sasrec-query-mean+minilm+shuffle | 0.0120 ± 0.0005 | 0.0205 ± 0.0006 | 0.0255 ± 0.0004 | 0.0335 ± 0.0004 | 0.0426 ± 0.0005 |
| gru4rec | 0.0067 ± 0.0003 | 0.0130 ± 0.0004 | 0.0169 ± 0.0008 | 0.0227 ± 0.0009 | 0.0299 ± 0.0009 |
| gru4rec-query+minilm | 0.0088 ± 0.0002 | 0.0163 ± 0.0002 | 0.0205 ± 0.0003 | 0.0271 ± 0.0005 | 0.0353 ± 0.0003 |
| gru4rec-query+minilm+shuffle | 0.0087 ± 0.0001 | 0.0161 ± 0.0005 | 0.0207 ± 0.0005 | 0.0279 ± 0.0006 | 0.0363 ± 0.0002 |
| gru4rec-query-mean+minilm | 0.0083 ± 0.0003 | 0.0157 ± 0.0004 | 0.0197 ± 0.0003 | 0.0264 ± 0.0003 | 0.0348 ± 0.0004 |
| gru4rec-query-mean+minilm+shuffle | 0.0097 ± 0.0007 | 0.0176 ± 0.0008 | 0.0220 ± 0.0012 | 0.0293 ± 0.0010 | 0.0383 ± 0.0014 |

### TEST recall

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| mf | 0.0051 ± 0.0001 | 0.0123 ± 0.0003 | 0.0182 ± 0.0001 | 0.0317 ± 0.0003 | 0.0553 ± 0.0008 |
| mf+minilm | 0.0040 ± 0.0005 | 0.0103 ± 0.0002 | 0.0156 ± 0.0006 | 0.0274 ± 0.0003 | 0.0476 ± 0.0011 |
| mf+minilm+shuffle | 0.0043 ± 0.0005 | 0.0114 ± 0.0002 | 0.0172 ± 0.0005 | 0.0295 ± 0.0005 | 0.0511 ± 0.0006 |
| lightgcn | 0.0060 ± 0.0003 | 0.0144 ± 0.0001 | 0.0221 ± 0.0004 | 0.0382 ± 0.0006 | 0.0641 ± 0.0003 |
| lightgcn+minilm | 0.0039 ± 0.0000 | 0.0103 ± 0.0005 | 0.0161 ± 0.0000 | 0.0278 ± 0.0008 | 0.0475 ± 0.0008 |
| lightgcn+minilm+shuffle | 0.0038 ± 0.0002 | 0.0105 ± 0.0002 | 0.0164 ± 0.0004 | 0.0277 ± 0.0007 | 0.0471 ± 0.0007 |
| sasrec | 0.0099 ± 0.0002 | 0.0236 ± 0.0007 | 0.0338 ± 0.0004 | 0.0539 ± 0.0005 | 0.0838 ± 0.0017 |
| sasrec-query+minilm | 0.0111 ± 0.0002 | 0.0277 ± 0.0011 | 0.0399 ± 0.0019 | 0.0641 ± 0.0024 | 0.1001 ± 0.0040 |
| sasrec-query+minilm+shuffle | 0.0113 ± 0.0005 | 0.0271 ± 0.0007 | 0.0390 ± 0.0010 | 0.0631 ± 0.0010 | 0.0982 ± 0.0004 |
| sasrec-query-mean+minilm | 0.0109 ± 0.0004 | 0.0255 ± 0.0007 | 0.0363 ± 0.0011 | 0.0585 ± 0.0009 | 0.0920 ± 0.0007 |
| sasrec-query-mean+minilm+shuffle | 0.0120 ± 0.0005 | 0.0269 ± 0.0006 | 0.0391 ± 0.0003 | 0.0639 ± 0.0008 | 0.0999 ± 0.0015 |
| gru4rec | 0.0067 ± 0.0003 | 0.0178 ± 0.0008 | 0.0273 ± 0.0015 | 0.0454 ± 0.0019 | 0.0742 ± 0.0021 |
| gru4rec-query+minilm | 0.0088 ± 0.0002 | 0.0220 ± 0.0005 | 0.0322 ± 0.0007 | 0.0527 ± 0.0013 | 0.0853 ± 0.0004 |
| gru4rec-query+minilm+shuffle | 0.0087 ± 0.0001 | 0.0218 ± 0.0009 | 0.0330 ± 0.0007 | 0.0554 ± 0.0014 | 0.0887 ± 0.0010 |
| gru4rec-query-mean+minilm | 0.0083 ± 0.0003 | 0.0214 ± 0.0005 | 0.0312 ± 0.0002 | 0.0522 ± 0.0011 | 0.0857 ± 0.0014 |
| gru4rec-query-mean+minilm+shuffle | 0.0097 ± 0.0007 | 0.0237 ± 0.0009 | 0.0344 ± 0.0019 | 0.0571 ± 0.0012 | 0.0929 ± 0.0028 |

### TEST mrr

| Variant | @1 | @3 | @5 | @10 | @20 |
|---|---|---|---|---|---|
| mf | 0.0051 ± 0.0001 | 0.0081 ± 0.0002 | 0.0094 ± 0.0001 | 0.0112 ± 0.0001 | 0.0128 ± 0.0001 |
| mf+minilm | 0.0040 ± 0.0005 | 0.0067 ± 0.0003 | 0.0079 ± 0.0003 | 0.0094 ± 0.0003 | 0.0107 ± 0.0003 |
| mf+minilm+shuffle | 0.0043 ± 0.0005 | 0.0073 ± 0.0004 | 0.0086 ± 0.0004 | 0.0102 ± 0.0005 | 0.0117 ± 0.0005 |
| lightgcn | 0.0060 ± 0.0003 | 0.0095 ± 0.0002 | 0.0112 ± 0.0003 | 0.0133 ± 0.0002 | 0.0151 ± 0.0002 |
| lightgcn+minilm | 0.0039 ± 0.0000 | 0.0065 ± 0.0002 | 0.0078 ± 0.0001 | 0.0094 ± 0.0001 | 0.0107 ± 0.0001 |
| lightgcn+minilm+shuffle | 0.0038 ± 0.0002 | 0.0066 ± 0.0002 | 0.0079 ± 0.0002 | 0.0094 ± 0.0003 | 0.0107 ± 0.0002 |
| sasrec | 0.0099 ± 0.0002 | 0.0157 ± 0.0003 | 0.0181 ± 0.0003 | 0.0207 ± 0.0003 | 0.0227 ± 0.0003 |
| sasrec-query+minilm | 0.0111 ± 0.0002 | 0.0181 ± 0.0005 | 0.0209 ± 0.0006 | 0.0241 ± 0.0007 | 0.0266 ± 0.0008 |
| sasrec-query+minilm+shuffle | 0.0113 ± 0.0005 | 0.0180 ± 0.0004 | 0.0207 ± 0.0002 | 0.0238 ± 0.0001 | 0.0262 ± 0.0002 |
| sasrec-query-mean+minilm | 0.0109 ± 0.0004 | 0.0170 ± 0.0004 | 0.0195 ± 0.0005 | 0.0224 ± 0.0004 | 0.0247 ± 0.0004 |
| sasrec-query-mean+minilm+shuffle | 0.0120 ± 0.0005 | 0.0183 ± 0.0006 | 0.0211 ± 0.0005 | 0.0244 ± 0.0004 | 0.0268 ± 0.0005 |
| gru4rec | 0.0067 ± 0.0003 | 0.0113 ± 0.0004 | 0.0135 ± 0.0006 | 0.0158 ± 0.0006 | 0.0178 ± 0.0006 |
| gru4rec-query+minilm | 0.0088 ± 0.0002 | 0.0144 ± 0.0001 | 0.0167 ± 0.0002 | 0.0193 ± 0.0003 | 0.0216 ± 0.0002 |
| gru4rec-query+minilm+shuffle | 0.0087 ± 0.0001 | 0.0142 ± 0.0004 | 0.0167 ± 0.0004 | 0.0197 ± 0.0005 | 0.0219 ± 0.0003 |
| gru4rec-query-mean+minilm | 0.0083 ± 0.0003 | 0.0138 ± 0.0003 | 0.0160 ± 0.0003 | 0.0187 ± 0.0002 | 0.0210 ± 0.0002 |
| gru4rec-query-mean+minilm+shuffle | 0.0097 ± 0.0007 | 0.0156 ± 0.0008 | 0.0180 ± 0.0010 | 0.0210 ± 0.0009 | 0.0234 ± 0.0010 |
