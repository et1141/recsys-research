# 013 — Report

TL;DR: The MiniLM penalty beats the shuffle control for MF (TEST NDCG@10 +14.4%;
+16.5% over the baseline) and for SASRec in query mode (+16.0%; +6.2% over the
baseline). It has no measurable effect on LightGCN and on GRU4Rec in query mode, and
target mode harms both sequential models. For sequential models, the grid tested only
strong penalties: every sequential profile variant selected λ = 0.1, the smallest
value tested, and the penalty pulls toward one sampled neighbour, not the neighbour
mean. Smaller λ and the mean form are open. Half of the graph edges use neighbour
reviews written after the anchor's target date, so no gain is yet free of a leakage
explanation. MF with the penalty stays below plain LightGCN.

## Results (stage 2, TEST, mean ± std over seeds 7, 123, 2024)

Std is the sample std (ddof = 1). Per-seed values: [`results-stage2.csv`](results-stage2.csv)
(exported from W&B on 2026-12-07: 48 runs, one per stage-2 run key, all done, commit
70b0889, clean tree).

| Variant | NDCG@10 | Recall@10 | MRR@10 | NDCG@20 | Δ NDCG@10 vs baseline |
|---|---|---|---|---|---|
| mf | 0.0272 ± 0.0004 | 0.0514 ± 0.0013 | 0.0199 ± 0.0002 | 0.0342 ± 0.0005 | — |
| mf+minilm | **0.0317 ± 0.0007** | **0.0606 ± 0.0005** | **0.0230 ± 0.0009** | **0.0398 ± 0.0006** | +16.5% |
| mf+minilm+shuffle | 0.0277 ± 0.0003 | 0.0539 ± 0.0012 | 0.0198 ± 0.0002 | 0.0351 ± 0.0003 | +1.8% |
| lightgcn | 0.0352 ± 0.0005 | 0.0666 ± 0.0001 | 0.0257 ± 0.0006 | 0.0437 ± 0.0004 | — |
| lightgcn+minilm | 0.0353 ± 0.0002 | 0.0669 ± 0.0005 | 0.0257 ± 0.0004 | 0.0442 ± 0.0003 | +0.3% |
| lightgcn+minilm+shuffle | 0.0350 ± 0.0001 | 0.0664 ± 0.0007 | 0.0255 ± 0.0003 | 0.0438 ± 0.0001 | −0.6% |
| sasrec | 0.0273 ± 0.0004 | 0.0523 ± 0.0008 | 0.0198 ± 0.0003 | 0.0345 ± 0.0002 | — |
| sasrec-query+minilm | 0.0290 ± 0.0006 | 0.0564 ± 0.0009 | 0.0208 ± 0.0006 | 0.0370 ± 0.0005 | +6.2% |
| sasrec-query+minilm+shuffle | 0.0250 ± 0.0007 | 0.0489 ± 0.0009 | 0.0178 ± 0.0007 | 0.0322 ± 0.0008 | −8.4% |
| sasrec-target+minilm | 0.0216 ± 0.0001 | 0.0428 ± 0.0008 | 0.0153 ± 0.0001 | 0.0288 ± 0.0002 | −20.9% |
| sasrec-target+minilm+shuffle | 0.0163 ± 0.0002 | 0.0331 ± 0.0011 | 0.0112 ± 0.0002 | 0.0218 ± 0.0003 | −40.3% |
| gru4rec | 0.0203 ± 0.0007 | 0.0398 ± 0.0018 | 0.0144 ± 0.0007 | 0.0263 ± 0.0007 | — |
| gru4rec-query+minilm | 0.0200 ± 0.0008 | 0.0401 ± 0.0009 | 0.0140 ± 0.0008 | 0.0262 ± 0.0007 | −1.5% |
| gru4rec-query+minilm+shuffle | 0.0199 ± 0.0005 | 0.0403 ± 0.0011 | 0.0138 ± 0.0003 | 0.0261 ± 0.0003 | −2.0% |
| gru4rec-target+minilm | 0.0167 ± 0.0000 | 0.0355 ± 0.0010 | 0.0111 ± 0.0003 | 0.0225 ± 0.0004 | −17.7% |
| gru4rec-target+minilm+shuffle | 0.0144 ± 0.0002 | 0.0294 ± 0.0004 | 0.0099 ± 0.0003 | 0.0198 ± 0.0001 | −29.1% |

Stage 1 (VALID) gives the same order, except GRU4Rec in query mode: +7.8% over the
baseline on VALID, −1.5% on TEST. The VALID gain comes from one seed (best epoch 101;
the other two seeds equal the baseline). Selected cells, epochs and the stage-1 run keys
are in [`selection.json`](selection.json). All metrics, VALID and TEST: see the appendix.

## Figures

Made by [`figures/plot.py`](figures/plot.py) from the W&B runs.

![Stage 1: VALID NDCG@10 against the penalty weight λ, per method](figures/lambda.png)

Stage 1, per λ the best cell over the other grid axes. The shuffle control drops to a
common floor (≈ 0.0173) at λ = 1 for every method. This floor is the level of a
popularity ranking (0.0170); our hypothesis is that a strong penalty forces connected
users to share one vector and so removes personalisation
([popularity-collapse.md](popularity-collapse.md)).

![Stage 1: VALID NDCG@10 of the selected cells](figures/valid.png)

![Stage 2: TEST NDCG@10, baseline vs MiniLM vs shuffled profiles](figures/test.png)

## Penalty forms

The two method families use different penalties, so λ values and effect sizes are
not comparable across them.

| | MF, LightGCN | SASRec, GRU4Rec |
|---|---|---|
| Pull target | weighted mean of the 20 neighbours | one sampled neighbour per row |
| Distance | squared L2, sum over dimensions | squared L2, mean over dimensions (÷ 64) |
| Average | over unique users in the batch | over training rows |
| Minimum | 0 at the neighbour mean | above 0 at the neighbour mean (neighbour spread) |
| Pulled vectors | user embeddings (LightGCN: after propagation) | sequence outputs of the model |

A gain over the shuffle control shows that the penalty helps that method. Comparing
gains across methods (MF +14.4%, SASRec +16.0%) does not show which method it helps
more.

## Findings, ranked

1. **MF: the text graph helps, and the gain is content-specific** (medium confidence).
   +16.5% over the baseline and +14.4% over the shuffle control, which has the same
   tuning budget. The gap is about 6 seed-std. The gain could still come from
   leakage (see limitations).
2. **SASRec query mode: the text graph helps** (medium confidence). +16.0% over the
   shuffle control, which selected the same settings (λ = 0.1, dropout 0.2); the gap
   is about 6 seed-std. Over the baseline only +6.2% (about 3 std); the baseline
   selected dropout 0.5. BPR-trained SASRec is only as strong as MF.
3. **Sequential penalties were tested only at the strong end** (high confidence for
   the gap). All eight sequential profile variants selected λ = 0.1, the smallest
   nonzero value in the grid {0, 0.1, 1}; 007 used λ = 0.01. The sequential penalty
   pulls each training row toward one sampled neighbour; MF and LightGCN pull toward
   the weighted neighbour mean. Findings 4 and 5 hold for this setting only.
4. **Target mode harms both sequential models at λ ≥ 0.1** (high confidence for this
   setting). SASRec −21%, GRU4Rec −18%; shuffled profiles harm them more.
5. **No measurable effect on LightGCN or on GRU4Rec in query mode** (this grid).
   TEST differences are within about 1 std. With 3 seeds this rules out only effects
   larger than about 3% (LightGCN) and 8% (GRU4Rec). LightGCN selected λ = 0.01, the
   smallest nonzero value, so the penalty was almost off.
6. **MF with the penalty stays below plain LightGCN** (−10%, high confidence).

## Do not claim

- That the gain comes from the semantic content of the reviews (open leakage path).
- That text profiles improve recommenders in general: MF and SASRec in query mode
  gain, on one dataset.
- That the penalty does not work for sequential models or LightGCN: small λ (below
  0.1 for sequential models) and the neighbour-mean form were not tested.
- Statistical significance: there are 3 seeds and no per-user paired test.
- That λ values, the best λ or effect sizes are comparable across method families
  (see Penalty forms).
- That the earlier experiments (007–012) are confirmed. Their larger SASRec and
  LightGCN gains did not reproduce under this protocol; this rerun replaces them.
- Results for CE-trained sequential models, other datasets or temporal splits.

## Limitations

- **Leakage.** Each user's own profile uses only the stage's training reviews, so the
  user's own target review is never in the profile. But 49.6% of the graph edges link
  to a neighbour whose profile contains a review written on or after the anchor's
  target date (`future_leakage/edges`; shuffle graphs: same share). Leave-last-two
  also trains every model on other users' later interactions, so a part of this
  leakage is shared by all variants.
- **Tuning budget.** Baselines get 2–4 cells, profile variants 4–12 (the λ axis).
  Several selected baselines sit at a grid edge: MF lr 1e-3, LightGCN reg 1e-5,
  SASRec dropout 0.5.
- **Sequential grid.** λ ∈ {0.1, 1} only, and every sequential profile variant
  selected 0.1, the grid edge. Only the one-sampled-neighbour form was tested (see
  Penalty forms).
- **Per-user scores** were not saved (`--save-topk` was off), so a paired per-user
  test needs a rerun of the stage-2 cells.
- One dataset, one split, 3 seeds per stage. LightGCN GPU training is not
  bit-deterministic.

## Next experiments (ranked)

1. MF without future text: build profiles only from reviews written before a global
   time cutoff (or before the anchor's target date). Does the +14% over shuffle
   survive?
2. Sequential penalties at small weights: SASRec and GRU4Rec in query mode,
   λ ∈ {0.003, 0.01, 0.03}, neighbour mean vs one sampled neighbour, shuffle control,
   5 seeds. Does the SASRec gain grow, and does GRU4Rec gain at small λ?
   The mean form needs the outputs of all 20 neighbours, up to 20× more penalty
   forward passes. Open: encode neighbours once per batch for unique users, or cache
   their outputs and refresh them once per epoch (stale vectors).
3. Per-user paired test of mf+minilm vs shuffle (rerun stage 2 with `--save-topk`).
   Is the gain significant per user, and is it larger for users with short histories?
4. Wider MF baseline grid (lr < 1e-3, larger l2), plus a penalty on a collaborative
   user-kNN graph as a control. Does text add anything beyond the collaborative signal?
5. A second dataset with the corrected profiles.

## Reproduction

- Code: branch `feat/unified-pipeline`; stage 1 at 9bd5571, stage 2 at 70b0889.
- Commands (cymes, lab queue): see [Training and experiments](../../../docs/training.md).
  `recsysup exp run spec.toml --executor queue`, `recsysup exp select spec.toml`,
  `recsysup exp run spec.toml --stage 2 --executor queue`.
- W&B: project `recsysup`, group `013-unified-rerun`; filter `stage = 2`,
  `job_type = train`, group by `variant`.
- Run records: `/Ziob/333490/recsys-runs/013-unified-rerun/<run_key>/record.json`.

## Appendix: all metrics

Mean ± std over 3 seeds. VALID: stage 1, selected cell, seeds 0, 1, 42. These values are
biased upward, because the cell was selected on them. TEST: stage 2, seeds 7, 123, 2024.
Hit rate equals recall here, because each user has one target item, so it is not shown.
NDCG@1 was not computed: the protocol uses k = 5, 10, 20.

### VALID ndcg

| Variant | @5 | @10 | @20 |
|---|---|---|---|
| mf | 0.0202 ± 0.0006 | 0.0263 ± 0.0005 | 0.0333 ± 0.0005 |
| mf+minilm | 0.0242 ± 0.0004 | 0.0321 ± 0.0002 | 0.0407 ± 0.0001 |
| mf+minilm+shuffle | 0.0207 ± 0.0002 | 0.0278 ± 0.0004 | 0.0354 ± 0.0004 |
| lightgcn | 0.0284 ± 0.0002 | 0.0367 ± 0.0000 | 0.0456 ± 0.0004 |
| lightgcn+minilm | 0.0284 ± 0.0002 | 0.0373 ± 0.0001 | 0.0467 ± 0.0003 |
| lightgcn+minilm+shuffle | 0.0277 ± 0.0009 | 0.0366 ± 0.0009 | 0.0453 ± 0.0006 |
| sasrec | 0.0214 ± 0.0002 | 0.0281 ± 0.0001 | 0.0353 ± 0.0004 |
| sasrec-query+minilm | 0.0228 ± 0.0004 | 0.0306 ± 0.0004 | 0.0387 ± 0.0002 |
| sasrec-query+minilm+shuffle | 0.0200 ± 0.0001 | 0.0268 ± 0.0003 | 0.0345 ± 0.0004 |
| sasrec-target+minilm | 0.0194 ± 0.0004 | 0.0255 ± 0.0002 | 0.0328 ± 0.0001 |
| sasrec-target+minilm+shuffle | 0.0146 ± 0.0004 | 0.0196 ± 0.0006 | 0.0253 ± 0.0007 |
| gru4rec | 0.0159 ± 0.0005 | 0.0214 ± 0.0004 | 0.0280 ± 0.0006 |
| gru4rec-query+minilm | 0.0170 ± 0.0024 | 0.0231 ± 0.0030 | 0.0298 ± 0.0030 |
| gru4rec-query+minilm+shuffle | 0.0157 ± 0.0006 | 0.0216 ± 0.0007 | 0.0281 ± 0.0006 |
| gru4rec-target+minilm | 0.0140 ± 0.0013 | 0.0196 ± 0.0015 | 0.0260 ± 0.0018 |
| gru4rec-target+minilm+shuffle | 0.0126 ± 0.0002 | 0.0175 ± 0.0004 | 0.0229 ± 0.0006 |

### VALID recall

| Variant | @5 | @10 | @20 |
|---|---|---|---|
| mf | 0.0312 ± 0.0008 | 0.0502 ± 0.0005 | 0.0781 ± 0.0004 |
| mf+minilm | 0.0377 ± 0.0003 | 0.0624 ± 0.0011 | 0.0966 ± 0.0005 |
| mf+minilm+shuffle | 0.0318 ± 0.0003 | 0.0540 ± 0.0006 | 0.0842 ± 0.0007 |
| lightgcn | 0.0441 ± 0.0004 | 0.0702 ± 0.0003 | 0.1056 ± 0.0013 |
| lightgcn+minilm | 0.0443 ± 0.0006 | 0.0719 ± 0.0004 | 0.1093 ± 0.0009 |
| lightgcn+minilm+shuffle | 0.0433 ± 0.0013 | 0.0711 ± 0.0014 | 0.1057 ± 0.0001 |
| sasrec | 0.0336 ± 0.0006 | 0.0544 ± 0.0003 | 0.0835 ± 0.0015 |
| sasrec-query+minilm | 0.0364 ± 0.0006 | 0.0606 ± 0.0010 | 0.0930 ± 0.0015 |
| sasrec-query+minilm+shuffle | 0.0320 ± 0.0004 | 0.0532 ± 0.0011 | 0.0836 ± 0.0013 |
| sasrec-target+minilm | 0.0307 ± 0.0009 | 0.0496 ± 0.0002 | 0.0788 ± 0.0004 |
| sasrec-target+minilm+shuffle | 0.0232 ± 0.0006 | 0.0388 ± 0.0009 | 0.0616 ± 0.0016 |
| gru4rec | 0.0254 ± 0.0004 | 0.0428 ± 0.0002 | 0.0688 ± 0.0016 |
| gru4rec-query+minilm | 0.0272 ± 0.0042 | 0.0464 ± 0.0061 | 0.0733 ± 0.0060 |
| gru4rec-query+minilm+shuffle | 0.0253 ± 0.0012 | 0.0437 ± 0.0016 | 0.0697 ± 0.0011 |
| gru4rec-target+minilm | 0.0220 ± 0.0021 | 0.0395 ± 0.0027 | 0.0652 ± 0.0039 |
| gru4rec-target+minilm+shuffle | 0.0195 ± 0.0004 | 0.0349 ± 0.0011 | 0.0563 ± 0.0017 |

### VALID mrr

| Variant | @5 | @10 | @20 |
|---|---|---|---|
| mf | 0.0166 ± 0.0005 | 0.0191 ± 0.0005 | 0.0210 ± 0.0005 |
| mf+minilm | 0.0198 ± 0.0005 | 0.0230 ± 0.0003 | 0.0254 ± 0.0003 |
| mf+minilm+shuffle | 0.0170 ± 0.0003 | 0.0199 ± 0.0004 | 0.0220 ± 0.0004 |
| lightgcn | 0.0232 ± 0.0002 | 0.0266 ± 0.0001 | 0.0291 ± 0.0002 |
| lightgcn+minilm | 0.0233 ± 0.0001 | 0.0269 ± 0.0001 | 0.0295 ± 0.0001 |
| lightgcn+minilm+shuffle | 0.0226 ± 0.0008 | 0.0262 ± 0.0008 | 0.0286 ± 0.0007 |
| sasrec | 0.0174 ± 0.0001 | 0.0201 ± 0.0001 | 0.0221 ± 0.0001 |
| sasrec-query+minilm | 0.0184 ± 0.0005 | 0.0216 ± 0.0004 | 0.0237 ± 0.0004 |
| sasrec-query+minilm+shuffle | 0.0161 ± 0.0001 | 0.0189 ± 0.0002 | 0.0210 ± 0.0002 |
| sasrec-target+minilm | 0.0157 ± 0.0002 | 0.0182 ± 0.0002 | 0.0202 ± 0.0001 |
| sasrec-target+minilm+shuffle | 0.0118 ± 0.0004 | 0.0138 ± 0.0005 | 0.0154 ± 0.0005 |
| gru4rec | 0.0127 ± 0.0006 | 0.0150 ± 0.0005 | 0.0168 ± 0.0006 |
| gru4rec-query+minilm | 0.0136 ± 0.0018 | 0.0161 ± 0.0021 | 0.0179 ± 0.0021 |
| gru4rec-query+minilm+shuffle | 0.0126 ± 0.0004 | 0.0150 ± 0.0005 | 0.0167 ± 0.0005 |
| gru4rec-target+minilm | 0.0114 ± 0.0011 | 0.0137 ± 0.0012 | 0.0154 ± 0.0013 |
| gru4rec-target+minilm+shuffle | 0.0103 ± 0.0001 | 0.0123 ± 0.0002 | 0.0138 ± 0.0002 |

### TEST ndcg

| Variant | @5 | @10 | @20 |
|---|---|---|---|
| mf | 0.0210 ± 0.0004 | 0.0272 ± 0.0004 | 0.0342 ± 0.0005 |
| mf+minilm | 0.0242 ± 0.0010 | 0.0317 ± 0.0007 | 0.0398 ± 0.0006 |
| mf+minilm+shuffle | 0.0209 ± 0.0003 | 0.0277 ± 0.0003 | 0.0351 ± 0.0003 |
| lightgcn | 0.0273 ± 0.0006 | 0.0352 ± 0.0005 | 0.0437 ± 0.0004 |
| lightgcn+minilm | 0.0274 ± 0.0004 | 0.0353 ± 0.0002 | 0.0442 ± 0.0003 |
| lightgcn+minilm+shuffle | 0.0272 ± 0.0005 | 0.0350 ± 0.0001 | 0.0438 ± 0.0001 |
| sasrec | 0.0209 ± 0.0000 | 0.0273 ± 0.0004 | 0.0345 ± 0.0002 |
| sasrec-query+minilm | 0.0218 ± 0.0007 | 0.0290 ± 0.0006 | 0.0370 ± 0.0005 |
| sasrec-query+minilm+shuffle | 0.0187 ± 0.0005 | 0.0250 ± 0.0007 | 0.0322 ± 0.0008 |
| sasrec-target+minilm | 0.0163 ± 0.0003 | 0.0216 ± 0.0001 | 0.0288 ± 0.0002 |
| sasrec-target+minilm+shuffle | 0.0120 ± 0.0003 | 0.0163 ± 0.0002 | 0.0218 ± 0.0003 |
| gru4rec | 0.0153 ± 0.0006 | 0.0203 ± 0.0007 | 0.0263 ± 0.0007 |
| gru4rec-query+minilm | 0.0145 ± 0.0008 | 0.0200 ± 0.0008 | 0.0262 ± 0.0007 |
| gru4rec-query+minilm+shuffle | 0.0143 ± 0.0004 | 0.0199 ± 0.0005 | 0.0261 ± 0.0003 |
| gru4rec-target+minilm | 0.0116 ± 0.0010 | 0.0167 ± 0.0000 | 0.0225 ± 0.0004 |
| gru4rec-target+minilm+shuffle | 0.0101 ± 0.0003 | 0.0144 ± 0.0002 | 0.0198 ± 0.0001 |

### TEST recall

| Variant | @5 | @10 | @20 |
|---|---|---|---|
| mf | 0.0322 ± 0.0009 | 0.0514 ± 0.0013 | 0.0794 ± 0.0015 |
| mf+minilm | 0.0374 ± 0.0008 | 0.0606 ± 0.0005 | 0.0930 ± 0.0007 |
| mf+minilm+shuffle | 0.0326 ± 0.0011 | 0.0539 ± 0.0012 | 0.0832 ± 0.0016 |
| lightgcn | 0.0422 ± 0.0005 | 0.0666 ± 0.0001 | 0.1005 ± 0.0011 |
| lightgcn+minilm | 0.0424 ± 0.0002 | 0.0669 ± 0.0005 | 0.1024 ± 0.0014 |
| lightgcn+minilm+shuffle | 0.0422 ± 0.0008 | 0.0664 ± 0.0007 | 0.1013 ± 0.0005 |
| sasrec | 0.0324 ± 0.0004 | 0.0523 ± 0.0008 | 0.0808 ± 0.0005 |
| sasrec-query+minilm | 0.0340 ± 0.0011 | 0.0564 ± 0.0009 | 0.0883 ± 0.0006 |
| sasrec-query+minilm+shuffle | 0.0293 ± 0.0003 | 0.0489 ± 0.0009 | 0.0777 ± 0.0013 |
| sasrec-target+minilm | 0.0260 ± 0.0008 | 0.0428 ± 0.0008 | 0.0714 ± 0.0013 |
| sasrec-target+minilm+shuffle | 0.0198 ± 0.0005 | 0.0331 ± 0.0011 | 0.0550 ± 0.0009 |
| gru4rec | 0.0242 ± 0.0006 | 0.0398 ± 0.0018 | 0.0637 ± 0.0006 |
| gru4rec-query+minilm | 0.0229 ± 0.0009 | 0.0401 ± 0.0009 | 0.0649 ± 0.0005 |
| gru4rec-query+minilm+shuffle | 0.0228 ± 0.0008 | 0.0403 ± 0.0011 | 0.0651 ± 0.0003 |
| gru4rec-target+minilm | 0.0195 ± 0.0020 | 0.0355 ± 0.0010 | 0.0585 ± 0.0003 |
| gru4rec-target+minilm+shuffle | 0.0161 ± 0.0007 | 0.0294 ± 0.0004 | 0.0509 ± 0.0005 |

### TEST mrr

| Variant | @5 | @10 | @20 |
|---|---|---|---|
| mf | 0.0174 ± 0.0003 | 0.0199 ± 0.0002 | 0.0218 ± 0.0002 |
| mf+minilm | 0.0199 ± 0.0010 | 0.0230 ± 0.0009 | 0.0252 ± 0.0009 |
| mf+minilm+shuffle | 0.0171 ± 0.0000 | 0.0198 ± 0.0002 | 0.0218 ± 0.0001 |
| lightgcn | 0.0225 ± 0.0007 | 0.0257 ± 0.0006 | 0.0280 ± 0.0006 |
| lightgcn+minilm | 0.0225 ± 0.0005 | 0.0257 ± 0.0004 | 0.0281 ± 0.0004 |
| lightgcn+minilm+shuffle | 0.0223 ± 0.0004 | 0.0255 ± 0.0003 | 0.0279 ± 0.0003 |
| sasrec | 0.0172 ± 0.0001 | 0.0198 ± 0.0003 | 0.0217 ± 0.0002 |
| sasrec-query+minilm | 0.0179 ± 0.0006 | 0.0208 ± 0.0006 | 0.0230 ± 0.0005 |
| sasrec-query+minilm+shuffle | 0.0152 ± 0.0006 | 0.0178 ± 0.0007 | 0.0197 ± 0.0007 |
| sasrec-target+minilm | 0.0131 ± 0.0003 | 0.0153 ± 0.0001 | 0.0172 ± 0.0001 |
| sasrec-target+minilm+shuffle | 0.0095 ± 0.0003 | 0.0112 ± 0.0002 | 0.0127 ± 0.0003 |
| gru4rec | 0.0124 ± 0.0007 | 0.0144 ± 0.0007 | 0.0161 ± 0.0007 |
| gru4rec-query+minilm | 0.0117 ± 0.0008 | 0.0140 ± 0.0008 | 0.0157 ± 0.0008 |
| gru4rec-query+minilm+shuffle | 0.0115 ± 0.0003 | 0.0138 ± 0.0003 | 0.0155 ± 0.0003 |
| gru4rec-target+minilm | 0.0090 ± 0.0007 | 0.0111 ± 0.0003 | 0.0127 ± 0.0004 |
| gru4rec-target+minilm+shuffle | 0.0082 ± 0.0003 | 0.0099 ± 0.0003 | 0.0114 ± 0.0002 |
