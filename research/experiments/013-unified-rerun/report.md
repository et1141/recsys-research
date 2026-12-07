# 013 — Report

TL;DR: Only MF gains clearly from the MiniLM penalty: TEST NDCG@10 +16.5% over the
baseline and +14.4% over the shuffle control. The penalty has no effect on LightGCN
and on GRU4Rec in query mode. SASRec in query mode gains a little (+6%), but the
baseline is confounded. Target mode harms both sequential models. Half of the graph
edges use neighbour reviews written after the anchor's target date, so the MF gain
is not yet free of a leakage explanation. MF with the penalty stays below plain
LightGCN.

## Results (stage 2, TEST, mean ± std over seeds 7, 123, 2024)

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

Stage 1 (VALID) gives the same order. Selected cells, epochs and the stage-1 run keys
are in [`selection.json`](selection.json).

## Findings, ranked

1. **MF: the text graph helps, and the gain is content-specific** (medium confidence).
   +16.5% over the baseline and +14.4% over the shuffle control, which has the same
   tuning budget. The gap is about 6 seed-std. The gain could still come from
   leakage (see limitations).
2. **Target mode harms both sequential models** (high confidence for λ ≥ 0.1).
   SASRec −21%, GRU4Rec −18%; shuffled profiles harm them more. λ = 0.1 was the
   smallest value tested.
3. **No effect on LightGCN or on GRU4Rec in query mode** (high confidence for this
   grid). All differences are within about 1 std. LightGCN selected λ = 0.01, the
   smallest nonzero value, so the penalty was almost off.
4. **SASRec query mode: small gain** (low–medium confidence). +6.2% over the baseline,
   about 3 std. The baseline uses dropout 0.5, the profile variants use 0.2, and
   BPR-trained SASRec is only as strong as MF.
5. **MF with the penalty stays below plain LightGCN** (−10%, high confidence).

## Do not claim

- That the gain comes from the semantic content of the reviews (open leakage path).
- That text profiles improve recommenders in general: only MF shows a clear effect.
- Statistical significance: there are 3 seeds and no per-user paired test.
- That λ values or the best λ are comparable across methods.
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
- **Per-user scores** were not saved (`--save-topk` was off), so a paired per-user
  test needs a rerun of the stage-2 cells.
- One dataset, one split, 3 seeds per stage. LightGCN GPU training is not
  bit-deterministic.

## Next experiments (ranked)

1. MF without future text: build profiles only from reviews written before a global
   time cutoff (or before the anchor's target date). Does the +14% over shuffle
   survive?
2. Per-user paired test of mf+minilm vs shuffle (rerun stage 2 with `--save-topk`).
   Is the gain significant per user, and is it larger for users with short histories?
3. Wider MF baseline grid (lr < 1e-3, larger l2), plus a penalty on a collaborative
   user-kNN graph as a control. Does text add anything beyond the collaborative signal?
4. A second dataset with the corrected profiles.

## Reproduction

- Code: branch `feat/unified-pipeline`; stage 1 at 9bd5571, stage 2 at 70b0889.
- Commands (cymes, lab queue): see [Training and experiments](../../../docs/training.md).
  `recsysup exp run spec.toml --executor queue`, `recsysup exp select spec.toml`,
  `recsysup exp run spec.toml --stage 2 --executor queue`.
- W&B: project `recsysup`, group `013-unified-rerun`; filter `stage = 2`,
  `job_type = train`, group by `variant`.
- Run records: `/Ziob/333490/recsys-runs/013-unified-rerun/<run_key>/record.json`.
