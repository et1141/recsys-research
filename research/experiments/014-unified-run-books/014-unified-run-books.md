---
status: done
---

# 014 — Unified run on Amazon Books

TL;DR: On a larger category (Amazon Books), does the MiniLM text-profile penalty
still help MF, and does it now help LightGCN, SASRec and GRU4Rec? Same protocol as
[013](../013-unified-rerun/013-unified-rerun.md), with the open sequential-model
questions from 013 added.

## Why

- Supervisor task (update 3): on bigger categories, check (a) whether MF still
  improves and (b) whether the other models still do not.
- Main interest: sequential and graph models (SASRec, GRU4Rec, LightGCN), not MF only.
- 013 tested sequential models only at λ ≥ 0.1, with one sampled neighbour.

## Steps

- Data: a new Amazon Books 2018 subset with a proper k-core on users and items,
  larger than Instruments. Existing Books data cannot train these models:
  MemoryCD Books has 323 users; the 009 Books sample has 97.6% of items with
  fewer than 5 interactions.
- Profiles: MiniLM (as in 013) and its shuffle control. JEV features come later.
- Variants per method: baseline (λ = 0), `+minilm`, `+minilm+shuffle`.
- Sequential models (query mode only; 013 showed that target mode harms):
  - λ ∈ {0.003, 0.01, 0.03, 0.1} (small weights plus 0.1 for overlap with 013);
  - `query-mean` vs `query`: `query-mean` pulls the anchor query toward the
    weighted mean of all k = 20 neighbours' queries cached once per epoch
    (`start_epoch`) in `eval()` mode with stop-gradient (anchor-only pull),
    whereas `query` pulls toward one sampled neighbour per training row in
    `train()` mode with two-sided gradients. Any gap between the two variants
    reflects these bundled differences, not mean vs single-sample alone.
- Stage 1 on VALID, selection, stage 2 on TEST, as in 013.
- Metrics: as in 013, plus NDCG@1 and NDCG@3. Save the TEST rankings of stage 2
  (top-k per user) for debugging and per-user tests.
- Compute: lab PCs through the queue. The two RTX 3090 cards are not used.

## TODO

- [x] Choose the subset (k-core, size) and register the dataset in `docs/datasets.md`.
- [x] Prepare the split on `/Ziob` and pin the manifest.
- [x] MiniLM embeddings on the lab PCs.
- [x] Code: NDCG@1/@3, saved TEST rankings, neighbour-mean penalty for sequential models.
- [x] Independent review of the code changes.
- [x] `spec.toml`, smoke run, stage 1, selection, stage 2.
- [x] Report: per method, baseline vs `+minilm` vs `+minilm+shuffle` on TEST;
      mean vs sampled neighbour; λ curve.

## Done when

- All stage-1 and stage-2 runs are done in W&B (group `014-unified-run-books`).
- `report.md` answers the TL;DR question, with the comparison to 013.

## Result

See [report](report.md). On Amazon Books 10-core (`books-2018-l2o-v1`, 569,550 rows),
MiniLM profiles give **zero semantic gain** over the shuffled-profile control across
all four methods (and significantly hurt in 3 of 6 pairs on TEST NDCG@10, `N = 22,859`).
Small λ strongly boosts SASRec (+17.7% / +18.0%) and GRU4Rec (+19.5% / +29.5%) over
unpenalized baselines, but shuffled neighbours match or beat real MiniLM profiles,
pointing to non-semantic query-space regularization. MF (−15.0%) and LightGCN (−28.5%)
degrade at λ ≥ 0.01.
