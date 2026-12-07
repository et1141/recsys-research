---
status: done
---

# 013 — Unified rerun: profile penalty across four methods

TL;DR: Does a MiniLM text-profile neighbour penalty improve MF, LightGCN, SASRec
and GRU4Rec on one shared split, beyond a shuffled-profile control?

## Steps

- Data: Amazon Instruments 2018, split `instruments-2018-l2o-v1` (leave-last-two).
- Variants per method: baseline (λ = 0), `+minilm`, `+minilm+shuffle`.
  Sequential models: penalty modes `query` and `target` are separate variants.
- Stage 1: grid in `spec.toml`, seeds 0, 1, 42, early stopping on VALID NDCG@10.
- Selection: best cell per variant by mean VALID NDCG@10.
- Stage 2: refit selected cells on TRAIN+VALID, seeds 7, 123, 2024; TEST once.
- Metrics: NDCG, Recall, Hit, MRR at 5/10/20; future-leakage share of the graph.

## Done when

- All stage-1 and stage-2 runs are done in W&B (group `013-unified-rerun`).
- Report in W&B: per method, baseline vs `+minilm` vs `+minilm+shuffle` on TEST.

## Result

See [report](report.md). MF and SASRec (query mode) beat the shuffle control on TEST
NDCG@10 (+14.4%, +16.0%). Sequential models were tested only at λ ≥ 0.1 with one
sampled neighbour. Open question: leakage from future neighbour reviews.
