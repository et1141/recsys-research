# 013 agent state

## Progress

- 2026-12-07: spec written; first full experiment of the unified pipeline.
  Executor: lab queue (`--executor queue`, RTX 3060 hosts). Researcher authorized
  laptop/lab runs and the W&B report on 2026-12-06/07.

## Decisions

- 2026-12-07: grid chosen by the agent as a first pass (researcher to revise):
  λ ∈ {0.01, 0.1, 1} (MF, LightGCN) and {0.1, 1} (sequential); one regularization
  axis per method (MF: learning_rate × l2; LightGCN: reg_weight; SASRec:
  hidden_dropout_prob; GRU4Rec: dropout_prob). Other values are RecBole defaults
  (logged as `hparams.*`).
- The λ scale is not comparable across methods; compare `train/profile_loss`.

## Known issues

- `future_leakage/edges` ≈ 0.54 for MiniLM graphs on this split (stage 1, laptop
  check): neighbour profiles often include reviews from on/after the anchor's
  target date. Read profile gains together with the shuffle control.
