# 013 agent state

## Progress

- 2026-12-07: spec written; first full experiment of the unified pipeline.
  Executor: lab queue (`--executor queue`, RTX 3060 hosts). Researcher authorized
  laptop/lab runs and the W&B report on 2026-12-06/07.
- 2026-12-07: smoke of all 78 cells (1 epoch, seed 0) on the lab queue: 78/78 finished.
- 2026-12-07: stage 1, 234/234 runs finished at commit 9bd5571 (queue jobs 185–418),
  0 truncated. Selection committed in 70b0889.
- 2026-12-07: stage 2, 48/48 runs finished at commit 70b0889 (queue jobs 419–466).
  W&B: group `013-unified-rerun`, 48 stage-2 runs with `done = true`.
  Local records: `/Ziob/333490/recsys-runs/013-unified-rerun/<run_key>/record.json`.

## Decisions

- 2026-12-07: grid chosen by the agent as a first pass (researcher to revise):
  λ ∈ {0.01, 0.1, 1} (MF, LightGCN) and {0.1, 1} (sequential); one regularization
  axis per method (MF: learning_rate × l2; LightGCN: reg_weight; SASRec:
  hidden_dropout_prob; GRU4Rec: dropout_prob). Other values are RecBole defaults
  (logged as `hparams.*`).
- The λ scale is not comparable across methods; compare `train/profile_loss`.
- 2026-12-07: evaluation batch raised from RecBole's 4096 scores (1 user per batch)
  to 2^22 scores (9bd5571) before stage 1; metrics bit-identical on a laptop check
  (MF, 2 epochs, VALID NDCG@10 0.005098000163 both ways).

## Known issues

- Baselines get fewer tuned cells than profile variants (λ axis). Several selected
  baseline cells sit at a grid edge (MF lr 1e-3, LightGCN reg 1e-5, SASRec dropout 0.5).
- `future_leakage/edges` ≈ 0.54 (stage 1) and 0.496 (stage 2) for MiniLM and shuffled
  graphs alike: neighbour profiles often include reviews from on/after the anchor's
  target date. Read profile gains together with the shuffle control.

## Reviews

- 2026-12-07: fresh subagent ranked the findings and listed overreach risks from the
  stage-1/2 tables (no code access). Integrated into `report.md`. Its check request
  "own profile contains own VALID/TEST review" is ruled out by code: `build_graph`
  reads only `stage.train` (graph.py).
