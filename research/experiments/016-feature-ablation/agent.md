# 016 agent state

## Progress

- 2026-12-09: ticket, spec and feature profiles written. Researcher chose phase A
  only (feature value and ablation); Flash vs Clef 27B is a later experiment.
  Executor: lab queue (RTX 3060), as requested by the researcher.
- 2026-12-09: feature tables exported on lab03 from the central store; sha256 pinned
  in 6456bbc (mixed18 0f7d79ce…, noul30 244bb155…). Smoke skipped on the
  researcher's instruction (pipeline tested in 013/014).
- 2026-12-09: stage 1, 336/336 runs finished at 6456bbc (queue jobs 1171–1506),
  0 truncated. Selection committed in 15020ba.
- 2026-12-09: stage 2, 30/30 runs finished at 15020ba. Local records:
  `/Ziob/333490/recsys-runs/016-feature-ablation/<run_key>/record.json`; CSV exports
  `results-stage1.csv`, `results-stage2.csv`; report written.
- Next: researcher decides on phase 2 (see report, "Implications for phase 2").

## Protocol

- Split `instruments-2018-l2o-v1`: 20,146 users, 8,919 items, 124,889 TRAIN rows.
- Seeds 0, 1, 42 (stage 1), 7, 123, 2024 (stage 2). Grid as 013 for MF:
  lr {1e-3, 1e-2} × l2 {0, 1e-4} × λ {0, 0.01, 0.1, 1}, 300 epochs, early stopping
  on VALID NDCG@10.
- Feature tables (exported from the central store,
  `lab03:/var/tmp/i333490/central/features.sqlite`, store dataset
  `amazon-instruments-009-reviews-v1`):
  - `mixed18`: recipe `b002ba05498e4f2b4febda73070cd28537e0d023739a17c283d9106c55478c40`,
    model `clef-flash-q4km-llama-b12676-v1`, 18 questions per request.
  - `noul30`: recipe `25858024989be65b3aa35ff93572e845717a8548130b9df675d930302599e192`,
    model `clef-flash-q4km-b12676-ctx6144-rtx3080-legacy009-v1` (legacy import),
    30 questions per request.

## Decisions

- 2026-12-09 (agent): profile settings for the feature profiles: graph k = 20,
  similarity weighting (as MiniLM in 013); score/choice distribution means;
  `per_type` similarity for score/choice tables, cosine for NOUL; choice
  `unknown_gate = true`, because most demographic answers are `unknown` and would
  otherwise make users look similar. NOUL: window max, user mean.
- 2026-12-09 (agent): the 23-feature Instruments extension (recipe 8a2f4c5e…) is not
  used: its definitions are not in `configs/features`. Add them if phase 2 needs them.
- 2026-12-09 (agent): `f18` and `n30` are separate profiles; a profile reads one
  feature table, so the two extractions cannot be combined without a code change.

## Known issues

- Phase 2 (greedy single-feature selection) needs one profile per feature set. The
  shared registry would need dozens of entries per round; needs a decision
  (spec-local profiles vs registry entries) before phase 2.
- Leakage caveat from 013 applies: graph edges can use neighbour reviews written
  after the anchor's target date.
