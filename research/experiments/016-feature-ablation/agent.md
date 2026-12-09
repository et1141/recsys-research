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
- 2026-12-09: researcher chose (1) a neighbour-graph overlap diagnostic and (2) one
  explore run of the combined `f18` + `n30` profile on VALID, both in parallel, on
  branch `experiment/016-combined`. Code: profile `source = "mix"` and
  `recsysup graph-overlap`. The 336 stage-1 run keys of 016 are unchanged.
- 2026-12-09: both ran on the lab queue at fe0bfb0 from a separate worktree
  `/Ziob/333490/recsys-016c` (recsys-lab HEAD untouched). Overlap: job 1221 ->
  `graph-overlap-stage1.json`. Explore run: job 1222, run_key 69a4fa6465f1b5e1,
  VALID NDCG@10 0.0304 (best epoch 41). Same cell, seed 0, in 016: f18 0.0289,
  n30 0.0297, minilm 0.0321, mf 0.0258; 3-seed n30 mean 0.0294 ± 0.0003.
  Exploration only: one seed, not a result.
- 2026-12-09: researcher asked for k = 5; agent added k = 50 for contrast. Same cell
  and seed, at 7f4ec9b: `f18n30-k5` (job 1223, fdf0f08a9001efc8) VALID NDCG@10
  0.0291, best epoch 41; `f18n30-k50` (job 1224, 9cb6c0973b19fb10) 0.0297, best
  epoch 52; k = 20 0.0304. k = 20 is best; λ was not retuned per k.

## Graph overlap (stage-1 TRAIN, k = 20; `graph-overlap-stage1.json`)

| Pair | mean Jaccard | users with >= 1 common neighbour |
|---|---|---|
| any vs `n30+shuffle` (chance) | 0.0005 | 2% |
| f18 vs n30 | 0.014 | 36% |
| f18 vs minilm | 0.012 | 32% |
| n30 vs minilm | 0.014 | 36% |
| f18n30 vs n30 | 0.288 | 99.5% |
| f18n30 vs f18 | 0.070 | 87% |
| f18n30 vs minilm | 0.022 | 49% |

- f18, n30 and minilm select almost disjoint neighbours (about 25x chance, but
  < 1 of 20 shared), yet each helps MF: the signals do not duplicate each other.
- n30 dominates the 0.5/0.5 mix. Jaccard at k = 20 is strict: near-tied
  similarities make top-k unstable; rank correlation was not measured.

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

- 2026-12-09 (agent): combined profile `f18n30` = mix of `f18` and `n30`, weights
  0.5/0.5. Similarity = weighted sum of the part similarities (per_type for f18,
  cosine for n30); a part counts only for pairs where both users have evidence in it.
  Not a concatenation, because the two tables use different similarity functions.
  Shuffle control permutes both parts with one permutation.
- 2026-12-09 (agent): explore run settings = the cell selected for both `f18` and
  `n30` in 016: lr 1e-3, l2 1e-4, λ 0.1, 300 epochs, seed 0. One run is not a result:
  it only shows whether the mix is in the range worth a full grid.
- Overlap diagnostic: stage-1 TRAIN graphs of `f18`, `n30`, `f18n30`, `minilm`,
  `n30+shuffle` (chance reference); per-user Jaccard of neighbour sets.

## Known issues

- Lab queue from a second worktree: `.venv-lab` must be a relative symlink
  (`../recsys-lab/.venv-lab`) and the worktree `.git` file a relative gitdir,
  because labs mount `/ziob`, not `/Ziob`. `PYTHONPATH` in the job env points
  at the worktree `src` (the lab venv has an editable install of recsys-lab).

- `f18n30`: equal weights do not mean equal influence. Per_type (f18) and cosine
  (n30) similarities have different spreads; the overlap of `f18n30` with each part
  shows which part dominates the graph.

- Phase 2 (greedy single-feature selection) needs one profile per feature set. The
  shared registry would need dozens of entries per round; needs a decision
  (spec-local profiles vs registry entries) before phase 2.
- Leakage caveat from 013 applies: graph edges can use neighbour reviews written
  after the anchor's target date.
