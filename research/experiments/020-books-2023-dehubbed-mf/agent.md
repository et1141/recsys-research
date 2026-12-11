# 020 agent state

## Progress

- 2026-12-10: worktree `.claude/worktrees/exp-020-dehubbed-mf` created on branch
  `experiment/020-books-2023-dehubbed-mf` from `experiment/019-books-2023-5core-mf` (`26951be`).
  Reuses pinned `books-2023-rich5-l2o-v1` (manifest `af4a30a1...`) and cached `qwen3_06b`
  CUDA review embeddings on `/Ziob/333490/recsys-runs/cache/`.
- 2026-12-10: implementation committed (`64c1cfb`) after `283 passed, 4 skipped` unit tests,
  `ruff` clean, and independent pre-training review `PASS`. Launched autonomous pipeline
  `exp020-run` on `cymes` (10× RTX 3060s via `q`).
- 2026-12-11 (03:15 CET): pipeline completed with 0 errors — 4/4 smoke, 150/150 Stage-1
  VALID runs (`64c1cfb`), `exp select` committed on `cymes` (`26a6b00`), 27/27 Stage-2
  TEST runs (`26a6b00`), and paired per-user TEST export (`N = 14,562`).
- 2026-12-11: copied `selection.json` and `results-stage2.csv` into experiment folder,
  generated 5 figures (`hubness.png`, `lambda.png`, `valid.png`, `test.png`, `paired.png`)
  via `figures/plot.py`, obtained independent subagent ranking (`6c7127ea`), and wrote
  final `report.md`.

## Decisions

- 2026-12-10: User authorized running bounded experiment 020 on lab RTX 3060s (`--executor queue`)
  testing `abtt3+csls` graph de-hubbing, BM25/TF-IDF-style neighbour-degree edge weighting
  (`graph.weighting = "idf_similarity"`: `w_{u,v} ∝ sim(u,v) / log(1 + deg_train(v))`), and
  `penalty_weighting = "inv_degree"` (`λ_u = λ / deg(u)`),
  Stage 1 (150 runs) -> `exp select` -> Stage 2 (27 runs) -> export autonomously in `tmux` on `cymes`.
- 2026-12-10: `transform` (`"abtt3"`) runs after `shuffle` inside `neighbours()` (permutation-invariant),
  so real and `+shuffle` controls share exact de-hubbed graph topology (`top1%hub = 2.48%`,
  `zero_in = 0.0%`). CSLS ranks candidates with `cos > 0` by `2*cos - r_k(u) - r_k(v)` and weights
  selected edges by their strictly positive cosine similarities (or divided by `log(1 + deg_train(v))`
  for `idf_similarity`, using real stage-train interaction degrees on target node `v` so `+shuffle`
  applies identical degree-based downweighting).

## Reviews

- 2026-12-10: Independent pre-training review (`630eda53`) of initial diff (`abtt3+csls` + `inv_degree`): **PASS** (0 blocking findings; non-blocking notes on `penalty_weighting="uniform"` canonicalization and heterogeneous-degree unit test).
- 2026-12-10: Independent targeted re-check (`630eda53`) of `idf_similarity` addition (`profiles/spec.py`, `profiles/graph.py`, `configs/profiles.toml`, `spec.toml`, tests): **PASS** (0 blocking findings; `283 passed, 4 skipped`, `ruff` clean, `exp plan` = 150 runs / 50 cells).
