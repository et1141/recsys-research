# 014 agent state

## Progress

- 2026-12-07: worktree created on branch `experiment/014-unified-run-books`.
- 2026-12-07: `Books_5.json.gz` (7.09 GB, SHA-256
  `ddbbfbe888800e3f769cf3a359a5dbd4329d2a348760d62d25c1e83e9583c96a`) downloaded to
  `/Ziob/333490/recsys-data/raw/amazon-2018/Books_5.json.gz`.
- 2026-12-07: size scan over `Books_5.json.gz` completed (`26,975,252` unique pairs,
  `1,856,344` users, `704,093` items). Selected `fraction = 0.10`, `salt = "books-014"`,
  `core = 10` (pre-dedup: `655,285` rows, `26,522` users, `26,939` items, density
  `0.00092`, `24.7` rows/user).
- 2026-12-07: code changes implemented (`topk` `[1, 3, 5, 10, 20]`, automatic stage-2
  `test-topk.jsonl`, `query-mean` per-epoch neighbour targets, `DatasetEntry.core`,
  `sample-users` CLI). Passed targeted independent re-review and committed (`c029f9d`).
- 2026-12-08: `books-2018-l2o-v1` prepared on `cymes`:
  - `Books_5_sample_014.json.gz` (`fraction=0.10`, `salt="books-014"`, `2,717,827` rows,
    `185,473` users, SHA-256 `f56de8bfed3950c2d01ef2fdb487457d988cca7423474db07cd1e1f56c0879c9`).
  - Split `books-2018-l2o-v1` (10-core): `569,550` rows, `22,859` users, `24,443` items
    (`train 523,832 / valid 22,859 / test 22,859`; density `0.00102`; `24.9` rows/user;
    valid/test ties `2,158` = `9.4%`).
  - Manifest SHA-256 pinned: `85c7f770399bf967952491e47f0797670142570f9c74fb771df1c53032c8cf87`
    (commit `ec751dc`).
- 2026-12-08: MiniLM embeddings precomputed on `lab01` (`q` job 467): `546,644` usable
  reviews (of `546,691` in `train+valid`) in `1216.0s` ->
  `/Ziob/333490/recsys-runs/cache/minilm-ac8e8362d79f0ab1-85c7f770399bf967.npz` (`949 MiB`).
- 2026-12-08: 6-cell smoke pilot (`q` jobs 468–473, 1 epoch, seed 0) finished `6/6` with
  `0` errors / `0` OOMs, MiniLM cache hit, `future_leakage/edges = 0.597`.
- 2026-12-08: Stage 1 finished `330/330` at commit `ec751dc` (`q` jobs 474–803 across 11
  lab RTX 3060s), `0` errors, `0` truncated runs. Selection committed in `ab3ec5a`
  (`selection.json`, 16 variants, single commit `ec751dc`).
- 2026-12-08: Stage 2 finished `48/48` at commit `ab3ec5a` (`q` jobs 804–851 across 11
  lab RTX 3060s), `0` errors, all `48/48` runs `done = true` in W&B group
  `014-unified-run-books`. Verified `48/48` `test-topk.jsonl` files exist with exactly
  `22,859` user lines each under `/Ziob/333490/recsys-runs/014-unified-run-books/<run_key>/`.
- 2026-12-09: Exported `results-stage2.csv`, ran paired per-user `test-topk.jsonl`
  analysis (`N = 22,859`, including history-length stratification), generated
  `figures/{lambda,valid,test}.png` and uploaded to W&B (`014-unified-run-books-figures`),
  and wrote `report.md`. Ticket marked `done`.

## Decisions

- 2026-12-07: Books subset parameters chosen with researcher approval: ~500k interactions,
  10-core (`fraction = 0.10`, `salt = "books-014"`, `core = 10`). Runs `sample-users` and
  `prepare-split` on `cymes` (62 GB RAM), not on 7.8 GB lab PCs.
- 2026-12-07: Sequential grid: `λ ∈ {0.003, 0.01, 0.03, 0.1}`, modes `query` and
  `query-mean`; `target` mode dropped (013 showed it harms both sequential models).
- 2026-12-07: `query-mean` approximates the neighbour mean by encoding all neighbour
  TRAIN contexts once per epoch (`start_epoch`) in `eval()` mode without gradient
  (chunked to keep GPU peak memory low). Exact per-batch means with gradient would
  require up to 20× extra forward passes per row. The bundled confounds (mean vs
  1-sample, stop-grad vs two-sided grad, eval vs train dropout, per-epoch staleness)
  are documented in the ticket and must be carried into `report.md`.
- 2026-12-07: Compute environment: lab RTX 3060 cluster via queue `q` on `cymes`
  (`--executor queue`, ~14 idle hosts). The two RTX 3090 cards / Slurm are not used.
  Researcher authorized pushing branch `experiment/014-unified-run-books` to `origin`
  (no merge to `main`) and continuing until all runs finish.

## Reviews

- 2026-12-07 (initial pre-commit code review by independent subagent): 3 blocking
  findings — (1) missing unit tests + bugs in `sample_users`/`core` (orphan `.partial`
  cleanup, missing `rows` key on 0-row sample, missing `core >= 3` check), (2) missing
  unit test for automatic stage-2 `test-topk.jsonl` and `@1`/`@3` agreement, (3)
  undocumented `query` vs `query-mean` bundled confounds. Also non-blocking: GPU peak
  memory chunking in `start_epoch`, resetting `neighbour_means` on graph/context update,
  `ValueError` handling in CLI, `docs/training.md` update, ruff lint/format. All fixed
  before targeted re-review.
- 2026-12-07 (targeted re-review by independent subagent): **PASS**, 0 blocking
  findings. Verified all 3 blocking fixes + non-blocking hardening (`start_epoch`
  chunking, `neighbour_means` reset, `docs/training.md`, ruff check/format, 272 unit
  tests passed). Approved for dataset preparation.
- 2026-12-09 (findings ranking & claim-scope review by fresh independent subagent):
  ranked all 6 findings from Stage-1/2 tables, paired per-user tests, and protocol
  caveats (no code access) and listed overreach risks / "Do not claim" items;
  integrated directly into `report.md`.
