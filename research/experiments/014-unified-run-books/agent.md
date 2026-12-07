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
  `sample-users` CLI). Addressing initial code-review findings before re-review and data
  preparation.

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
