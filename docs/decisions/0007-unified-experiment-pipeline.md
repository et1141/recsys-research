---
status: accepted
---

# 0007 - Unified experiment pipeline

## Decision

All training uses one entry point (`recsysup train` for exploration, `recsysup exp` for
spec-driven experiments) and one run function (`run.run_cell`). Methods are registry
entries that share the split, data views, profile builder, evaluator and tracking.
An experiment adds a `spec.toml`, not scripts.

- Shared split `leave-last-two` for general and sequential models (chosen by the
  researcher on 2026-12-06 over a global temporal split; the profile graph reports a
  cross-user future-leakage share instead).
- Two stages: stage 1 tunes on VALID; stage 2 refits the selected cell on TRAIN+VALID
  for fixed epochs, rebuilds profiles from TRAIN+VALID, uses fresh seeds and evaluates
  TEST once.
- Penalties: `mean` (general models), `query` and `target` (sequential models).
- Sequential models use BPR with one negative, not RecBole's default CE, so the
  margin-based `target` penalty is defined for them.
- Own grid expansion (spec → cells → executors local/Slurm/Modal); W&B is the record
  of finished runs. Not W&B Sweeps: Sweeps cannot express two stages, the variant
  baseline rule or one Slurm array with a 2-GPU limit.
- Reports are built in the W&B UI; the code only logs flat config and summary keys.

## Rationale

Experiment branches 007, 011 and 012 each added their own runners, grids and Slurm
scripts. Their results were hard to compare (different baselines, splits, shuffle
controls, λ scales). One path makes every run comparable and repeatable.

## Consequences

- Earlier runs (split A, `amazon-instruments-sequential-recbole-v2`) are not comparable
  with new runs; they get the W&B tag `legacy` after approval.
- Run identity is content-based (`cell_id`, `run_key`); a code change does not create
  new keys. Tag outdated runs `invalid` to rerun them.
- A non-RecBole model needs a custom fit path in `training/engine.py` when it is added.
- Extends [0003](0003-recbole-execution.md): SASRec and GRU4Rec run in this pipeline;
  the ranking v4 runners are removed.
- Usage: [Training and experiments](../training.md).
