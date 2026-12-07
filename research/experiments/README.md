# Experiments

Each experiment has its own folder:

- [001 — PEMF-CD reproduction](001-pemf-cd-reproduction/001-pemf-cd-reproduction.md)
- [002 — Text similarity](002-pemf-cd-text-similarity/002-pemf-cd-text-similarity.md)
- [003 — One BERT](003-pemf-cd-one-bert/003-pemf-cd-one-bert.md)
- [004 — Clustering](004-pemf-cd-clustering/004-pemf-cd-clustering.md)
- [005 — Model and cluster analysis](005-pemf-cd-model-and-cluster-analysis/005-pemf-cd-model-and-cluster-analysis.md)

## Files in an experiment folder

- `<NNN-slug>.md` — the ticket, written for the researcher: status, TL;DR, question, steps, compared variants, optional controls, done criteria, and references. Keep it short. Do not add agent bookkeeping, such as compute details, review records, run IDs, or reference-code issues.
- `agent.md` — agent working state, tracked in Git: progress, protocol details, execution budget, dated decisions, review records, run IDs, and known issues. Create it when agents start work on the ticket.
- `spec.toml` — the experiment grid, run with `recsysup exp` ([Training and experiments](../../docs/training.md)). An experiment never has its own run scripts.
- `selection.json` — written by `recsysup exp select`; commit it before stage 2.
- `report.md` — final results and conclusions, when a report is needed. Small plots and result tables can stay beside these files and be tracked in Git.
- Run outputs (checkpoints, logs, W&B files) go to `$RECSYSUP_RUNS/<experiment>/`, outside Git; `artifacts/` is ignored by Git for other local outputs.

Create files and subfolders only when needed.
