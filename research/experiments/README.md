# Experiments

Each experiment has its own folder:

- [001 — PEMF-CD reproduction](001-pemf-cd-reproduction/001-pemf-cd-reproduction.md)
- [002 — Text similarity](002-pemf-cd-text-similarity/002-pemf-cd-text-similarity.md)
- [003 — One BERT](003-pemf-cd-one-bert/003-pemf-cd-one-bert.md)
- [004 — Clustering](004-pemf-cd-clustering/004-pemf-cd-clustering.md)
- [005 — Model and cluster analysis](005-pemf-cd-model-and-cluster-analysis/005-pemf-cd-model-and-cluster-analysis.md)

- [006 — LightGCN with user profiles](006-lightgcn-profile-baseline/006-lightgcn-profile-baseline.md)
- [010 — JEV profile training](010-jev-profile-training/010-jev-profile-training.md)
- [011 — Profile-neighbour selection and weighting](../011-neighbour-selection/011-neighbour-selection.md)
- [012 — LightGCN profile-loss geometry and placement](012-lightgcn-profile-loss/012-lightgcn-profile-loss.md)

[LightGCN method overview](lightgcn-profile.md)

## Files in an experiment folder

- `<NNN-slug>.md` — the ticket, written for the researcher: status, TL;DR, question, steps, compared variants, optional controls, done criteria, and references. Keep it short. Do not add agent bookkeeping, such as compute details, review records, run IDs, or reference-code issues.
- `agent.md` — agent working state, tracked in Git: progress, protocol details, execution budget, dated decisions, review records, run IDs, and known issues. Create it when agents start work on the ticket.
- `report.md` — final results and conclusions, when a report is needed. Small plots and result tables can stay beside these files and be tracked in Git.
- `artifacts/` — local machine outputs such as checkpoints, predictions, and W&B files. This directory is ignored by Git. Link important artifacts to durable storage in the report.

Create files and subfolders only when needed.
