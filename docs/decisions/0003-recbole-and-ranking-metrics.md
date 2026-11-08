# 0003 — RecBole and ranking metrics

## Status

Accepted. Supersedes items 1, 2, and 4 of [0002](0002-training-stack.md). Item 3 of 0002 (TOML configuration) stays in force until the RecBole run path needs a different decision.

## Context

The research goal is a recommender that ranks well, not a faithful reproduction of PEMF-CD. Where the paper is wrong (for example its RMSE), we do not copy it. Rating-prediction metrics (RMSE, MAE) correlate poorly with top-N quality. Experiments 001–005 and later work need comparable ranking evaluation and standard baselines.

A spike on branch `spike/recbole` (commit `df7ab6f`) showed that RecBole 1.2.1 installs with uv on Python 3.12 with CUDA PyTorch. A built-in model (BPR) and a custom `GeneralRecommender` (MF trained with MSE) ran with pre-split files (`benchmark_filename`) and full-ranking metrics.

## Decision

1. **Framework.** Use RecBole for data loading from our pre-split files, training, ranking evaluation, and standard baselines. Implement project methods such as PEMF as custom RecBole models in `src/recsysup/models/`.
2. **Metrics.** Ranking metrics from RecBole's full-ranking evaluation are the primary metrics (for example NDCG@10 and Recall@10). The exact list and protocol are defined in [research/eval_protocol.md](../../research/eval_protocol.md). RMSE and MAE are not reported as results; a model may log them as a training diagnostic.
3. **Paper fidelity.** Follow the paper where it is sound. Correct obvious errors and record each correction.

## Alternatives considered

- **Own code without RecBole.** Full control, but every baseline and ranking metric must be written and verified by us.
- **Own models and protocol, RecBole only for baselines.** Two evaluation code paths that must agree.

## Consequences

- Dependencies: `recbole`, `torch` (CUDA 12.4 wheels from the PyTorch index), `ray[tune]` (imported by `recbole.quick_start`), `kmeans-pytorch` (imported by RecBole's model package).
- RecBole 1.2.x does not support NumPy 2 by itself. Call `recsysup.recbole_compat.apply_numpy2_compat()` before importing `recbole`.
- RecBole writes logs to `log/` and `log_tensorboard/` by default (ignored by Git). Runs should direct outputs to the experiment `artifacts/` folder.
- RecBole's last release is from February 2025. Pin the version in `uv.lock`; expect to maintain compatibility shims ourselves.
- `recsysup.evaluation.rating` (RMSE, MAE) and the `train-config` global-mean path are no longer the main evaluation path. Decide whether to keep or remove them when the RecBole run path is integrated.
- Value metrics (RMSE, MAE) and ranking metrics cannot be computed in the same RecBole evaluation run.
