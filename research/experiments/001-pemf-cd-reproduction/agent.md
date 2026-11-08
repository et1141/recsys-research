# 001 — Agent working state

Ticket: [001-pemf-cd-reproduction.md](001-pemf-cd-reproduction.md)

## Progress

- Phase: protocol clarification.
- Current plan: run only the baselines of 001 now, then go to [002](../002-pemf-cd-text-similarity/002-pemf-cd-text-similarity.md). The personality model on TripAdvisor labels is rejected.
- Done: raw data downloaded and recorded in `docs/datasets.md`; preparation code `recsysup prepare-amazon-magazine` (`src/recsysup/data/amazon_magazine.py`); draft output `data/processed/amazon-magazine-v1-draft/` with `manifest.json` (per-step counts).
- Next action: user decision on the 5-core size (see "5-core counts" below); then a short independent re-check of [eval_protocol.md](../../eval_protocol.md), freeze, regenerate as `amazon-magazine-v1` from committed code.
- Blocker: user decision on the dataset size.

## 5-core counts (draft protocol, 2026-11-08)

Raw: 89,689 rows, 72,098 users, 2,428 items. Latest row per pair: 88,318. Iterative 5-core converges after 7 rounds: **199 users, 110 items, 1,415 interactions (1,302 units), density 0.065**. Split: train 986, validation 215, test 214 interactions; about 1 test unit per user; no validation/test item lacks a training interaction.

Alternatives (not in the protocol): 5-core without text grouping 294 users / 132 items / 2,027 interactions; users ≥ 5 units and items ≥ 3: 280 / 210 / 2,080; 3-core on units 1,841 / 507 / 7,862 (users with 3 units get a 1/1/1 split).

## Current decisions

- The paper gives only the idea: MF + user similarity penalty. Goal: a good top-N recommender. Paper code, protocol, hyperparameters and numbers are not followed or used as targets.
- Stack: RecBole (runs locally; added by a separate task). ADR 0002 (port of the reference code, no RecBole) is out of date.
- Ranking only. No rating prediction (no MSE loss, RMSE or MAE). Primary metric NDCG@10, also used for tuning on validation.
- Data: Amazon Magazine, 5-core. Split 90:10, validation taken from training. Final comparison: 2 seeds × 3 permutations of the similarity matrix; report tables show summaries.
- Training budget: patience 10, cap 300 epochs, 20 tuning trials per model.
- Final report is short and explains each baseline in one sentence.

## Decision log

- 2026-11-08 (user): reproduce and test whether the model learns; evaluate rating and ranking metrics. *Superseded by the scope reset.*
- 2026-11-08 (user): primary metrics warm-test RMSE and NDCG@10 (relevant = test rating ≥ 4). *RMSE superseded by ranking-only; relevance rule to be confirmed.*
- 2026-11-08 (user): rule "make methods work; do not copy errors" added to `.agents/AGENTS.md`.
- 2026-11-08 (user): TripAdvisor data with Big Five scores is `data/raw/TripAdvisor_dataset_2015.rar` (1,098 users, 32,618 reviews). Sources in `docs/datasets.md`.
- 2026-11-08 (user): scope reset, RecBole, ranking only, baselines then 002, seeds and budget as listed above.
- 2026-11-08 (user): split type (random vs time-based) and keeping interactions without review text are delegated to the Researcher.
- 2026-11-08 (user): personality branch (BERT on TripAdvisor labels) rejected after the [EDA](tripadvisor-eda.md) and an independent Researcher check: labels come from the 2007 Personality Recognizer on the same reviews; one dominant axis (PC1 88%); no per-review scores; personality kNN does not share rating style (p ≈ 0.11) while TF-IDF text kNN does (p ≈ 0.002). Cheap later option: an off-the-shelf personality predictor on Amazon training reviews as one similarity variant in 002. Open (user): drop 003–005 and the optional in-domain TripAdvisor control.
- 2026-11-08 (user): relevant = every held-out interaction (binary). Replaces "rating ≥ 4".
- 2026-11-08 (Researcher): per-user temporal split (latest 10% test, next 10% validation), the same split for all seeds; seeds vary training and permutations. Keep interactions without review text; 002 text profiles use only rows with text.

## Execution budget

- RecBole models (BPR-MF, EASE, MF + similarity) run on the local machine (RTX 4080, 16 GB).
- 002 encodes reviews with a pretrained text encoder (no fine-tuning).
- Unresolved: dataset size after 5-core, wall-time budget.

## Reviews

- 2026-11-08, paper audit: changes required; B1–B3 fixed and verified on re-check.
- 2026-11-08, `eval_protocol.md` first draft: changes required (versioning, claim rule); both fixed in the ranking-only rewrite.
- 2026-11-08, ranking-only `eval_protocol.md`: changes required. Blockers: split fails for users with fewer than 3 split units after duplicate-text grouping; relevance rule conflicts with a recorded user decision. RecBole behaviour unverified (not installed in the reviewer's environment).

## Runs

None recorded.
