# Evaluation protocol `amazon-instruments-v1`

Status: **draft**. Dataset replacement authorized on 2026-11-08. Freeze after independent review and recording the manifest checksum. Official runs must not record a draft ID. Shared by 001 and 002; deferred experiments require confirmation.

## TL;DR

- Top-N ranking on Amazon Review Data (2018), Musical Instruments, official 5-core, implicit interactions.
- Per-user temporal split: latest 10% to test, next latest 10% to validation.
- Primary metric: NDCG@10, full ranking. Tune on validation NDCG@10.
- Similarity claim: real S vs shuffled S, 2 seeds × 3 permutations.

## Data

- Source: official `Musical_Instruments_5.json.gz` from the [2018 release](https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/). The publisher core is the input cohort; local cleaning can reduce it. This is not claimed to reproduce the core obtained from all raw reviews.
- Every (user, item) interaction is a positive; keep the latest one per pair. Keep interactions without review text; text profiles use only rows with text. [assumption: more data for the recommender]
- Split unit: one interaction, or one group of a user's rows with the same text (lowercase, no punctuation, whitespace collapsed). Unit time = its latest timestamp.
- Iterative 5-core on all data before the split: users ≥ 5 units, items ≥ 5 interactions. Re-check after pair deduplication and text grouping because the publisher core counts review rows, not our split units. Record counts after each step.

## Split and seeds

- For a user with n units in time order: test = the latest max(1, ⌊0.1n⌋) units, validation = the next max(1, ⌊0.1(n − n_test)⌋), train = the rest. Timestamp ties: seeded random order (seed 0). [assumption: no training on the user's own future]
- Chronology is defined at split-unit level. A repeated-text group uses its latest timestamp, so individual reviews inside that group can predate reviews in earlier splits (161 users in the prepared draft).
- The split is the same for all seeds. Training seeds s ∈ {0, 1}; tuning uses s = 0. Permutation p ∈ {0, 1, 2} uses seed 1000·s + p.
- Give the split to the framework as fixed files with one shared item ID map (RecBole: `benchmark_filename`, no RecBole filtering).

## Leakage

- Profiles (002: pretrained encoder, no fine-tuning), S, popularity and model fitting use training data only. Validation: early stopping and selection only. Test: final evaluation only.
- 002: record the encoder's pretraining data (possible Amazon overlap).
- Deferred personality work: the text model trains on TripAdvisor only. Open: a held-out TripAdvisor test split by user for 003–005.

## Evaluation

- Candidates: all items minus the user's train items (validation), or minus train + validation items (test). Items with no training interaction stay candidates. No sampled negatives (Krichene & Rendle, 2020).
- Relevant: every held-out interaction (binary). [user]
- Users: all users (each has test items). Ties: seeded random tie-break (RecBole Pop breaks ties by item index; fix it).
- Metrics, mean over users, K ∈ {5, 10, 20}: NDCG@K (binary gain, log2(rank + 1), ideal DCG over min(|rel|, K)); Recall@K = hits / |rel|; HitRate@K; MRR@K (0 if no hit in the top K). **Primary: NDCG@10**; others are descriptive.
- Export per-user top-K lists; compute per-user metrics with our tested code. On a small fixture, check RecBole masking and that its metrics match ours.

## Models and tuning

- Popularity, random, EASE, BPR-MF, and BPR-MF + similarity with a shuffled control. ItemKNN is optional. The report explains each baseline in one sentence.
- 20 random-search trials per tuned model on validation NDCG@10, ranges declared first. Early stopping: patience 10, cap 300 epochs, restore the best epoch.
- BPR-MF and BPR-MF + similarity use the same explicit L2 term in the loss, not optimiser weight decay. BPR-MF's L2 range covers the similarity model's L2 + λ_S.
- Known biases: the similarity model searches more axes in the same 20 trials. The shuffled control reuses the real-S model's values; a positive claim must state this.

## Claim rule

- Shuffle: permute user profiles among users that have a profile, then rebuild S.
- Per seed s: Δ_s = mean over test users of (NDCG@10 of real S − mean over p of NDCG@10 of permutation p). 95% percentile interval: bootstrap over test users, 1000 resamples, seed 0. The interval ignores training and permutation noise.
- Claim "real S improves NDCG@10" only if, for both seeds: Δ_s > 0, the interval excludes 0, and real S beats every permutation. Otherwise: "no consistent improvement".
- Report tables: mean over seeds, Δ_s with interval, permutation range; per-run values stay in artifacts. Context only: real S vs BPR-MF; all models vs EASE and popularity.
- Shrinkage diagnostics: similarity distribution, effective neighbourhood size 1/Σ_v S_uv², median ‖Σ_v S_uv U_v‖ / ‖U_u‖. A value near 0 means the penalty acts like L2.

## Dataset change (2026-11-08)

Replaces the unrun `amazon-magazine-v1` draft. Magazine retained only 199 users and 1,415 interactions. Musical Instruments has 231,392 published review rows: a moderate local benchmark for MF and frozen text embeddings. Both experiments must use the same new manifest and splits. Historical Magazine artifacts remain separate. Core selection uses the full observation period, so results describe an activity-selected cohort with per-user temporal holdout, not a strict global-time deployment simulation.

## Versioning

- Every run records the protocol ID. Create `amazon-instruments-v2` after any change to: data, filter, units, split, seeds, leakage, candidates, relevance, users, ties, metric formulas, primary metric, tuning procedure (metric, budget, seed, early stopping), or claim rule.
- No new version for models, similarity sources, search ranges or extra logged metrics. Do not compare results across versions ([plan §5.3](../plan.md)).
