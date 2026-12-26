---
status: accepted
---

# 0008 - Parquet + DuckDB centralized feature store

## Context

Previously, each extraction run wrote shards into its own directory under `/Ziob/333490/recsys-runs/` (for example `025-cross-domain-profiles/core12/`, `movies-full-exp033-keep/`, `movies-pre2013-fill-keep/`). Checking what was already extracted for a given year or review meant inspecting several folders by hand, and different agents could not easily discover existing outputs.

## Decision

Store extracted features in a single Parquet tree under `data/features/` (and `/Ziob/333490/recsys-data/features/` on `cymes`), queried through a lightweight, rebuildable `catalog.duckdb` view layer.

Separate four entities in `registry/*.parquet`:

- `feature` — what is measured (`work_*`, `preference_*`, `author_*`), with `axis` and `role`.
- `recipe` — how the whole joint pack is extracted. Its `recipe_id` is the SHA-256 of canonical JSON over `schema_version` (`"recipe-v1"`), `backend`, `model_weights_sha256`, `runtime_version`, `decoding`, `state_prefix`, `state_wrapper`, `segmentation` (`strategy`, `max_words`), and every question's `{type, instructions, criteria}`.
- `variant` — one feature under one recipe (`variant_id = sha256(canonical({"schema_version": "variant-v1", "recipe_id", "feature_id"}))`), stored with `prompt_sha256` (`prompt-v1`) and an immutable human alias `variant_name = <feature_id>@<recipe_name>`.
- `run` — one extraction execution covering a subset of reviews (e.g. pre-2012 vs. 2012 fill). Multiple non-overlapping runs of the same `variant_id` compose automatically.

Exclude hardware, host, `LLAMA_CTX` (smoke-gated), `recipe_name`, git commit / `implementation_sha256`, `feature.description`, and `feature.version` from `recipe_id`; keep them as metadata on `recipes` / `runs` / `features`. `recipe_name` is a short, unique, immutable feature-focused slug (plus free-text `recipes.description`) without repeating model names.

Lay out data files as Hive partitions:

- `<dataset_id>/reviews.parquet` — metadata for every review in the dataset (`review_id`, `user_id`, `item_id`, `rating`, `timestamp`, `year`, `word_count`, `char_count`, `is_blank`), without duplicating review text. `init-dataset` enforces unique `review_id`s and refuses to overwrite a dataset when `raw_sha256` changes.
- `<dataset_id>/values/feature=<feature_id>/variant=<variant_id>/run=<run_id>.parquet` — one row per extracted window `(review_id, start, end)` with `input_tokens`, `probs` (`MAP<STRING, FLOAT32>`), `top_label`, `top_prob`, and `p_unknown`.
- `registry/variants.parquet` stores full `criteria_json` so `prompt_sha256` is reproducible from the registry alone. `registry/runs.parquet` stores an order-independent `content_sha256` and acts as the commit marker; `v_values` exposes only committed runs.

Provide `recsysup features {list,status,dry-run,init-dataset,ingest,rebuild-catalog}` as the single interface for querying coverage, estimating missing work before extraction, and ingesting completed runs.

## Rationale

- Parquet + Hive partitioning supports partial `rsync` per feature/variant/run, zstd compression, and fast DuckDB analytics without loading full tables into RAM.
- Keeping `catalog.duckdb` purely as SQL views avoids binary sync conflicts and DuckDB version lock-in across machines.
- Appending `run=<run_id>.parquet` avoids rewriting existing partitions when a fill run completes.
- Hashing only the mathematical extraction function prevents spurious variant splits on refactors, metadata edits, or heterogeneous cluster contexts while keeping joint-pack siblings inside `recipe_id`.
- Keeping `experiment` outside the store avoids duplicating `research/experiments/` and W&B tracking.

## Alternatives considered

- Storing extracted rows directly inside a `.duckdb` file: poor `rsync` granularity and version-coupling risk.
- One Parquet per pack (`core12`, `keep`): ties storage to arbitrary batching instead of individual features.
- Hashing `runner.py` `recipe_id` verbatim: splits identical outputs on code refactors, `description` edits, or `--vectors` flags.

## Consequences

- `src/recsysup/features.py` handles ingestion using only stdlib + `pyarrow`, so it runs directly on `cymes` without installing `duckdb`.
- `ingest` rejects duplicate `feature_id`s, mixed `legacy_recipe_id`s within a run, unknown/blank `review_id`s, out-of-range spans, non-finite or out-of-`[0, 1]` probabilities, option mismatches, partial window overlaps, and incomplete/gapped `[0, char_count)` review coverage across the run and committed sibling runs. Re-ingesting the same `(run_id, dataset_id, recipe_id, content_sha256)` skips as a no-op; conflicting content or recipe raises an error.
- Execution details (`git_commit`, GPU model, `LLAMA_CTX`) remain in the source run's logs and `answers.jsonl.gz` metadata rather than `runs.parquet`.
- `v_values` stores raw window-level distributions; window aggregation belongs in experiment/profile configuration. `v_review_values` is an auxiliary EDA view drawing all summary columns from the single longest window.
- Legacy SQLite extraction stores remain valid as raw provenance (`docs/decisions/0005-extraction-store.md`); completed runs are ingested without re-running inference.
- `recsysup features dry-run` gives exact missing review, window, and shard counts before launching GPU jobs.
