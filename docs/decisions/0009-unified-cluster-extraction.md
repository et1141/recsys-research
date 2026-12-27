---
status: accepted
---

# 0009 - Unified cluster feature extraction pipeline

## Context

Cluster feature extraction previously relied on ad-hoc scripts (`scripts/jev_cluster.py`, `prepare_movies_missing_pre2013.py`) pointing to worker code stored inside one old experiment folder (`/Ziob/333490/recsys-runs/033-movies-feature-screening/code/`). Each run mixed different directory layouts, hardcoded `"movies"` paths, and required manual orchestration of sharding, smoke testing, monitoring, and ingestion.

## Decision

Standardize heterogeneous cluster feature extraction inside the package as `recsysup extract` (`src/recsysup/extraction/worker.py` + `src/recsysup/extraction/cluster.py`):

- Store every extraction run under one canonical root: `/Ziob/333490/recsys-runs/extractions/<run_id>/` (override via `RECSYSUP_EXTRACT_ROOT`). When `--shards-dir` is passed, create a relative symlink at `<run_id>/shards` so both `/Ziob` (`cymes`/Slurm) and `/ziob` (lab RTX 3060 hosts) resolve it cleanly without duplicating shards.
- Keep reusable feature schemas (`*.json`) and state files (`*.state.txt`) in `configs/features/` in the repository rather than old experiment directories (`032`/`033`).
- Freeze `run.json`, `features.json`, `state.txt`, `model-metadata.json`, and the stdlib extraction package (`code/src/recsysup/extraction/`) inside each run directory so code updates on `cymes` never break active workers.
- Split the pipeline into four idempotent stages with one end-to-end command:
  - `recsysup extract prepare` — resolve dataset and recipe identity, exclude reviews already committed in the Parquet feature store, write shards and Slurm/`q` scripts.
  - `recsysup extract launch` — run one smoke pilot to create `smoke/reference/answers.jsonl.gz`, then submit requested compute pools (`3060`, `opus0`, `opus2`, `opus3`; `opus1` excluded from `all` due to faulty GPUs).
  - `recsysup extract watch` — monitor shard progress, enforce a `5 GiB` disk guard, archive transient `lab007-14` `FileNotFoundError` records, skip shards with `>= 3` failures, and relaunch stopped workers up to `--max-restarts`.
  - `recsysup extract ingest` — validate and ingest `out/` directly into the Parquet feature store using metadata from `run.json`.
  - `recsysup extract run` — execute all four stages end-to-end and resume safely when `<run_id>/run.json` already exists.
- Keep `worker.py` pure stdlib so it runs with system `python3.12` on every GPU host without installing project dependencies. Keep `cluster.py` stdlib + `pyarrow` (via `features.py`) so it runs on `cymes` without `duckdb` or `torch`.

## Rationale

- Keeping every run in one predictable directory lets humans and agents inspect, resume, and ingest any run without searching per-experiment folders.
- Freezing code and schemas per run prevents mid-run drift across heterogeneous hosts.
- Reusing `features.py` for text formatting, recipe hashing, coverage checks, and ingestion guarantees identical `review_id`s, `char_count`s, and `recipe_id`s across preparation and storage.
- Using atomic `mkdir` claims, stale-claim reclamation, and per-shard failure limits keeps a single faulty shard or node from aborting the full extraction.

## Alternatives considered

- Keeping standalone scripts under `scripts/`: duplicated logic and drifted from `features.py` and `extraction/`.
- Running a central shard dispatcher daemon: adds a single point of failure compared to NFS atomic `mkdir` claims.
- Storing shards in a separate global pool by default: adds extra lookup/cleanup steps for single-pack runs; `--shards-dir` covers multi-pack reuse when needed.

## Consequences

- `recsysup extract` becomes the single supported interface for cluster extraction; ad-hoc per-experiment scripts are no longer used.
- `opus1` is excluded from `--compute all` and prints a warning when passed explicitly.
- Legacy SQLite single-client mode (`python3.12 -m recsysup.extraction`, [ADR 0005](0005-extraction-store.md)) remains available for small direct-HTTP runs.
- `src/recsysup/extraction/worker.py` exports `choice`, `noul`, and `score` answers directly in the probability-dict format validated by `features.ingest_run`.
