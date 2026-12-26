# RecSysUP

**Recommender Systems based on User Profile** — master's thesis research on
text-derived user profiles, recommendation quality, interpretability, and
possible cross-domain transfer.

## Commands

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/).

```bash
just setup                  # install Python, dependencies, and the pre-commit hook
just check                  # lock check, formatting, lint, types
just test                   # run tests
just                        # list all commands
uv run recsysup train --method mf --dataset instruments-2018-l2o-v1   # one exploration run
uv run recsysup exp run research/experiments/<id>/spec.toml            # an experiment grid
```

Every training uses these two commands (local, Slurm or Modal by `--executor`).
See [Training and experiments](docs/training.md).

## Review feature extraction

Run cluster feature extraction from `cymes` with one resumable command:

```bash
recsysup extract run \
  --run-id movies-mood-202612 \
  --dataset amazon-2014__movies_5core \
  --features features.json --state-file state.txt \
  --recipe-name movies-mood \
  --before 2013 --compute all
```

Every run writes shards, frozen code, logs, and outputs under `/Ziob/333490/recsys-runs/extractions/<run_id>/`, then ingests completed answers into the Parquet feature store (`/Ziob/333490/recsys-data/features/`). See [docs/extraction.md](docs/extraction.md) for stages, compute pools, and failure recovery, and [docs/feature-store.md](docs/feature-store.md) for coverage checks and DuckDB queries.

## Structure

```text
src/recsysup/   Python package: models, evaluation, training, tracking, CLI
tests/          Unit and integration tests, synthetic fixtures
research/       Papers, issues, experiments (ticket, agent.md, report, artifacts/)
docs/           Decisions (ADRs) and conventions
data/           Datasets (ignored by Git)
references/     Papers and authors' code, read-only (ignored by Git)
```
