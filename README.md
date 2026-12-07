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

To add a feature, append an entry to the `features` list in `features.json`.
Give it a unique `id`, `version` 1, a `description`, and a `question` with
`type`, `instructions`, and `criteria`. Start from the [score example](docs/extraction.md#definitions).
Increase the version when you change an existing feature definition.

Put one review per line in `reviews.jsonl`, with `review_id` and `text`.
Write the shared extraction instructions in `state.txt`. From the repository root,
run the command below with your dataset ID, API base URL, and immutable model ID.
The API key file defaults to `~/.config/jev-fleet/api_key`.

```bash
PYTHONPATH=src python3.12 -m recsysup.extraction \
  --input reviews.jsonl --dataset reviews-v1 \
  --features features.json --state-file state.txt \
  --url https://extraction.example.com --model-id deployed-model-v1 \
  --db /path/to/extraction.sqlite
```

The command writes answers to a local SQLite database. Rerun the same command
to resume and reuse completed work. See [Extraction](docs/extraction.md) for
question types, model metadata, database constraints, and snapshots.

## Structure

```text
src/recsysup/   Python package: models, evaluation, training, tracking, CLI
tests/          Unit and integration tests, synthetic fixtures
research/       Papers, issues, experiments (ticket, agent.md, report, artifacts/)
docs/           Decisions (ADRs) and conventions
data/           Datasets (ignored by Git)
references/     Papers and authors' code, read-only (ignored by Git)
```
