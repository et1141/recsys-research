# RECSYSUP

Research workspace for recommender systems: paper studies, method implementations, reproducible experiments, and master's thesis material.

The repository specification is [plan.md](plan.md). Agent instructions are in [AGENTS.md](.agents/AGENTS.md).

## Setup

Requirements:

- [uv](https://docs.astral.sh/uv/) (manages Python and all dependencies)
- [just](https://just.systems/) (task runner)
- Git

Commands work in PowerShell on Windows and in a POSIX shell on Linux.

```bash
just setup    # install the pinned Python, dependencies, and the pre-commit hook
just check    # lock check, formatting, linting, and type checking
just test     # run the test suite
just          # list all commands
```

`uv` reads the Python version from `.python-version` and installs it when necessary. Dependency versions are locked in `uv.lock`. Do not use a system Python.

## Training runs

```bash
just train-config <config-path> [--mode development|official] [--wandb disabled|offline|online]
```

- A configuration is a TOML file. The command validates it, writes the resolved configuration and its hash, and records provenance.
- Outputs go to `research/experiments/<experiment-id>/artifacts/<run-id>/`. This directory is ignored by Git.
- The W&B mode is set per invocation. The default is `disabled`; no W&B account is necessary for `disabled` or `offline`.
- Development runs can use uncommitted code and must not enter official comparisons. See [docs/wandb-conventions.md](docs/wandb-conventions.md).

## Repository structure

```text
src/recsysup/        Python package (import name `recsysup`)
  cli.py             Project command-line interface
  models/            Recommendation methods, one module or package per method
  evaluation/        Shared metrics
  training/          Configuration loading and run plumbing
configs/experiments/ Version-controlled experiment configurations
research/
  papers/            Paper notes and implementation specifications
  issues/            Research and infrastructure issues
  experiments/       One folder per experiment: ticket, agent state, report, artifacts/
docs/
  decisions/         Architecture decision records (ADRs)
  wandb-conventions.md
tests/
  unit/              Fast tests of single components
  integration/       Tests of components working together
  fixtures/          Small synthetic test inputs (not research data)
data/                Datasets (ignored by Git)
references/          Papers and authors' code, read-only (ignored by Git)
```

Directories are created only when they have content.
