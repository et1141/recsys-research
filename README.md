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
just train-config <config>  # run training; options: --mode, --wandb
just                        # list all commands
```

For remote GPU setup and bounded experiment execution, see [Modal execution](docs/modal.md).

## Structure

```text
src/recsysup/   Python package: models, evaluation, training, tracking, CLI
tests/          Unit and integration tests, synthetic fixtures
research/       Papers, issues, experiments (ticket, agent.md, report, artifacts/)
docs/           Decisions (ADRs) and conventions
data/           Datasets (ignored by Git)
references/     Papers and authors' code, read-only (ignored by Git)
```
