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

Training uses RecBole models, data loaders, sampling, training and standard metrics.
Use your own datasets, preprocessing and user profiles.
Add custom model code when a research method requires it.
See [Training](docs/training.md) for configuration and model extensions.

## Structure

```text
src/recsysup/   Python package: models, evaluation, training, tracking, CLI
tests/          Unit and integration tests, synthetic fixtures
research/       Papers, issues, experiments (ticket, agent.md, report, artifacts/)
docs/           Decisions (ADRs) and conventions
data/           Datasets (ignored by Git)
references/     Papers and authors' code, read-only (ignored by Git)
```
