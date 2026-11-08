# 0002 — Training stack and configuration for experiment 001

## Status

Items 1, 2, and 4 are superseded by [0003](0003-recbole-and-ranking-metrics.md). Item 3 (configuration) remains accepted.

## Context

Experiment 001 reproduces PEMF-CD, a rating-prediction method. The paper reports RMSE and MAE. The authors' reference implementation is numpy code that runs on a CPU. Each run uses one configuration; hyperparameter sweeps are not planned for this experiment.

## Decision

1. **Training stack (D-001).** Port the reference PEMF code to a maintained module in `src/recsysup/models/pemf/`. Use numpy, scipy, and numba. Keep the reference code unchanged in `references/` as evidence, and document each necessary correction with its source location.
2. **No RecBole (D-002).** Do not use RecBole for experiment 001.
3. **Configuration (D-004).** Write run configurations in TOML. Read them with the stdlib `tomllib` module and validate them with dataclasses in `recsysup.training.config`. Reject unknown keys, missing keys, and wrong types. The resolved configuration is hashed as SHA-256 of its canonical JSON form (sorted keys, no whitespace), so the hash does not depend on key order or file layout.
4. **Metrics.** All experiments compute RMSE and MAE with `recsysup.evaluation.rating`, so that results stay comparable.

## Alternatives considered

- **RecBole.** Its defaults and evaluation pipeline target ranking tasks. Experiment 001 needs rating prediction with paper-specific training. Adapting RecBole would hide paper behavior behind framework defaults. Reconsider RecBole for later ranking experiments.
- **PyTorch reimplementation.** It adds a large dependency and changes numerical behavior relative to the reference code, without a benefit for a CPU numpy model.
- **Hydra, OmegaConf, or pydantic for configuration.** They add dependencies and features (composition, sweeps, interpolation) that single-run configurations do not need.
- **YAML configuration.** It needs a third-party parser; TOML is in the standard library.

## Consequences

- No configuration dependency. Validation code is small and explicit; each model validates its own `[model.params]`.
- `tomllib` cannot write TOML, so the resolved configuration is stored as JSON in each run directory.
- Dependencies: numpy (metrics and the PEMF port) and wandb (experiment tracking, Section 7 of plan.md). scipy and numba are added with the PEMF port, when the code needs them.
- A later experiment that needs ranking metrics, GPU training, or sweeps needs a new decision. Record it in a new ADR.
