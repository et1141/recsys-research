---
status: superseded
---

# 0002 — Training stack: RecBole

Superseded by [0003 - Native RecBole execution](0003-recbole-execution.md).

## Decision

Use RecBole for data loading, training, and evaluation. Implement project methods as custom RecBole models in `src/recsysup/models/`.

## Rationale

RecBole provides standard ranking evaluation and many baselines, so results stay comparable across experiments without writing this code ourselves. Custom models need only a small subclass.

## Alternatives considered

- **Own training and evaluation code.** Full control, but every baseline and metric must be written and verified by us.

## Consequences

- RecBole 1.2.x does not support NumPy 2. Call `recsysup.recbole_compat.apply_numpy2_compat()` before importing `recbole`.
- PyTorch is installed from the CUDA wheel index configured in `pyproject.toml`.
