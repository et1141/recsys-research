---
status: accepted
---

# 0003 - Native RecBole execution

## Decision

Use RecBole for baseline models, data loading, sampling, training, stopping and standard metrics.
Use project code for data preparation, profiles and research methods.
Add a data or trainer adapter only when the method requires it.
Dataset sources are unrestricted.

## Rationale

Shared library code reduces maintenance and keeps baseline behavior consistent.

## Consequences

- Model extensions contain research losses or architecture changes.
- LightGCN needs a SciPy adjacency fix. Its propagation and prediction remain native.
- RecBole 1.2.0 requires pandas 2.x and the existing NumPy compatibility helper.
- Native ties, stopping and checkpoint selection differ from the previous implementation.
  Use the ranking v4 protocol IDs for the maintained ranking runners.
- The dedicated SASRec workflow is deferred to a separate review.
- Keep archived source with historical checkpoints and results.

See [Training](../training.md) for usage and limits.
