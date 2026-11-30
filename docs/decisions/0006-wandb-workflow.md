---
status: proposed
---

# ADR 0006: Separate W&B comparison from artifact recovery

## Rationale

Experiments run on several machines. Researchers need one place to inspect
results and filter methods, variants, seeds, and protocols. The ISS-003 plan
also includes durable artifact storage, historical migration, and recovery.
Those tasks have different verification requirements and can ship separately.

## Decision

Use the existing `recsysup` project and experiment group identity. Add flat
method/provenance fields to the maintained training path and a small saved-view
generator. Keep tags for status. Require a data/protocol cohort for comparison
views, and keep an unrestricted diagnostic view. Do not aggregate retries or
infer baseline pairs automatically.

Retain valuable checkpoints and costly inputs with exact references. Implement
automatic artifact transfer and verified restore in a separate PR. Metric
logging alone does not meet the durable retention requirement.

## Consequences

Researchers can adopt consistent filters and panels without a storage framework
or historical data rewrite. Existing runs and files remain usable. Official
eligibility, epoch-curve forwarding, automated baseline enrichment, remote
results import, artifact lineage, and recovery still require explicit work.
The [workflow](../wandb-workflow.md) states the implemented boundary and daily use.
