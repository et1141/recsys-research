---
status: proposed
---

# 0005 - Independent SQLite extraction store

## Decision

Keep feature extraction independent of recommendation training. Use one client
process with bounded concurrent requests to the JEV fleet and one local SQLite
writer. Retain full request results and separate per-feature JSON answers.

Identify inference by exact text, operator-supplied model ID and metadata,
versioned feature definitions, full joint question recipe, and character window.
Preserve dataset review IDs separately.
Persist adaptive split trees and commit each validated window atomically.

## Rationale

The fleet already distributes inference. A distributed client task queue is not
needed. SQLite fits a single writer and can resume without a database server.
Full question context belongs to provenance because the native model answers
questions jointly. Typed JSON preserves the distinct NOUL, choice, and score
response fields.

## Alternatives considered

- Shared network SQLite: WAL requires same-host access.
- PostgreSQL with worker leases: unnecessary for the current single-client scope.
- One result per review with fixed feature columns: prevents incremental feature
  sets and conflates output schemas.

## Consequences

Consistent SQLite snapshots provide inputs for downstream training-only filtering
and profile aggregation. A new recipe starts a separate inference identity and
preserves previous results. Legacy results need an explicit provenance-preserving
import. The operator must deploy a homogeneous fleet for the supplied model
identity. Native model names and worker IDs are retained as evidence.
See [usage and recovery](../extraction.md).
