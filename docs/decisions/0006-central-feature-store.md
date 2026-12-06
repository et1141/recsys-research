---
status: proposed
---

# 0006 - One central feature store built from run databases

## Decision

Keep every extracted review feature in one SQLite file with the extraction store
schema (version 1). Each run still writes its own local database with one writer.
`python -m recsysup.extraction.merge` (or `just merge-features`) copies finished run
databases and backups into the central store. The central copy on the shared disk
is read-only for users; Datasette (`just features-ui`) browses it.

The store answers the researcher's questions directly:

- `feature_catalog` view: feature, version, output type (NOUL, choice, score),
  description, question and criteria.
- `models`: the immutable model identity, including runtime and hardware metadata.
- `recipes`: the full joint question set sent in one request, so batching is part
  of the provenance (`coverage.questions_per_request`).
- `answers`: one typed JSON value per window and feature version.
- `coverage` table: dataset x feature version x model x recipe, with the number of
  reviews that have answers.

## Rationale

Eight of ten earlier databases already use this schema, and the merge needs no
server. Inference, not storage, limits throughput. Several clients writing one
SQLite file on NFS would risk corruption, so writes stay local and the merge is the
single writer of the central file. Merging is idempotent and rejects a changed
definition or review text under an existing key.

## Alternatives considered

- PostgreSQL server: supports many writers, but needs a service that the cluster
  does not provide. Not needed while each run has one client.
- One shared SQLite file written by all runs: unsafe on NFS.
- Parquet or DuckDB exports: useful later for analysis; not a source of truth.

## Consequences

A run is visible centrally after a merge. Legacy results enter through explicit
converters (`scripts/import_legacy_009.py`) that keep native answers and mark
missing request bodies. Source dataset names can be mapped to one central name at
merge time. Old per-run copies can be removed after the central store is verified;
the shared disk is nearly full. Full request and response JSON is kept, so the
store is large (about 43 KB per window for the 18-feature recipe).
