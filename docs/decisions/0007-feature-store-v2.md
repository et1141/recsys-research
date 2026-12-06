---
status: proposed
---

# 0007 - Feature store schema version 2

TL;DR: 6 tables, facts only. A named recipe identifies each extraction. The schema
drops `models`, `splits`, `coverage`, `feature_catalog` and `windows.request`.
Estimated central store size: about 9 GB instead of 32 GB (calculated from table
sizes, not measured).

## Schema

```mermaid
erDiagram
    features ||--o{ answers : "defines"
    recipes  ||--o{ windows : "produced"
    texts    ||--o{ reviews : "has source"
    texts    ||--o{ windows : "is read in"
    windows  ||--|{ answers : "returns"

    features {
        text id PK
        int version PK
        json definition "question, type, criteria"
    }
    recipes {
        text id PK "hash of definition"
        text name UK "e.g. mcd-18f-clef-2026-12"
        text model_id
        json model_metadata "quantization, weights hash"
        json definition "features, instruction, window policy, client version"
        text created_at
    }
    texts {
        text hash PK
        text text
    }
    reviews {
        text dataset PK
        text review_id PK
        text text_hash FK
    }
    windows {
        int id PK
        text text_hash FK
        text recipe_id FK
        int start
        int end
        json response "raw model output"
        text worker
        text completed_at
    }
    answers {
        int window_id PK
        text feature_id PK
        int feature_version PK
        json value
    }
```

| Table | One row is |
|---|---|
| `features` | one version of one feature question |
| `recipes` | one extraction: model, the questions asked together, instruction |
| `texts` | one distinct review text (shared across datasets) |
| `reviews` | one source review mapped to its text |
| `windows` | one model call on `text[start:end)` |
| `answers` | one feature value from one window |

## Flow

```mermaid
flowchart LR
    R["run directory<br/>run.json"] -->|just extract| L[("run database<br/>local disk")]
    L -->|backup every 30 min| B[("run backup<br/>/ziob")]
    B -->|"just merge-features (manual)"| C[("central store")]
    C -->|just features-ui| D["Datasette<br/>saved queries"]
    C -->|"select recipe.name,<br/>feature id, version"| T["training"]
```

## Rules

1. A feature is immutable. A change to its question, type, criteria or level order
   needs a new `version`.
2. A recipe is one extraction. Another model or another set of questions in one
   request needs a new recipe, because the model answers the questions jointly.
   The operator gives the `name` in `run.json`. The hash stays the key.
3. Downstream selects a value by `(recipe.name, feature_id, feature_version)`.
4. The store holds facts only. Coverage and the feature catalog are saved
   Datasette queries and the `scripts/feature_quality.py` report, not tables.
5. Reproducibility: the recipe holds the client version and source hashes, so the
   client can rebuild each request from the recipe and the text. `windows.response`
   keeps the raw model output. Full run databases stay in the run archive.

## Changes from version 1

| Removed | Reason |
|---|---|
| `models` | two columns in `recipes` are sufficient |
| `splits` | always empty; resumed runs split long texts the same way again |
| `coverage`, `feature_catalog` | derived, become stale; move to saved queries |
| `windows.request` (22.7 GB) | rebuilt from recipe and text |

## Open checks before migration

- Rebuild a sample of requests and compare them byte for byte with the stored
  `windows.request`. Remove the column only if they are equal.
- Migrate after the active MemoryCD run (schema v1) finishes. Update `store.py`,
  `merge.py`, `runner.py`, and add a v1 to v2 conversion for run databases and the
  central store.
