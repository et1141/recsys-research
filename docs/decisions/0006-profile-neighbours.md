---
status: accepted
---

# 0006 - Shared profile neighbourhoods

## Decision

Build profile neighbourhoods in one data module. Select neighbours and assign weights before model training. MF and LightGCN consume the same saved graph when their ordered user IDs match.

Support top-K, threshold, and top-K with threshold. Support uniform and cosine weights. A threshold-only graph includes all eligible users; it has no hidden K limit.

Use compact row-based storage for new graphs and bounded aggregation for the weighted mean. Keep the existing dense graph loader and checkpoint support.

## Rationale

Selection and weighting depend on profiles, not on the recommender. Threshold graphs have variable degree. Rectangular padding and a batch-by-degree-by-dimension tensor can waste memory.

## Consequences

- Save exact user IDs, source identity, selection options, numerical recipe and graph statistics with each new artifact.
- Keep the existing mean penalty and full neighbour gradients.
- Preserve historical graph recipes and pinned artifacts. A new numerical recipe must not replace them silently.
- This decision does not select datasets, tuning settings or compute budgets.
