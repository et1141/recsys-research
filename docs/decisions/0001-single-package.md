---
status: accepted
---

# 0001 — Single Python package

## Decision

Use one Python package:

- Distribution name: `RECSYSUP`.
- Import name: `recsysup`.
- Source layout: `src/recsysup/`.
- Build and dependency management: uv, with `uv.lock` committed.

Methods go under `src/recsysup/models/`. Shared code goes under `data/`, `training/`, `evaluation/`, or `tracking/` by responsibility.

## Alternatives considered

- **uv workspace with several packages** (for example, one per method). This adds packaging and version coordination work without a current benefit.
- **Flat layout without `src/`.** Tests could then import the working directory instead of the installed package and hide packaging errors.

## Consequences

- One lock file and one environment for all code.
- Add another package only when there is a real reason, for example a very different family of methods with its own dependency stack, independently reusable components, or excessive coupling. Record such a change in a new ADR.
