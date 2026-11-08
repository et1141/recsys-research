# 0001 — Single Python package

## Status

Accepted.

## Context

RECSYSUP is research code maintained by one researcher. It contains method implementations, shared evaluation code, and run plumbing. These parts share one dependency stack and change together.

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
- Methods with incompatible dependency stacks cannot coexist. Split the package only for clear technical reasons: incompatible dependencies, independently reusable components, or excessive coupling. Record such a split in a new ADR.
