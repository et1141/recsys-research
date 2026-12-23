# EXP-032 — cross-iteration state

## Iterations

| Iteration | Status | Notes |
|---|---|---|
| [01-method-c-plus](iterations/01-method-c-plus/agent.md) | done (2026-12-22) | Independent review `PASS WITH MINOR NOTES`. 10 pilot-ready pairs in two 8k-safe packs. Pilot: [033](../033-movies-feature-screening/report.md). |
| [02-scaled-discovery](iterations/02-scaled-discovery/agent.md) | done (2026-12-23) | 38 candidates, pilot on 7,002 reviews, 15 pass the gates (6 also at certainty 0.8). The target of 42 axes was not reached. |

## Rules

- Candidate registry: [candidates.csv](candidates.csv) (view: [candidates.md](candidates.md)). Update after every iteration; procedure in [iterations/README.md](iterations/README.md).
- Each iteration is self-contained under `iterations/NN-<slug>/` with its own `agent.md`, `report.md`, scripts and artifacts.
- 2026-12-22: Restructured from a single-run folder into iterations plus a central registry, at the user's request (more iterations planned).
