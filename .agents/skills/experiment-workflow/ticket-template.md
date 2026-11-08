# Experiment ticket fields

Use the existing numbered folder and matching Markdown filename convention. Follow `research/experiments/README.md` for the split between the ticket and `agent.md`.

## Ticket (`<NNN-slug>.md`, for the researcher)

- Status and TL;DR: question and intended comparison.
- Steps: datasets, compared variants, metrics, and optional controls, in plain language.
- Done when: scientific fidelity, reproducibility, all required comparisons, final report.
- References: paper, reference code, paper note.

## Agent state (`agent.md`)

- Progress: current phase, next action, blocker.
- Protocol details: dataset/version, preprocessing, split, seeds, tuning and checkpoint selection, permitted deviations.
- Execution budget: hardware/location, time/resource cap, pilot allowance, retry limit, stopping rules. Mark unresolved choices explicitly.
- Decisions: dated choice, rationale/source, authority, affected runs.
- Reviews: phase, verdict, remaining blockers, executed checks, reviewed revision.
- Runs: run IDs, paths, and links to report and durable artifacts; keep raw logs out.
- Known issues: reference-code defects and open ambiguities.

Create only sections needed for the task. Do not invent accepted choices or completed work to populate a template.
