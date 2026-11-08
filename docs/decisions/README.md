# Architecture decision records

An ADR records one significant decision about the repository: what we chose, why, and what follows from it.

## Rules

- Write an ADR only for general decisions with lasting effects, such as the framework, package structure, or data storage. Decisions for one experiment belong in its ticket or `agent.md`.
- One file per decision: `NNNN-<slug>.md`, numbered in order.
- Keep it short. Sections: Decision, Rationale, Alternatives considered, Consequences. Omit sections that add nothing.
- Put the status in the front matter: `proposed`, `accepted`, or `superseded`.
- Do not rewrite an accepted decision when it changes. Write a new ADR, and mark the old one `superseded` with a link to the new one.
