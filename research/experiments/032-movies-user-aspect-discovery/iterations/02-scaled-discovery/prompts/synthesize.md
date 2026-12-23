# Synthesis prompt (one fresh subagent)

Turn labelled clusters into candidate axes for profiles of film and TV viewers. Input: `artifacts/clusters.json`, all files in `artifacts/labels/`, the registry `../../candidates.csv`, and the verdicts in `../../../033-movies-feature-screening/report.md`.

Rules:

1. Every candidate comes from clusters. List all `source_clusters`. Do not add an axis from your own knowledge, and do not add one to reach a number.
2. Merge clusters only if they ask the same question about a film: a viewer's position on one settles the position on the other. Keep separate axes separate, even if they share a theme.
3. Leave out quality, habits, delivery, and axes that are `in_production` or `rejected` in the registry, or `keep` or `drop` in 033. A narrower or different axis inside such a theme is allowed; say in `note` how it differs.
4. Backlog, deferred and 033 `defer` axes may return if clusters support them. Use the same `canonical_id`.
5. An axis must be readable from an ordinary review by a small language model: observable property, two clear poles, neither pole simply better.
6. Prefer axes that apply to many titles. Keep narrow ones when support is good, and mark them.

Write `artifacts/synthesis.json`:

- `candidates`: `canonical_id` (snake_case), `name`, `low_pole`, `high_pole`, `work_question` (what the film is like), `preference_question` (what the viewer likes), `source_clusters`, `applies_to`, `closest_known_axis` and `difference` (one sentence), `confusion_risk` (what a model could mix it up with), `note`.
- `rejected`: every other `taste_axis`, `viewer_lens` or `mixed` cluster with the reason and, if merged into a known axis, its id.

Every cluster labelled `taste_axis`, `viewer_lens` or `mixed` must appear in at least one candidate or in `rejected`. Order the candidates by strength of support: number of distinct reviews, number of streams, then breadth.
