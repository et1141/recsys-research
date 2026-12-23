# EXP-032 iteration 02 · Agent state

**TL;DR.** Same pipeline as iteration 01 with about four times more discovery reviews. Goal set by the researcher: 42 sensible axes in total. One axis is one `work` + `preference` pair (or one single question, such as genre).

**Phase:** done (2026-12-23). **Next:** the researcher decides on the recommendations in [report.md](report.md). **Blocker:** none.

## Target

- Accepted before this iteration: 15 axes (11 in production, 4 `keep` from [033](../../../033-movies-feature-screening/report.md)).
- Needed: 27 more. If fewer axes pass the gates, report the real number. Do not fill the list with weak axes.
- Every candidate must come from clusters of review mentions. Each one lists its source clusters. No axis is invented by the orchestrator or by a synthesis agent.

## Protocol (fixed 2026-12-23, before any discovery output)

1. **Sampling.** Pre-2012 reviews, partition `D` with the split seed of iteration 01. Exclude every review used in iteration 01 and every user in the 033 sample. New sampling seed 2026122302.
   C0: 600 single reviews (60 per star and history bucket). C1: 240 same-film pairs. C2: 120 viewers with 4 films each. C3: up to 160 pairs of similar viewers who differ by 3 stars or more. About 1,880 reviews in 32 batches.
2. **Extraction.** One fresh subagent per batch. Prompts give no film-aspect examples and do not show the registry.
3. **Clustering.** Mentions of iterations 01 and 02 together, MiniLM embeddings, average linkage on cosine distance. Threshold chosen by a rule written before the run.
4. **Labelling and synthesis.** Fresh subagents label every cluster (taste axis, known axis, quality, habit, noise, mixed). A synthesis subagent merges labelled clusters into candidates. A script checks that all source clusters exist and computes the support.
5. **Blind audit.** 200 reviews of the 033 sample with user and film both in `H`, so disjoint from discovery. Annotators do not see model answers.
6. **Pilot.** Clef-Flash on opus3 (two RTX 3080), 10 questions per request ([034](../../../034-jev-question-grouping/report.md)), on a user-complete subset of the 033 sample, so old and new answers can be compared on the same reviews.
7. **Selection.** Gates below, then a greedy choice. The two `defer` axes of 033 are tested with the same gates.

## Selection gates (fixed before the pilot)

- Coverage: `work` or `preference` stated in at least 5% of dense-panel reviews.
- Signal: `work` film ICC at least 0.30, or lower 95% bound of the film-adjusted `preference` viewer ICC above 0.
- Not a star proxy: star eta-squared below 0.35 for `work` and for `preference`.
- Not redundant: `|r| < 0.70` against every accepted axis, `work` with `work` and `preference` with `preference`, where both are stated in at least 100 reviews. Between two redundant candidates keep the better one.
- Order: mean rank of `preference` viewer ICC, `work` film ICC, `preference` coverage and low maximum `|r|`.

These gates select usable features. They do not prove a gain in recommendation.

## Environment

Worktree `.claude/worktrees/exp032-iteration-02`; `data/local` and `data/raw` are links to the main checkout. Python: `KMP_USE_SHM=0 OMP_NUM_THREADS=1 PYTHONPATH=/Users/adrianwalczak/Files/recsys-research/.venv/lib/python3.12/site-packages:src /opt/homebrew/bin/python3.12`.

## Decisions

- 2026-12-23: C3 has 101 pairs, not 160. Only 194 pairs in `D` meet the criteria, and each viewer and film may appear at most twice. No criterion was relaxed.
- 2026-12-23: 32 fresh Sonnet subagents extracted the mentions, one per batch. All 32 outputs pass `check_output.py` (known ids, verbatim quotes).
- 2026-12-23: C1 and C3 mentions need a quote from both viewers. One-sided mentions were dropped, so C3 gives fewer mentions than in iteration 01.
- 2026-12-23: threshold 0.46 chosen by the rule. One cluster (`k000`, 69 comedy mentions) mixed several axes. After seeing this, a rule was added: clusters above 30 mentions are cut again at 0.36. Only `k000` is affected.
- 2026-12-23: 210 clusters labelled by 10 fresh subagents.
- 2026-12-23: synthesis gave 37 candidates; an independent reviewer read all cluster members and changed it to 38 (two removed, three added, several false merges undone). Every candidate lists its evidence mentions. The first version is `artifacts/synthesis_v1.json`.
- 2026-12-23: `ideological_partisanship` is tested again. The registry had rejected it for zero mentions; now it has 10 supporting units.
- 2026-12-23: preference questions use the strict gate ("First find a phrase ..."), as the researcher prefers. This differs from most 033 questions.
- 2026-12-23: `adaptation_fidelity` and `humor_subtlety` are asked again in other packs. In 033 answers they correlate above 0.70 with axes of the same request. The new answers count for the selection; the old ones are reported beside them.
- 2026-12-23: the selection stops at 27 new axes. Further axes that pass are kept as `reserve`.

## Pilot sample

7,002 reviews of the 033 sample: 400 dense viewers with all 15 reviews and 306 short-history viewers. 200 of them are the blind audit set (viewer and film in `H`). Data in `data/local/exp032-i2`. Annotators see the same text as the model, cut at 4,500 characters (3 reviews are cut).

## Runs and labels

- Pilot: jobs 22300 (smoke) and 22301 (full, 5 h 17 min), opus3, two RTX 3080, context 4096. 1,168 answer files, no failures. Digests: `data/local/exp032-i2/logs/`. Remote root `/Ziob/333490/recsys-runs/032-i2-pilot`. Submit the same sbatch again to resume. Outputs go to `data/local/exp032-i2/out/pack-XX/`.
- Blind audit: 200 reviews labelled by 10 fresh subagents and frozen before any model answer was read (`artifacts/audit_labels.sha256`). 26 of the 38 axes have `work` evidence in fewer than 6% of the reviews.
- Artifacts with review texts are not in Git. Backup: `data/local/exp032-i2/artifacts-backup`.

## Results and reviews

- Selection with the fixed gates: 15 of 38 pass. The target of 27 was not reached. No gate was changed.
- Independent review (fresh subagent, own code in `artifacts/review/`): metrics confirmed within 1e-5; the claim "15 viewer axes" is not supported because many preference answers have no evidence in the text.
- Report review (second fresh subagent): numbers confirmed; it added the missing link to 034, the reviewer verdicts in the TL;DR and corrected the recommendations.
- Post hoc, after the review: blind reading of 270 answers from accepted and new axes (`reading_check.py`), the same selection with a certainty cut of 0.65 (10 axes) and 0.8 (6 axes), and 72 more answers for these six axes. These checks do not replace the official selection.
- `analyze_pilot.py` got the options `--known` and `--out-name`; the output at 0.5 is byte-identical to the first run. After the runs, lint fixes that do not change behaviour were made in `prepare_discovery.py`, `cluster_mentions.py` and `split_large.py`.
- Registry: `update_registry.py` also records the verdicts of 033. The registry test of iteration 01 now accepts the status of its pairs after a pilot.
- The scripts read files of 025, 033 and iteration 01 that are not in Git.
