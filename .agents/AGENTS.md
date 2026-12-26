# RECSYSUP — Agent Instructions

## Project

RECSYSUP is my research workspace for recommender systems, supporting experiments, paper implementations, and my master's thesis.

I value scientific correctness, reproducibility, simplicity, and clear research documentation.

## Principles

- **Research first.** Build only what supports actual research needs.
- **Keep it simple.** Prefer straightforward code over abstractions and unnecessary infrastructure.
- **Reuse existing tools.** Do not reinvent functionality available in suitable libraries.
- **Verify scientific correctness.** Working code is not proof of a faithful implementation.
- **Make methods work; do not copy errors.** Use a paper to understand and test its idea, not as a protocol to copy. If the paper or its code does something clearly wrong (for example, invalid metrics, data leakage, or a weak evaluation), use the correct approach instead. Keep the core idea of the method unless the experiment tests a change to it. Record each deviation and its reason.
- **Ensure reproducibility.** Official experiments must be traceable to code, data, configuration, and environment.
- **Document research.** Keep concise records of questions, hypotheses, experiments, results, and conclusions.
- **Ask before major decisions.** Understand my requirements before choosing significant architectural solutions. Present trade-offs and ask focused questions when necessary.
- **Challenge assumptions.** Do not blindly agree with my proposals. Suggest simpler or better alternatives when justified.
- **Avoid unnecessary work.** Do not create fake experiments, placeholder benchmarks, or speculative features.
- **Keep global documentation timeless.** AGENTS.md, README.md, and architecture docs describe enduring conventions. Put current state, tasks, and progress in issues or tracking files.

## Communication
- Use clear, direct, concise language.
- Write all files in English: code, documentation, and any other files.
- Follow ASD-STE100 writing principles where practical.
- Answer simple questions briefly.
- Add TL;DR to long explanations.
- State uncertainty and limitations explicitly.
- Avoid unnecessary praise, filler, and lengthy summaries.
- Before writing or editing a pull request description, read [the repository PR description skill](skills/pr-description/SKILL.md) and give it precedence over generic PR templates.

## Development

- Follow the repository specification and established conventions.
- Make small, focused changes.
- Use established libraries when appropriate.
- Write meaningful tests and run them.
- Do not claim that unexecuted tests passed.
- Do not introduce new dependencies or architectural abstractions without justification.
- Record significant decisions in `docs/decisions/`.
- Make small commits that are easy to revert.
- Fold small fixes (e.g. a typo) into the last commit with `--amend` if it is not pushed yet. Keep pushed history unchanged.
- Preserve reference implementations as evidence. Put maintained implementations in the project package; document necessary corrections and their source locations.

## Agent collaboration

- Use independent review for research-critical changes.
- Delegate bounded tasks when separate context or expertise improves the outcome.
- Do not use multiple agents for trivial tasks.
- Report unresolved issues and verification results.

## Experiment workflow

- When asked to refine a research idea, execute an experiment ticket, or resume an experiment, read `.agents/skills/experiment-workflow/SKILL.md`.
- Write experiment outputs as defined in `research/experiments/README.md`.
- Keep the ticket short and readable for the researcher. Put agent working state (progress, decisions, reviews, runs) in `agent.md` beside the ticket.
- Run every training through `recsysup train` (exploration) or `recsysup exp` with `spec.toml` (experiments); read `docs/training.md`. Never add per-experiment run scripts.
- Before launching feature extraction, check `recsysup features status` and `recsysup features dry-run` to inspect existing coverage and avoid redundant GPU work.
- Run every cluster feature extraction through `recsysup extract` (`run` or `prepare` → `launch` → `watch` → `ingest`); read `docs/extraction.md` and `docs/decisions/0009-unified-cluster-extraction.md`. Never add ad-hoc extraction scripts.
- All extraction run directories live under `/Ziob/333490/recsys-runs/extractions/<run_id>/` (relative symlink for `--shards-dir`). Keep reusable feature schemas and state files in `configs/features/` rather than old experiment folders (`032`/`033`). Ingest completed runs into the Parquet feature store (`docs/decisions/0008-parquet-duckdb-feature-store.md`). Leave `recipes.description` empty unless recording non-obvious context (why created, what changed, what selected it); never repeat feature lists, model names, or pack size.
- When implementing tracking, launching runs, or reviewing results, read `docs/wandb-conventions.md`.
