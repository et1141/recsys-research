---
name: experiment-workflow
description: Refine a research idea into a local experiment ticket, or orchestrate an existing ticket through implementation, independent review, training, evaluation, and reporting.
---

# Experiment workflow

The main agent is the Orchestrator. Read the ticket, root instructions, and `research/experiments/README.md`. Preserve existing scope and output conventions. Setup requests configure this workflow; they do not start experiments.

## 1. Establish the experiment contract

Inspect available sources, code, and data before asking factual questions. Ask focused questions only for unresolved choices. Propose defaults with reasons and group dependent decisions sensibly.

Resolve conflicts between ticket wording and repository policy before affected edits. A request to fix reference-code defects normally means documenting the defects and applying corrections in maintained code while preserving original evidence; clarify if the requested outcome requires modifying the reference copy itself.

Keep the ticket short and readable for the researcher: question, steps, compared variants, metrics, optional controls, and completion criteria. Record agent-facing details in `agent.md` beside the ticket: dataset and split details, seeds, tuning/checkpoint selection, compute environment, wall-time/resource budget, allowed repair attempts, scope exclusions, and completion evidence. Unknowns remain explicitly unresolved. Read `ticket-template.md` when creating a ticket or `agent.md`; extend existing files without replacing their content.

Agree material choices before full training. Existing user authorization persists. Routine fixes that preserve the agreed protocol may proceed without new approval. Changes to research goals, datasets, split, metrics, scientific objective, major architecture, paid resources, or budget require the user's decision unless the ticket explicitly delegates a bounded choice. Researcher recommends and documents evidence; Orchestrator enforces these boundaries.

Include a bounded diagnostic allowance before training pilots or tiny-data learning runs, not just before full training. Reuse an already agreed allowance. Source inspection and ordinary lightweight code tests can proceed while compute choices are unresolved.

## 2. Research and implement

For a new paper or unresolved scientific interpretation, delegate Researcher with `paper-to-spec`. For a well-specified existing method, reuse verified notes.
Have Reviewer check research-critical protocol assumptions before implementation. Delegate Implementer with `research-implementation`; use bounded Researcher consultations for ambiguities. Parallelize only independent tasks with nonoverlapping ownership. Role instructions are in `.codex/agents/` (researcher, implementer, reviewer, experiment-runner); pass them explicitly if named custom agents are unavailable.

Completion: source-backed specification, runnable data/model/train/evaluate path, meaningful verification evidence, and documented deviations. A plausible summary alone is insufficient.

## 3. Review and run

Delegate a fresh Reviewer with `research-review`. Send source material and the protocol, not a desired verdict. Blocking findings return to the relevant owner; re-review affected behavior after fixes. Training is gated on resolved blockers, concrete run commands, and an agreed budget.

Delegate Runner with `experiment-running`: diagnostic pilot first, then authorized runs, monitoring, and held-out evaluation. If an anomaly occurs, use `experiment-debugging`; give the diagnostic task to Implementer for code issues or Researcher for scientific uncertainty. Keep one active owner for each run. Do not start unbounded repair/retry loops.

## 4. Interpret and close

Follow `docs/training.md` and `docs/wandb-conventions.md` for result eligibility and comparisons. The experiment is one `spec.toml` beside the ticket. Have Runner tag runs `invalid` only from independent review evidence. Keep failed planned attempts visible in reports; aggregate independent seeds rather than retries. Organize views through filters and apply the documented cleanup authorization rules.

Researcher interprets results against the original question, including negative or inconclusive findings. Reviewer verifies metric provenance and claim scope. Orchestrator writes `report.md` beside the ticket when warranted: TL;DR answer, comparison table, useful plots, interpretation, deviations, limitations, and reproduction commands with artifact links. All files are English.

Mark done only when ticket acceptance criteria and final review pass. A negative result can be complete. Missing runs or exhausted budgets mean partial/blocked with explicit evidence, not success.

## Subagent context and lifetime

Delegation means starting a real subagent through the runtime's agent tools. Reading a role or skill in the main thread does not create a subagent. If delegation is unavailable, state that limitation; do not present sequential role-playing as independent work.

Start new subagents with a fresh context, without inheriting the parent conversation (`fork_turns="none"` when supported). Provide the role instructions, bounded assignment, applicable repository instructions, relevant file paths, accepted decisions, ownership boundaries, expected evidence, and completion criterion. Send the minimum context needed to do the work, not the entire conversation.

One writer owns each file at a time. Only the Orchestrator updates the ticket and `agent.md`, integrates decisions, and dispatches agents; subagents return findings to the Orchestrator.

Reuse an existing subagent for a direct continuation of its assignment: a question about the same paper interpretation, a correction to its implementation, or monitoring the same run. Keep its runtime identifier in the Orchestrator's session context. When idle, use the runtime's follow-up/resume mechanism (`followup_task` when available) to start another turn with its retained context. Use messaging for coordination with a running agent. Before follow-up, report relevant file/protocol changes and require it to read current files rather than trust stale memory.

Start a fresh subagent for an unrelated question, a different experiment, or a distinct investigation, even when the role is the same. Start independent reviews in fresh contexts; a targeted recheck of that review's findings may reuse its reviewer. Replace an overloaded or anchored context with a fresh agent given the current evidence and open question. Reuse is for continuity, not a permanent agent per role.

Keep only agents with a foreseeable continuation available, within runtime limits. Release completed agents when supported and slots are needed. Before replacing a Runner, explicitly transfer job ownership; never leave two supervisors controlling one run. A new session must not assume old agent identifiers remain resumable.

Keep agent IDs, message history, and dispatch bookkeeping in session context. Do not create agent registries, conversation dumps, per-agent journals, or handoff files in the repository. Persist only useful research decisions, evidence, blockers, and next actions in the existing paper note, `agent.md`, or report. Update those documents in place and link run artifacts instead of duplicating them. On a fresh session, reconstruct the assignment from these canonical files.

## Durable state and handoffs

Keep ticket status (`todo`, `clarifying`, `implementing`, `reviewing`, `running`, `analyzing`, `blocked`, `done`) in the ticket front matter. Keep current phase, next action, blocker, and concise dated decisions in `agent.md`, current at phase boundaries. Link detailed evidence instead of copying logs. Maintain run IDs and paths in `agent.md` and the report; store machine outputs under that experiment's `artifacts/`.

Record each independent review's phase, verdict, remaining blockers, executed checks, and reviewed source/protocol revision in `agent.md`. Use a commit plus dirty-state fingerprint or a source snapshot when necessary. After interruption, verify that approval covers the actual code/configuration to be run; changed research-critical behavior requires targeted re-review. A status label alone is not approval evidence.

On resume, inspect actual process/run state before launching anything. Do not duplicate an active run. Preserve existing changes and inspect Git state before commits; never rewrite shared history to tidy it. If Git is absent, record that provenance limitation and arrange versioning before official runs.

If supervision cannot remain active, explicitly report the handoff and monitoring gap. A background process alone does not mean an agent continues monitoring. Save enough state for another session to resume.
