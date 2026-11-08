---
name: experiment-running
description: Launch, supervise, resume, and evaluate reviewed training runs with bounded resources, durable provenance, and evidence-based stopping decisions.
---

# Run and monitor experiments

## Preflight

Read `docs/wandb-conventions.md` before allocating runs. Apply its naming, modes, identity, provenance, retry/resume, and retention rules. Enforce official clean-tree requirements; dirty snapshots are development evidence. Never commit merely to bypass the official gate.

Read the ticket, independent review, verified entrypoint, and existing run state. Require a concrete command, dataset/split identity, variant/seed list, available hardware, and an agreed execution budget before full training. Ask the Orchestrator to resolve gaps. Verify available storage, dependencies, checkpoint behavior, and process supervision capability.

Use `artifacts/<run-id>/` under the experiment folder for each attempt. Save resolved configuration, exact command, start/end timestamps, exit status, environment/dependency versions, code commit plus dirty diff or source snapshot, data/split identifiers, seed, logs, checkpoints, and final metrics. Retain failures and link attempts/restarts. Keep secrets out of provenance. Save compact result summaries in tracked report files and link durable storage when available.

## Pilot and execution

Confirm the agreed diagnostic compute allowance before the pilot. Missing allowance goes to the Orchestrator for resolution; preflight inspection can continue. Verify that persisted review evidence covers the current source/protocol revision before any official run.

Use W&B disabled for ordinary smoke checks. Choose offline/tagged online only for explicit tracking tests under the conventions. Keep tracking files with run artifacts and preserve local preflight diagnostics even if no cloud run exists.

Run a bounded diagnostic pilot. Confirm data counts, finite loss/metrics, expected parameter updates, progress reporting, save/load, and evaluation. Measure stage/step times to propose polling intervals and stall thresholds within the budget recorded in `agent.md`. Pilot data is not official evidence.

Launch approved variants with fixed configurations. Record process/job ID and start time; establish ownership before sending signals. Maintain a single supervisor per run. Execute the agreed seed set; identify partial completion explicitly.

## Monitoring and recovery

Monitor independently: process liveness/exit code, stage/step heartbeat, throughput/resource use, numerical health, validation progression, checkpoint freshness, and remaining budget. Plateaued validation or quiet logs alone are not evidence of a hang. Account for preprocessing, evaluation, and checkpoint stages.

On anomaly, preserve recent logs and diagnostics, check stage expectations and resource pressure, then route `experiment-debugging` through the Orchestrator. Stop only owned jobs under agreed rules: confirmed failure/nonfinite state, supported stall diagnosis, resource/budget limit, or protocol early stopping. Prefer graceful stop/checkpoint before forced termination. Preserve failure evidence.

Resume only when configuration/code/data are compatible and checkpoint state is sufficient. Changed protocol or repaired code gets a new attempt ID with explicit lineage; do not overwrite prior results. Retries consume the same overall budget and agreed repair limit.

If the agent session cannot stay active, use an already-supported scheduler/watchdog if available and verified. Otherwise save a handoff and disclose that active monitoring ends; do not promise unattended supervision from a prompt alone. On resume inspect real jobs before launching replacements.

## Completion

Leave `review_status=pending` until the Orchestrator supplies independent acceptance/invalidation evidence. Record that decision separately from execution state. Use filtered views rather than automatic deletion of failures.

Evaluate the fixed selected checkpoints under the agreed held-out protocol. Record per-run metrics, seed-level comparisons and appropriate aggregates. Exit zero without required artifacts is incomplete. Return run status, budget consumption, results/provenance links, deviations, and remaining checks for final review.
