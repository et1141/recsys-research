---
name: experiment-running
description: Launch, supervise, resume, and evaluate reviewed training runs with bounded resources, durable provenance, and evidence-based stopping decisions.
---

# Run and monitor experiments

## Preflight

Read `docs/training.md` and `docs/wandb-conventions.md` before allocating runs. Launch runs only with `recsysup train` (exploration) or `recsysup exp run` (a ticket's `spec.toml`); never write run scripts. Slurm and Modal executors require a clean, committed tree.

Always set `--mem` manually as low as safely fits the workload (e.g. `8G`–`16G` per task; `recsysup` defaults to `16G`). Do not rely on Slurm's cluster default (`62.50G` per task on 64G nodes), which blocks the second GPU and limits concurrency to 1 task per node.

Read the ticket, independent review, verified entrypoint, and existing run state. Require a concrete command, dataset/split identity, variant/seed list, available hardware, and an agreed execution budget before full training. Ask the Orchestrator to resolve gaps. Verify available storage, dependencies, checkpoint behavior, and process supervision capability.

The pipeline saves resolved configuration, provenance, logs, checkpoints and metrics for each run under `$RECSYSUP_RUNS/<experiment>/<run_key>/` and in W&B. Retain failures. Keep secrets out of provenance. Save compact result summaries in tracked report files.

## Pilot and execution

Confirm the agreed diagnostic compute allowance before the pilot. Missing allowance goes to the Orchestrator for resolution; preflight inspection can continue. Verify that persisted review evidence covers the current source/protocol revision before any official run.

Use `--wandb disabled` for local smoke checks and `exp run --smoke` (1 epoch, `job_type=smoke`) before a grid. Keep tracking files with run artifacts and preserve local preflight diagnostics even if no cloud run exists.

Run a bounded diagnostic pilot. Confirm data counts, finite loss/metrics, expected parameter updates, progress reporting, save/load, and evaluation. Measure stage/step times to propose polling intervals and stall thresholds within the budget recorded in `agent.md`. Pilot data is not official evidence.

Launch approved variants with fixed configurations. Record process/job ID and start time; establish ownership before sending signals. Maintain a single supervisor per run. Execute the agreed seed set; identify partial completion explicitly.

## Monitoring and recovery

Monitor independently: process liveness/exit code, stage/step heartbeat, throughput/resource use, numerical health, validation progression, checkpoint freshness, and remaining budget. Plateaued validation or quiet logs alone are not evidence of a hang. Account for preprocessing, evaluation, and checkpoint stages.

On anomaly, preserve recent logs and diagnostics, check stage expectations and resource pressure, then route `experiment-debugging` through the Orchestrator. Stop only owned jobs under agreed rules: confirmed failure/nonfinite state, supported stall diagnosis, resource/budget limit, or protocol early stopping. Prefer graceful stop/checkpoint before forced termination. Preserve failure evidence.

Resume only when configuration/code/data are compatible and checkpoint state is sufficient. Changed protocol or repaired code gets a new attempt ID with explicit lineage; do not overwrite prior results. Retries consume the same overall budget and agreed repair limit.

If the agent session cannot stay active, use an already-supported scheduler/watchdog if available and verified. Otherwise save a handoff and disclose that active monitoring ends; do not promise unattended supervision from a prompt alone. On resume inspect real jobs before launching replacements.

## Completion

Tag a run `invalid` in W&B (with a note) only on independent invalidation evidence from the Orchestrator. Use filtered views rather than automatic deletion of failures.

Run `recsysup exp select`, commit `selection.json`, then stage 2 (`exp run --stage 2`) evaluates TEST once. Record per-run metrics, seed-level comparisons and appropriate aggregates. Exit zero without required artifacts is incomplete. Return run status, budget consumption, results/provenance links, deviations, and remaining checks for final review.

## Feature extraction runs

Read `docs/extraction.md` and check `recsysup features status` / `dry-run` before spending GPU time. Launch cluster extraction only through `recsysup extract` (`run` end-to-end, or `prepare` → `launch` → `watch` → `ingest`). Every run lives under `/Ziob/333490/recsys-runs/extractions/<run_id>/` with frozen code, schema, and logs. Never add per-experiment extraction scripts. Use `recsysup extract status <run_id>` to monitor and `recsysup extract stop <run_id>` for a graceful stop.
