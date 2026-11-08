---
name: research-implementation
description: Implement or repair an agreed recommender-system experiment with scientific checks, a runnable training/evaluation path, and reproducible outputs.
---

# Research implementation

When implementing tracking, read `docs/wandb-conventions.md`. Provide explicit per-invocation modes, consistent metadata/naming, unique identities, and separate restart/resume paths. Ordinary smoke tests disable W&B and preserve application error logs. Official mode enforces the documented provenance gate. Verify real SDK/cloud behavior only in targeted tracking integration tests.

Read the ticket and source-backed paper note. Inspect existing package, commands, tests, and dependency configuration. Reuse suitable tools; justify dependencies and avoid speculative abstractions. Preserve reference code as evidence.

1. Inspect real data: identifiers, domains, duplicates, missing values, rating scale, split membership, and usable sample counts. Keep test labels and texts out of training and feature construction under the agreed protocol.
2. Build a narrow end-to-end path with explicit configuration and seed handling. Include checkpoint save/load, evaluation, and machine-readable outputs. Record data/split identity, environment, and exact command.
3. Verify scientific behavior using independent small examples: objective terms/scaling, gradients where applicable, sampling, metric aggregation, and split isolation. Use analytical or simple reference calculations rather than restating implementation logic in tests.
4. Run an appropriate tiny-data learning check. Verify finite values and parameter updates; attempt small-sample overfitting only when the method permits it. Test checkpoint resume, including optimizer/RNG state when exact continuation is claimed.
5. Supply stage/step progress, timestamps, diagnostic metrics, and checkpoints sufficient for the Runner to detect stalled or invalid runs. Select the simplest logging mechanism that meets the protocol; use existing experiment tracking when configured.
6. Run repository checks and hand off exact commands, test evidence, modified files, remaining limitations, and expected resource needs for independent review.

Diagnostic subsets do not count as official results. Validation selects settings/checkpoints; test evaluates the fixed selection. Keep each compared variant's non-treatment settings aligned and record deliberate differences.

Run training-based diagnostics within the agreed diagnostic compute allowance. If it is missing, request it through the Orchestrator while continuing source inspection and lightweight code tests.

Training-check inspiration: [Karpathy, A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/). Adapt checks to the actual optimization method; do not impose neural-network assumptions on every recommender.
