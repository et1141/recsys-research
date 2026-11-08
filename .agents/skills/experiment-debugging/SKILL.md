---
name: experiment-debugging
description: Diagnose training failures, stalls, numerical anomalies, or surprising research results using competing explanations and bounded discriminating tests.
---

# Experiment diagnosis

1. Preserve run identity, configuration, logs, checkpoint, and the observed symptom before intervention. Separate measurement from interpretation.
2. List plausible competing causes: implementation, data/protocol, numerical optimization, resources, or expected scientific behavior. For each, name a cheap observation that would distinguish it from alternatives.
3. Run the smallest informative check within the remaining diagnostic budget. Change one relevant factor at a time. Prefer inspecting existing evidence before launching another training run.
4. Return the supported cause, rejected explanations, evidence, minimal proposed fix, and verification criterion. Leave uncertainty explicit if tests do not discriminate.
5. Implementer owns code fixes; Researcher resolves scientific interpretation; Orchestrator approves or escalates protocol/budget changes; Runner owns stopping and resuming jobs. Re-review affected scientific behavior before official retraining.

Respect the ticket's repair/time limit. If it is missing, propose one before repeated retries. Repeating the same failed attempt without new evidence is not diagnosis. Preserve negative outcomes; changing hyperparameters until a desired result appears does not validate the original experiment.
