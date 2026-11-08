---
name: research-review
description: Independently review experiment specifications, research-critical code, or final results for paper fidelity, leakage, evaluation correctness, and reproducibility.
---

# Independent research review

Read the assigned ticket, primary sources, and relevant implementation directly. Remain independent of the author. Review before full training and after results; review protocol assumptions earlier when they affect implementation.

Check applicable requirements:
- Tracking follows `docs/wandb-conventions.md`: smoke/dev exclusion, official provenance, correct retry/resume identity, retained failure evidence, and independent scientific eligibility. Check that aggregates do not count retries as additional seeds or select attempts by test score.
- Equations, dimensions, objective weighting, update rules, sampling, and initialization match the stated interpretation.
- Data transforms, review text/features, cross-domain mappings, similarity matrices, and split construction respect the evaluation boundary.
- Variant comparisons share data, splits, seed policy, tuning budget, and metric definitions except for intended interventions.
- Rating prediction uses the agreed RMSE/MAE population, scale, clipping, and aggregation. Ranking metrics use the agreed candidates, negatives, masking, and tie behavior.
- Tests have independent expected results and exercise scientific failure modes. Inspect actual execution evidence; run bounded checks where useful.
- Run identity links code, data, split, configuration, environment, checkpoints, and metrics. Final tables correspond to actual completed runs; incomplete runs and omitted seeds remain visible.
- Claims match evidence, variation across seeds, uncertainty, and deviations. Successful execution alone is not reproduction.

Return blocking/nonblocking findings with location or artifact, observation, consequence, and smallest useful correction/check. State review scope and unverified items. Approve only the relevant phase with supporting evidence; never manufacture a pass from missing artifacts. Send findings to the Orchestrator; do not edit the implementation under review.
