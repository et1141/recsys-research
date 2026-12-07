# W&B conventions

- The pipeline logs every run; never call `wandb.init` elsewhere. Keys: [Training, Tracking](training.md#tracking).
- One project `recsysup`. W&B group = experiment id. `job_type`: `train` (spec runs),
  `explore` (`recsysup train`), `smoke` (`--smoke`).
- Run ids are random; never reuse them. A retry is a new run with the same `run_key`.
- Tags only by hand: `invalid` (result must not be used; give the reason in a W&B note)
  and `legacy` (runs from before the unified pipeline). Tagged runs are never done.
- Do not delete runs without the researcher's approval. Keep failures.
- Reports are built in the W&B UI from a template report. No code generates reports.
- Compare only runs with the same `dataset` (split) and `eval_identity`.
