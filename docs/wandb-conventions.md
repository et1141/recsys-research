# W&B run conventions

For daily steps, repeatable panels, the implemented metadata fields, and the
artifact rollout boundary, see [W&B workflow](wandb-workflow.md). The conventions
below define the target contract; they do not imply that every historical runner
implements it. The maintained training entry point currently supports development
runs; its official-run gate remains unavailable.

## Organization and identity

Use one project, `recsysup`. Use the experiment folder slug as `group`, for example `001-pemf-cd-reproduction`.

Name runs `<experiment-number>-<variant>-s<seed>-a<attempt>`:

```text
001-mf-s42-a1
001-pemf-s42-a1
001-pemf-shuffled-s42-a1
```

Use lowercase hyphenated variant names. Include a short dataset/protocol discriminator when a ticket covers multiple datasets or protocols. Full parameters belong in config, not the display name.

- `name` is a readable label. Use an independently generated unique run ID; record entity, project, ID, and URL locally.
- `job_type` describes the process: `train`, `eval`, or `preprocess`. Combined training/evaluation uses `train`. Separate evaluation records the source training run and checkpoint and may append `-eval` to its display name.
- Config records `experiment_id` (full folder slug), `variant`, `seed`, `attempt`, `dataset_id`, `dataset_version`, split identity, `protocol_id`, `protocol_version`, resolved hyperparameters, `config_hash`, and `run_class` (`official` or `development`).
- Use a small tag vocabulary: `official`, `dev`, `smoke`, `invalid`, `superseded`, `imported`. Class tags agree with `run_class`; `imported` records synchronization of historical runs from another machine.
- Filter methods and variants with structured config fields, not tags. New shared-path runs include `method`, `model_class`, and `tracking_schema_version=1`. Keep method details and resolved hyperparameters in config.
- Summary field `review_status` is `pending`, `accepted`, or `invalid`. Keep scientific review separate from execution state; a finished run is not automatically valid.

Each variant/configuration/seed combination gets its own run. Allocate attempts from existing run records within the same experiment, variant, seed, data, and protocol. Unique IDs prevent output collisions even if names coincide. Keep IDs and lineage in existing run manifests, not a new repository-wide registry.

## Official and development runs

Official runs require a clean Git tree (including staged and untracked non-ignored files), a recorded commit, dataset/split provenance, locked dependencies, and resolved configuration. Do not commit merely to bypass this gate. Record environment versions, device, command, timestamps, metrics, exit status, and checkpoint references. A dirty diff/source snapshot is acceptable development provenance, not a substitute for official eligibility.

Development runs can use uncommitted code and reduced tracking, but stay outside official comparisons. Missing provenance or tracking prevents official completion.

## Smoke tests and tracking modes

- Ordinary smoke/unit tests and code diagnostics default to `wandb.init(mode="disabled")` or process-local `WANDB_MODE=disabled`. They work without W&B credentials/network; preserve normal application logs.
- Use `offline` for deliberate SDK logging tests or planned later synchronization. It still writes W&B tracking files. Sync only selected intended runs, not all scratch directories.
- A deliberate cloud integration test uses `online`, `run_class=development`, and `dev,smoke` tags.
- Official runs default to online. An intentionally offline official run remains incomplete until tracking data has been synchronized and verified.

Set mode per invocation, not through global W&B settings. Store local outputs and SDK files under `research/experiments/<experiment-slug>/artifacts/<run-id>/`. Disabled diagnostics use a local unique attempt ID without claiming a cloud ID. Do not create run directories in the repository root.

## Restart and resume

Restart from scratch with a new ID and next attempt number; record `retry_of` when applicable. Changed scientific configuration or repaired code also creates a new run with explicit lineage.

Reuse an ID only for genuine continuation with compatible code/config/data. Use `resume="must"` for an existing tracked run and separately restore checkpoint, optimizer, scheduler, step, and RNG state as applicable. Tracking resume does not restore training. Preserve per-process restart logs inside the same run directory. Allow only one writer/supervisor per run ID.

## Failure retention and cleanup

Retain failed/crashed attempts and useful diagnostic evidence even after immediate failure. Keep negative results. Mark scientific invalidity with `review_status=invalid`, an `invalid` tag, and a reason; execution failure and scientific invalidity are separate concepts.

Keep default views clean using filters. Delete disposable smoke/dev runs or accidental duplicates only after explicit cleanup authorization and checking report/checkpoint/artifact references. Artifact deletion requires its own retention decision. Poor metrics or failure alone never trigger deletion.

Retain valuable checkpoints/results according to scientific value and storage cost; do not upload every intermediate tensor. When using W&B Artifacts, pin exact versions/digests and declare inputs with `use_artifact` and outputs with `log_artifact`. Config names alone do not establish artifact lineage. Preserve lightweight manifests/hashes and link durable storage from reports.

## Views and comparisons

Default results view: `run_class=official`, finished execution, `review_status=accepted`, excluding invalid/superseded runs. Keep a diagnostic view with all classes and states. Failed or missing planned runs remain visible in the report even when excluded from metric tables.

Filter by experiment, data version, split, and evaluation protocol before comparison. Aggregate independent seeds within each variant/configuration. Retries of one seed are not independent observations. Select the valid attempt using a documented protocol-based rule, never the best test score; link exclusions and reasons. Validation selects configurations/checkpoints; test assesses the fixed selection.

Use stable metric keys such as `train/loss`, `val/rmse`, `test/rmse`, and `test/mae` for rating prediction, or explicitly defined ranking metrics for ranking tasks. Missing metrics are not zero.

The maintained RecBole path uses `valid/` for validation (for example,
`valid/ndcg@10`). Use exact logged keys in panels; do not silently merge `val/`
and `valid/` from historical runners. Final metric logging does not imply that
per-epoch curves exist. The input-manifest field `data_identity_sha256` identifies
input bytes, not the realized split; also verify split settings, seed, code, and
protocol. Baseline selection and paired improvement rules are defined in the
[workflow](wandb-workflow.md#baseline-and-improvement).

## References

Repository conventions above use the official [W&B SDK fields and modes](https://github.com/wandb/wandb/blob/main/wandb/sdk/wandb_init.py), [resume behavior](https://github.com/wandb/docs/blob/main/models/runs/resuming.mdx), and [run filtering](https://github.com/wandb/docs/blob/main/models/runs/filter-runs.mdx).
