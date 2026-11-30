# W&B run conventions

Use one project, `recsysup`. Use the experiment folder slug as the run group.
See the [workflow](wandb-workflow.md) for readable reports and W&B Sweeps.

## Names and parameters

Name runs `<experiment-number>-<variant>-s<seed>-a<attempt>`, for example
`012-mean-final-s0-a1`. Use an independently generated run ID; names are labels.
Keep method, variant, seed, and actual parameters in config. Method is the model
family, such as `mf` or `lightgcn`; variant describes the tested change.

Start normal tables with experiment, method, variant, seed, and metrics.
Show a parameter when it helps answer the current question. Code revisions,
input hashes, and execution modes are technical records, not routine filters.
No tracking-schema version is required.

Use `smoke`, `invalid`, and `superseded` tags to identify runs excluded from normal
comparisons. Existing runner tags and metadata can remain; they do not need a
new compatibility scheme. Record why a result is invalid or excluded.

## Metrics and comparison

Use the actual logged keys: the maintained RecBole path uses `valid/*` and
`test/*`, for example `valid/ndcg@10`. Missing metrics are missing, not zero.
Do not create a training curve from a run that logged only final values.

Use a baseline from the same method, seed, data, split, and evaluation protocol,
with settings other than the tested change held fixed.
Show the metric values and clearly labelled absolute or percentage improvement.
For higher-is-better metrics, percentage improvement is
`100 * (variant / baseline - 1)`, when the baseline is nonzero. Otherwise show
the absolute difference.

Select configurations and checkpoints on validation data. Test evaluates the
fixed selection. Pick one eligible attempt per configuration and seed without
choosing by test score. Aggregate independent seeds, not retries or different
search configurations. Keep single-seed findings labelled as single-seed results.

## Tracking and provenance

Use `online` for remote experiments, `disabled` for ordinary tests, and `offline`
only when later synchronization is intended. Set mode per invocation. Sync only
the intended recorded runs and keep their original IDs.

Keep local outputs under
`research/experiments/<experiment-slug>/artifacts/<run-id>/`. Record code revision,
resolved config, environment, input/split identity, metrics, and checkpoint
references. These support reproduction; the researcher should not have to filter
by their hashes to read an experiment's report.

Before treating a result as final research evidence, verify its code revision,
locked environment, inputs/split, configuration, and scientific review. Keep
exploratory/smoke results separate from the reported comparison. These checks
belong in the experiment record, not in a table of required technical filters.
The runner's existing `official` execution mode remains unavailable.

Restarting from scratch creates a new run ID and attempt. Reuse an ID only for
a genuine continuation with compatible code, config, and inputs. W&B resume
does not restore training: restore checkpoint, optimizer, scheduler, step, and
RNG state separately where supported. Allow one writer per run ID.

## Retention

Keep useful failures, negative results, and valuable checkpoints. Disposable
smoke runs and accidental duplicates can be deleted after their references are
checked and the cleanup is authorized. Poor performance alone is not a reason
to delete evidence.

Retain costly inputs and selected outputs in W&B Artifacts or another durable
store. Pin exact versions and verify downloads before removing originals.
Use `use_artifact` and `log_artifact` when artifact lineage is implemented;
a config string alone does not establish that lineage.
