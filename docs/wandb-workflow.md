# W&B workflow

**TL;DR:** Keep results in the `recsysup` project. Filter by method and variant,
use tags for status, and reuse existing results. Use W&B Sweeps for every new
hyperparameter search.

## Use W&B in the browser

A workspace is a saved page with charts, a run table, and filters. You can create
and edit it in the W&B UI. A script is optional.

Keep two saved views:

- **Results:** select an experiment and matching dataset version, input files,
  split, and evaluation protocol. Default to official, finished, accepted runs,
  excluding `invalid`, `superseded`, and `smoke` tags. For development runs, use
  a separately named development view. Pin method, variant, seed, attempt, review status, and final
  test metrics in the table. Add a bar chart for each main metric, such as
  `test/ndcg@10` and `test/recall@10`. Search views use validation metrics instead;
  a validation-only search has no test score to display.
- **Diagnostics:** include all runs and states. Use the same result columns and
  add training/validation curves where the runner logged them. An empty curve
  means that history is unavailable; it does not mean zero.

Use config fields `method` (`mf`, `lightgcn`, `sasrec`, etc.), `variant`,
`experiment_id`, and `seed` to filter results. Keep full parameters in config.
Use tags `dev`, `official`, `smoke`, `invalid`, and `superseded` for status.
Use `imported` for historical runs synchronized from another machine.
`review_status` is a summary field: `pending`, `accepted`, or `invalid`.
A finished run still needs scientific review.

## Existing results and new runs

Reuse existing W&B runs and results saved on other machines. Add verified missing
metadata to the original run ID. Import local-only results with their original
run ID when available, source paths, code/config identity, and recorded metrics.
Record gaps in the evidence. Keep historical manual searches labelled as such;
importing their results does not make them W&B Sweeps. Do not retrain to change
names, tags, or panels, and do not invent missing history or provenance.

For new runs, use the maintained [training entry point](training.md) with
`--wandb online` and the same `WANDB_ENTITY` on each machine. Use the experiment
folder as the group. Names follow `<experiment-number>-<variant>-s<seed>-a<attempt>`.
Keep exact run URLs in the report. Ordinary tests use `--wandb disabled`.

The maintained entry point adds method, model class, Git revision, and input-file
hash fields. `data_identity_sha256` identifies input files, not a generated split;
also check split settings and seed. It records final `valid/*` and `test/*`
metrics, but does not yet forward native epoch curves. Official execution is
currently unavailable; new runs remain development runs. Changing tags does not
make them official.

## Hyperparameter searches

Define the search as a W&B Sweep with a validation metric as its objective.
Record the search space, seed policy, trial/time budget, and maximum concurrent
runs in the experiment ticket before starting. Each trial runs through a W&B
agent and logs the sweep-provided configuration. A cluster scheduler can allocate
resources and start those agents; it must not choose parameters in a separate
custom search loop. Use test results only to assess the configuration selected
on validation data.

## Baseline and improvement

For a quick difference, select a baseline in the W&B run table. For a reported
improvement, pair each variant with its baseline using the same seed, method,
data, split, protocol, and settings outside the tested change. Keep exact run URLs.
Use variant minus baseline for higher-is-better metrics and baseline minus variant
for lower-is-better metrics. Leave missing or incompatible pairs missing.

Choose one valid attempt per configuration and seed using the ticket's rule;
test scores must not choose retries. Report the mean, sample standard deviation,
and independent seed or pair count. Different retries are not independent seeds.

## Optional view script

[`scripts/wandb_workspace.py`](../scripts/wandb_workspace.py) can recreate a saved
view. Preview its settings without credentials or training:

```bash
python scripts/wandb_workspace.py --entity YOUR_ENTITY --view diagnostics --metric test/ndcg@10 --metric test/recall@10
```

Use `--help` for comparison filters. To create a new saved view, run the same
arguments with `--publish` in an environment with `wandb-workspaces==0.4.13`
and W&B credentials. Reuse the returned URL; each publication creates another
view. The script does not train models or import results.

## Keep valuable files

Metric logging does not upload checkpoints or inputs. Keep selected checkpoints,
costly profiles/graphs, config, input hashes, metrics, and necessary logs in W&B
Artifacts or another durable store linked from the report. Use exact versions and
verify a downloaded copy before removing originals. Keep large files outside Git.
Automatic artifact transfer and recovery are separate work; they are not required
to arrange panels or show existing metrics.

See [run conventions](wandb-conventions.md) for identity and retention details,
[W&B Sweeps](https://docs.wandb.ai/models/sweeps) for search setup, and the optional
[official W&B skill](https://github.com/wandb/skills/tree/main/skills/wandb-primary).
