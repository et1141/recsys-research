# W&B workflow

Keep runs in the `recsysup` project. Use W&B to inspect runs and a short Report
to explain an experiment's result. Reuse existing results; do not retrain to
change names, tags, or charts.

## Read an experiment

Start its Report with the question, the main result, and the baseline comparison.
Show a small table with readable variant names, metric values, and percentage
change. Link each row to its original run. Put detailed configurations below
the result, not before it.

For higher-is-better metrics, percentage improvement is
`100 * (variant / baseline - 1)`. Name the metric and state whether it is
validation or test. When the baseline is zero, show the absolute difference.
For lower-is-better metrics, use `100 * (1 - variant / baseline)`.

Use the run table to explore. Start with experiment, method, variant, seed,
and the metrics that answer the question. Add a parameter column when needed.
Do not make code revisions, hashes, or execution-mode fields routine filters.
These belong in the run's technical record.

A workspace is the W&B page with charts and a run table. Edit it in the browser
when needed; no repository-wide dashboard generator is required. Use charts
only when they make a comparison clearer. A small labelled table can be better
than a bar chart with many narrow bars.

## Log runs

Use the experiment folder as the run group. Record method, variant, seed, and
the actual parameters in config. Keep names short, for example
`012-mean-final-s0-a1`. Use tags such as `smoke`, `invalid`, and `superseded`
to keep disposable or excluded attempts out of normal comparisons.

Use `--wandb online` for remote experiments and `--wandb disabled` for tests.
If runs were deliberately offline, synchronize their existing W&B records.
Keep their original IDs, configurations, metrics, and code provenance. Missing
metadata can be filled from recorded evidence; missing results cannot.

## Hyperparameter searches

Use W&B Sweeps for every new parameter search. Define the parameter space and
validation objective, then set the trial/time budget and concurrency before
launching W&B agents. SLURM allocates resources and starts agents; W&B manages
the parameter search. Keep previous manual searches labelled as manual searches.
Do not repeat completed training to put it inside a Sweep.

## Compare results fairly

Compare runs that used the same data, split, and evaluation protocol. Pair a
variant with the baseline for that method and seed, keeping settings other than
the tested change equal. Select configurations and
checkpoints using validation, then assess the fixed selection on test data.
Report a single-seed validation screen as such. Multiple retries or parameter
settings are not independent seeds.

## Keep valuable files

Retain selected checkpoints, costly profiles/graphs, config, metrics, and input
hashes in durable storage linked from the report. W&B metric logging does not
automatically back up these files. Verify a downloaded copy before removing
valuable originals. Keep large files outside Git.

See [run conventions](wandb-conventions.md), [W&B Reports](https://site.wandb.ai/reports/),
and [W&B Sweeps](https://docs.wandb.ai/models/sweeps).
