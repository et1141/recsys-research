# W&B workflow

**TL;DR:** Keep results in one W&B project, `recsysup`. Use config fields to
filter methods and variants. Use tags for run status. Keep a diagnostic view
and save a separate comparison view for each compatible data/protocol cohort.
Upload valuable artifacts selectively; a full artifact migration is separate work.

## Daily use

1. Define the experiment, variants, data version, evaluation protocol, seed list,
   and validation selection rule in the experiment ticket. Use variants such as
   `mf-baseline`, `lightgcn-baseline`, `lightgcn-profile`, and
   `lightgcn-profile-shuffled`. Keep parameters out of names.
2. Use the maintained [training entry point](training.md) with `--wandb online`.
   Set `WANDB_ENTITY` to the same account/team on every machine. Read credentials
   from the environment or W&B login; never put them in Git or a run config.
   Project: `recsysup`; group: experiment folder slug. The display name remains
   `<experiment-number>-<variant>-s<seed>-a<attempt>`, for example
   `012-lightgcn-profile-s0-a1`. The independent run ID is its durable identity.
3. Inspect the diagnostic view while runs execute. Check local `run.json`,
   `config.json`, `data-identity.json`, and final `metrics.json`. Confirm that
   W&B config has the method, variant, seed, data identity, and protocol fields.
4. Open a development comparison view for the matching cohort. Filter
   `experiment_id` before interpreting the panels, then select compatible runs.
   A successful execution keeps `review_status=pending`.
   Scientific review determines acceptance; it does not change development runs
   into official runs. Record exclusions and the selected attempt in `agent.md`.
5. Link the saved view and exact run URLs in the report. State seed coverage,
   missing/failed runs, selection rules, and artifact locations. Keep conclusions
   and the final result table in the report; a mutable dashboard is not the report.

Use `--wandb disabled` for ordinary tests. Use `offline` only for deliberate
logging followed by selected synchronization. Do not sync whole scratch trees.

## What the maintained entry point logs

`recsysup train-config` and `python -m recsysup.training.recbole_run` share
`execute_run`. New runs record these filter fields:

- `tracking_schema_version=1`, `method`, `model_class`, `experiment_id`, `variant`,
  `seed`, `attempt`, `run_class`, and `config_hash`.
- `dataset_id`, `dataset_version`, `protocol_id`, and `protocol_version`.
- `git_commit` and `git_dirty`. A clean commit does not by itself make a run official.
- `data_identity_sha256`, after successful training: a canonical hash of the
  atomic-input file manifest. This identifies input bytes, **not realized split
  membership**. Verify the splitting settings, code, and seed before comparison.

`BPR` and `ProfileBPR` map to `method=mf`; `LightGCN` and `ProfileLightGCN` map
to `method=lightgcn`. Other native classes use their lowercase class name.
`model_class` preserves the original class. Method is a model-family filter;
the objective, profile recipe, graph, and other scientific choices remain in config.

Final metrics use the actual RecBole keys, for example `valid/ndcg@10` and
`test/ndcg@10`. They are copied to summary explicitly. Review starts at `pending`,
including failed attempts. Native epoch curves are not yet forwarded by this
entry point. Other historical entry points can have curves but different metadata.
Do not infer support for every runner from this shared path.

The official-run gate is currently unavailable. Use the development view for
new runs until that gate is implemented and independently reviewed. The official
view is a reserved filter, not evidence that official execution is supported.

## Reproducible panels

[`scripts/wandb_workspace.py`](../scripts/wandb_workspace.py) prints a JSON plan
by default. It needs no credentials or W&B packages for this preview. Supply
the owning entity and exact logged metric keys; do not translate missing metrics
to zero. For a diagnostic view:

```bash
python scripts/wandb_workspace.py --entity YOUR_ENTITY --view diagnostics \
  --metric test/ndcg@10 --metric test/recall@10 \
  --history-metric train/loss --history-metric valid/ndcg@10
```

This view includes all classes and execution states, including historical runs.
It has one final-metric bar panel per metric, optional history panels, and a
config comparer. The runs table pins method, variant, seed, attempt, provenance,
review status, and result columns. Use table filters for an experiment, method,
variant, or tag. History panels stay empty for runs without that history.

For a development comparison, take the values below from a completed run's
W&B config or local manifest; use the input-manifest digest, not a dataset label:

```bash
python scripts/wandb_workspace.py --entity YOUR_ENTITY --view development \
  --dataset-id YOUR_DATASET --dataset-version YOUR_VERSION \
  --data-identity YOUR_INPUT_MANIFEST_SHA256 \
  --protocol-id YOUR_PROTOCOL --protocol-version YOUR_PROTOCOL_VERSION \
  --metric test/ndcg@10 --metric test/recall@10
```

Comparison presets require schema 1, the exact cohort above, finished execution,
and the selected run class. They exclude invalid/superseded attempts. The official
preset also requires `review_status=accepted` and excludes smoke runs. These
filters do not prove protocol equivalence or choose attempts automatically.

After inspecting the preview, run the same arguments with the optional SDK:

```bash
uv run --no-project --with wandb-workspaces==0.4.13 python \
  scripts/wandb_workspace.py --entity YOUR_ENTITY --view diagnostics \
  --metric test/ndcg@10 --metric test/recall@10 --publish
```

`--publish` creates a new saved view and checks its saved settings. It does not
overwrite an existing view, change run metadata, or create a helper run. Keep
the returned URL and reuse that view in the UI. Repeating publication creates
another view; it is not an update command. SDK read-back verifies saved settings,
not browser rendering or the scientific validity of the displayed values.

Do not group results automatically. First select one valid attempt per
configuration and seed using the ticket's rule. Then group by method and variant,
while holding the remaining scientific configuration fixed. Show the mean,
sample standard deviation, and independent seed count in the report. Test scores
must not select attempts, hyperparameters, or checkpoints. A bar for one run is
one observation; it is not a multi-seed estimate.

## Baseline and improvement

Use the W&B runs table's baseline comparison for a quick difference from one
selected run. This UI baseline applies to the view; it does not automatically
match each method to its own baseline or pair seeds.

For scientific comparison, record the exact baseline run URLs and pairing rule
in the report. Pair by seed, method family, input identity, realized split,
protocol, and all settings that are not the tested intervention. The profile
variant and its baseline must differ only as allowed by the ticket. A later
summary enrichment can store `baseline_run_path` and
`comparison/<metric>/improvement`; this PR does not invent or backfill those values.

For a higher-is-better metric, improvement is variant minus baseline. For a
lower-is-better metric, it is baseline minus variant. Report the mean of paired
differences, sample standard deviation, and pair count. If either member is
missing or incompatible, leave the difference missing. A percentage additionally
requires a nonzero baseline and an explicit formula. Do not use a tag as a join key.

## Artifacts: small first step

W&B metric tracking does not upload `best.pt`, local manifests, inputs, or an
extraction database automatically. Keep the local run directory until its
valuable contents have a verified durable copy. Git holds short manifests and
references; large outputs stay outside Git.

For a retained result, preserve these items in W&B Artifacts or another durable,
referenced store:

- Small evidence: resolved config, native config, input hashes, run manifest,
  metric file, code commit, dependency lock hash, and necessary logs.
- Expensive or otherwise unavailable inputs: versioned profiles/neighbour graph,
  their user ID mapping, extraction recipe/model/feature identities, and split
  provenance. Reuse a shared input artifact rather than uploading it per seed.
- The selected checkpoint when evaluation/recovery requires it. Do not upload
  every epoch, disposable tensor, or public model weights available from a pinned source.

Pin exact artifact versions/digests. Declare consumed artifacts with
`use_artifact` and produced artifacts with `log_artifact` when integrated into
the runner; a string in config is not SDK lineage. Never copy a live SQLite
file without a safe backup/snapshot. Keep originals until a download and checksum
check succeeds. Evaluation restore and exact training resume require separate tests.

Full automatic upload/download, cross-machine recovery, periodic SQLite snapshots,
and historical migration belong to a follow-up. This PR does not claim them.
Do not delete, rename, archive, or upgrade old runs during adoption. Schema-filtered
comparison views separate new runs without altering historical evidence. Results
that exist only on cymes still need a separate, provenance-preserving import;
creating these panels does not import them.

## References

- Optional agent skill: [official `wandb-primary`](https://github.com/wandb/skills/tree/main/skills/wandb-primary).
  Install with `npx skills add wandb/skills --skill wandb-primary --agent codex --global --yes`.
  Skills provide instructions, not project credentials or runtime dependencies.
- [W&B Workspaces SDK](https://github.com/wandb/wandb-workspaces)
- [W&B run config](https://docs.wandb.ai/models/track/config)
- [W&B artifacts](https://docs.wandb.ai/models/artifacts)
- [Run conventions](wandb-conventions.md)
