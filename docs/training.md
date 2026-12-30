# Training and experiments

TL;DR: every training goes through one command. Explore with `recsysup train`
(one run, VALID only). Run a full experiment from `research/experiments/<id>/spec.toml`
with `recsysup exp plan|run|status|select`. Never write per-experiment scripts.
Reports are built in the W&B UI from the logged keys.

## Concepts

| Term | Meaning |
|---|---|
| dataset | Registered split in `src/recsysup/datasets.py`, e.g. `instruments-2018-l2o-v1`. The name includes the split. |
| method | Entry in `src/recsysup/methods.py`: `mf`, `lightgcn`, `sasrec`, `gru4rec`. |
| profile | Named entry in `configs/profiles.toml`. `<name>+shuffle` is its shuffle control. |
| variant | `method` (baseline, `similarity_weight = 0`), `method+profile`, or for sequential models `method-<neighbour_mode>+profile` (e.g. `sasrec-query+minilm`). Selection picks one cell per variant. |
| cell | One configuration: method, dataset, params, profile. `cell_id` hashes it with the data and profile identities. |
| run | One cell with one seed and one stage. `run_key` identifies it. |
| stage | 1: train on TRAIN, early stopping on VALID. 2: refit on TRAIN+VALID for fixed epochs, evaluate TEST once. |

## Protocol (fixed for all methods)

- Split `leave-last-two`: per user, last interaction = test, second-to-last = valid.
  Rules are in the dataset manifest.
- One evaluation for all methods: one query per user, full-catalogue ranking,
  the user's training items masked. Metrics NDCG, Recall, Hit, MRR at 5/10/20.
  Selection metric: VALID NDCG@10. Patience 10 epochs (default). A spec can set
  `stopping_step`; use one value for all arms and do not mix results of different values.
- GAUC (AUC per user over all unmasked items) is computed once, for the reported checkpoint,
  because it sorts all scores. GAUC weights each user by the number of targets, the other
  metrics weight users equally; this matters only for splits with more than one target per
  user, such as `movies-2014-chrono-pre2013-v1`.
- Equal training length: set `stopping_step` equal to `epochs` in `[params]`. Every arm then
  trains all epochs and the best VALID epoch is reported. `truncated` is always true for
  these runs, so `exp select` warns about them; that is expected.
- The frozen MiniLM encoder runs on CUDA, Apple MPS or CPU; embeddings are cached per device type.
- Profile graphs are cached in `$RECSYSUP_RUNS/cache/graph-<key>.npz` and shared between runs.
  The key covers the profile, split, stage, input data, graph code and, for shuffle controls,
  the seed. A change of any of them builds a new graph; old files are never deleted, so remove
  them by hand when disk space is short. A killed job can leave `graph-*.tmp` files, which are
  safe to delete when no job runs.
- Sequential models train with BPR and one uniform negative (native default is CE),
  so the `target` penalty is defined.
- Profiles and neighbour graphs use only the stage's training rows. Stage 2
  rebuilds them from TRAIN+VALID.
- `future_leakage/edges` and `/weight`: share of graph edges whose neighbour profile
  uses a review written on or after the anchor user's target date.

## Explore

```bash
recsysup train --method mf --dataset instruments-2018-l2o-v1
recsysup train --method mf --dataset instruments-2018-l2o-v1 --profile minilm \
  --param similarity_weight=0.1 --param learning_rate=0.001
recsysup train --method sasrec --dataset instruments-2018-l2o-v1 --profile minilm \
  --param similarity_weight=0.1 --param neighbour_mode='"query"' \
  --param MAX_ITEM_LIST_LENGTH=50 --experiment 013-ideas
```

One run, seed 0, VALID only. W&B `job_type=explore`. Explore runs never count as
experiment results. `--param` values are TOML literals; unknown keys are errors.

## Full experiment

`research/experiments/013-example/spec.toml`:

```toml
dataset = "instruments-2018-l2o-v1"
seeds = 3              # stage 1 seeds 0, 1, 42 (default)
confirm_seeds = 3      # stage 2 seeds 7, 123, 2024 (default)

[params]               # shared by all arms
epochs = 300

[[arm]]
method = "mf"
params = { learning_rate = [1e-3, 1e-2], similarity_weight = [0, 0.01, 0.1] }
profile = ["minilm", "minilm+shuffle"]
```

A list is a grid axis. `similarity_weight = 0` cells form the baseline variant `mf`.
Cells with `similarity_weight > 0` form one variant per profile.

```bash
recsysup exp plan research/experiments/013-example/spec.toml     # cells and status
recsysup exp run  research/experiments/013-example/spec.toml --smoke   # 1 epoch each
recsysup exp run  research/experiments/013-example/spec.toml           # stage 1
recsysup exp select research/experiments/013-example/spec.toml         # writes selection.json
git add research/experiments/013-example/selection.json && git commit -m "..."
recsysup exp run  research/experiments/013-example/spec.toml --stage 2
```

- `run` starts only runs that are not done or running. A spec can grow; finished cells
  are reused. `--include-running` starts runs with a stale `running` record again.
  Queued jobs that have not started have no record: check the queue before a second
  `exp run`.
- `--only variant=mf+minilm` (or `method=`, `profile=`, `seed=`, `params.<name>=`) runs part of the grid.
- `select` uses only VALID results: best cell per variant by mean NDCG@10 over seeds.
  It refuses missing or failed runs and dirty-tree runs, and warns about mixed commits
  and truncated runs. Stage-2 epochs = ceil(median best epoch).
- `exp run` (except `--smoke` and `--dry-run`) needs a clean, committed tree on every executor;
  each run checks that commit.
- Stage 2 must run the stage-1 code: `exp run --stage 2` and `run-cell` refuse when
  `src`, `configs`, `pyproject.toml` or `uv.lock` differ from the stage-1 commits
  (launch modules `cli`, `launch`, `modal_app` excepted). `--allow-code-change`
  runs anyway with a warning; `exp status --stage 2` lists the same problems.
- A run is done when it finished with `job_type=train`, `summary.done = true` and no
  `invalid`/`legacy` tag.
  To redo runs after a code fix, tag the old runs `invalid` in W&B.

## Executors

`--executor local|slurm|queue|modal` on `exp run` and `train`. Default: local.

- `local`: one subprocess per run on this machine.
- `slurm`: renders and submits one sbatch array (`%2`, partition `student-nvidia`). Use `--dry-run`
  to see the script. Set `RECSYSUP_DATA`, `RECSYSUP_RUNS`, `RECSYSUP_SCRATCH` on `/Ziob`.
- `queue`: one job per run in the lab-PC queue `q` (`$RECSYSUP_QUEUE`, default
  `/Ziob/333490/queue`). Run it on cymes from a clean checkout on `/Ziob`; jobs run
  `.venv-lab/bin/python -m recsysup ...` in that checkout, pinned to its HEAD.
  Set the same variables as for `slurm`. `--dry-run` writes and prints `jobs.json` only.
- `modal`: one queued call per run in a deployed Modal app, built from a git bundle of HEAD.
  The runs do not need the launching computer. Log in with `modal token new`. Requires
  `--wandb online`, a clean tree, the Modal secret `recsysup-wandb` and data in the Modal
  volume (`modal volume put recsysup-pipeline <local> /data/<path>`). `--gpu` (default T4),
  `--parallel` (GPUs at once) and `--time` (per run, default 8 hours) limit the cost. Queued
  calls have no W&B record: stop the app before you launch the same runs again. A finished app
  without a record of a run means an early failure: read `modal app logs <app>`.

## Tracking

`--wandb online` is the default; `offline` and `disabled` are for local tests.
With `online`, W&B is also the record of done runs. Project: `$WANDB_PROJECT`
(default `recsysup`); W&B group = experiment id.

Config keys for filters: `experiment`, `dataset`, `stage`, `method`, `variant`,
`profile`, `seed`, `cell_id`, `run_key`, `hparams.*` (resolved values),
`profile_spec.*`, `profile_inputs.*`, `manifest_sha256`, `eval_identity`, `graph_sha256`, `git_commit`,
`git_dirty`, `executor`, `device`, `encoder_device`, `versions.*`; stage 2 adds `selection_sha`,
`epochs`, `n_cells_tuned`.
Summary: `valid/<metric>@k` (stage 1) or `test/<metric>@k` (stage 2) with metrics `ndcg`,
`recall`, `hitrate`, `mrr`, and `valid/gauc` or `test/gauc`; `best_epoch`, `epochs_completed`, `truncated`, `elapsed_seconds`, `future_leakage/*`, `graph/*`, `done`.
History per epoch: `train/loss`, `train/base_loss`, `train/profile_loss`, `valid/ndcg@10`.

Report filters: `job_type = train`, `stage = 2`, `dataset = <split>`, `summary.done = true`;
group by `variant`. Filter by the current `selection_sha` when a selection was redone.

Local records: `$RECSYSUP_RUNS/<experiment>/<run_key>/record.json` (default `runs/`).

## Data

```bash
recsysup prepare-split instruments-2018-l2o-v1    # needs data/raw/amazon-2018/...
recsysup export-features instruments-2018-l2o-v1 --store <db> --recipe <id> \
  --features group:noul30 --name noul30
```

`$RECSYSUP_DATA` (default `data/`) holds `raw/` and `processed/`. After preparing a
split or exporting a feature table, pin its sha256 in `datasets.py`; loading refuses
changed files.

## Extend

- Method: a model class with `set_neighbours`, `loss_components` and
  `calculate_loss = base + similarity_weight * profile`, then one `METHODS` entry.
  A RecBole sequential model with `forward(item_seq, item_seq_len)` needs one line:
  `class NeighbourNARM(NeighbourSequentialMixin, NARM): pass`.
- Profile: add an entry to `configs/profiles.toml`. Feature groups: `configs/features/groups.toml`.
- NOUL aggregation: a function in `profiles/aggregate.py` and its registry entry.
- Dataset: a `DatasetEntry`, then `prepare-split`, then pin the manifest sha.
