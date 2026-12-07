# Review feature extraction

The extraction package uses Python 3.12 and the standard library. It does not import
RecBole, train recommenders, or aggregate user profiles.

## Workflow

Each run writes its own database. You merge it into the central store yourself.

1. Make a run directory on the shared disk with `run.json`, the reviews, the
   feature file, the shared instruction and the model metadata. The docstring of
   `scripts/extract_run.py` shows the `run.json` keys. Relative paths resolve
   against the run directory.
2. On a lab host (not cymes), from the repository root, start the run:

   ```bash
   uvx --from rust-just just extract /ziob/$USER/features/runs/<run>   # --dry-run prints the command
   ```

   The run starts in the tmux session `extract-<run>` under the supervisor. The
   active database is on the local disk (`/var/tmp/$USER/<run>/`). The
   supervisor copies it to `<run>/extraction.sqlite` every 30 minutes and logs to
   `<run>/run.log`. To resume after a stop or a crash, run the same command again.
   For Slurm, call `scripts/extract_run.py <run> --foreground` in the batch script.
3. When the run is finished, merge it into the central store and browse the result:

   ```bash
   uvx --from rust-just just merge-features <central>/features.sqlite /ziob/$USER/features/runs/<run>/extraction.sqlite
   uvx --from rust-just just features-ui <central>/features.sqlite
   ```

   To merge a run that is still active, first copy its backup to local disk
   (see [Central store](#central-store)).

The run database is separate so that several runs on different hosts can work at
the same time. A failed run also does not touch the central store.

## Definitions

Supply a JSON object with a nonempty `features` list. Each feature has `id`, integer
`version` (starting at 1), `description`, and `question`. A question has `type`
(`noul`, `choice`, or `score`), `instructions`, and `criteria`. NOUL criteria have
keys `true` and `false`. Choice criteria have 2 to 255 option IDs, each with
a description. Score criteria are an ordered list of 2 to 10 distinct nonempty
level descriptions, from lowest to highest. Mixed question types are
supported in one request.

Score definition template (replace placeholders):

```json
{
  "features": [
    {
      "id": "<feature_id>",
      "version": 1,
      "description": "<description>",
      "question": {
        "type": "score",
        "instructions": "<question>",
        "criteria": ["<level_0_description>", "<level_1_description>", "<level_2_description>"]
      }
    }
  ]
}
```

The wire contract targets Clef on the JEV fleet's pinned llama.cpp b12676
`/v1/systemone` endpoint. NOUL returns a probability. Choice returns a selected
option and its distribution. For N levels, score returns the expected level index
in `[0, N-1]`, its distribution keyed by string indices, and the level legend.
The client preserves choice and score confidence when returned and validates it
as a probability. Level order is part of the feature definition. Use a new
feature version when that order changes. Define how to handle missing evidence in
the question.

The [pinned decision formatter](https://github.com/ggml-org/llama.cpp/blob/b12676/tools/server/server-decision.cpp#L1641-L1689)
defines these fields. Other backends may use different response semantics, such as
a median level. Local tests use synthetic responses. A live fleet smoke test
remains pending.

Provide a UTF-8 text file with the shared instruction. The client appends the review
inside `<review>` delimiters. Define the intended subject and evidence policy in
these instructions and feature questions. No beneficiary filter or implicit
unknown category is added by the client.

The operator supplies an immutable model ID for a specific model, quantization,
and runtime configuration. All workers serving the run must use that configuration.
Optional `--model-metadata` supplies a JSON object and becomes part of the recipe
identity. Use a new model ID before changing that metadata within a store. Native
response model and worker identity are kept as provenance. The client does not
verify the deployed weights or runtime against the supplied ID or metadata.

## Run

From the repository root on a lab host, with code available locally or on the shared
disk, set `PYTHONPATH=src`. No package installation or GPU dependencies are required.
For a synthetic input, save this line as `reviews.jsonl`:

```json
{"review_id":"toy-1","text":"The instrument is easy to tune."}
```

Each line contains `review_id` (or `row_id`) and `text`. Prepare a feature file as
above and a `state.txt` file with your shared instruction. For example,
`model-metadata.json` can contain the following fields. Replace the placeholder
with the deployed weights digest.

```json
{"weights_sha256":"<deployed GGUF digest>","quantization":"Q4_K_M","llama_cpp_build":"b12676"}
```

```bash
PYTHONPATH=src python3.12 -m recsysup.extraction \
  --input reviews.jsonl \
  --dataset toy-reviews-v1 \
  --features features.json \
  --state-file state.txt \
  --model-id clef-flash-q4km-llama-b12676-v1 \
  --model-metadata model-metadata.json \
  --url http://localhost:8080 \
  --db /local/persistent/path/extraction.sqlite \
  --concurrency 34
```

The API key defaults to `~/.config/jev-fleet/api_key`; it is never written to the
database. Use `--select feature_id another_id` to select a subset. Use `--limit 10`
for a small end-to-end check, then remove the limit and resume in the same database.
Keep a long run alive with `tmux` or another supervisor on a lab host, not cymes.
The local database directory must survive the intended run and resume interval;
`/tmp` may be removed after reboot. Keep access to the database restricted as needed
for the source data and derived attributes.

## Identity and recovery

- Review identity is `(dataset, review_id)`. Changing its text is rejected; use a
  new dataset version for changed sources. Identical UTF-8 text shares inference
  across reviews and datasets, while each source mapping remains present.
- A recipe includes model ID, canonical model metadata, selected feature
  definitions, the full joint question set, common instruction, window policy,
  client version, and extraction source hashes. Changed feature definitions
  require a new feature version.
- Each window is identified by text hash, recipe ID, and character offsets.
  A committed window and its per-feature JSON answers are atomic and immutable.
  Full request/response JSON, native model, worker and completion time are retained.
- An interrupted run with the same recipe resumes committed windows and persisted
  overflow split trees. In-flight work may run again after a crash. A recipe
  change, including a change to how its digest is computed, starts a new inference
  identity. Existing snapshots and recipe records retain their original provenance.
- Windows preserve original whitespace. Whitespace-only texts have source mappings
  but no model answers. There is no synthetic zero or unknown answer.
- Connection errors and HTTP 502/503 use bounded backoff. The pinned server's
  whole-prompt context and physical batch limits trigger window bisection.
  A limit on the fixed questions and options fails with the server diagnostic
  and does not add a split for that window. Invalid responses fail validation.
  Ordinary failures drain already submitted requests before exiting.
  [Pinned server limits](https://github.com/ggml-org/llama.cpp/blob/b12676/tools/server/server-context.cpp#L3683-L3723)

One client process owns writes to a local SQLite WAL database. Do not place the
active file on NFS. The first invocation creates the database. Existing
unversioned databases with tables are rejected. Any future import of legacy
results must preserve their original recipe and response semantics.

For a consistent backup while a run is active, use SQLite's backup mechanism:

```bash
python3.12 - <<'PY'
import sqlite3
from contextlib import closing
with closing(sqlite3.connect('/local/persistent/path/extraction.sqlite')) as source:
    with closing(sqlite3.connect('/path/to/backup.sqlite')) as target:
        source.backup(target)
PY
```

Verify the backup before copying it to shared storage. Copying only the main SQLite
file while WAL writes are active is not a consistent backup.

## Downstream snapshot

Use a consistent SQLite snapshot as the downstream interface. Check
`PRAGMA user_version` (currently `1`). Select the intended `reviews.dataset` and
`windows.recipe_id` (printed when extraction starts). Join `reviews` to `windows`
on `text_hash`, then join `answers.window_id` to `windows.id`. Inspect `features`
by `(id, version)` for the definition of each typed JSON `answers.value`. The
recipe and model tables retain inference identity. `windows` holds raw request
and response JSON. The half-open character offsets `[start, end)` index the
original text in `texts`. `splits` records parent spans and split points.

Compare source mappings with the expected review IDs and verify that completed
leaf spans cover each expected nonblank review with no gaps or overlaps. Verify
the expected versioned answers for every completed leaf. A limited or interrupted
run can produce a consistent snapshot with incomplete coverage. Whitespace-only
reviews have a source mapping and no expected spans. Apply training-only
filtering and profile aggregation downstream. W&B publication and recovery
remain separate work.

## Supervised runs

`just extract` (see [Workflow](#workflow)) builds this command from `run.json`.
For a long run, start the client through `scripts/extraction_supervisor.py` in a
`tmux` session on a lab host. The supervisor restarts the client after a crash,
copies the local database to the shared disk with the SQLite backup API every
`--interval` seconds and on exit, and writes `<backup>.status.json` (state, host,
restarts). It stops cleanly on SIGTERM, so it also runs under Slurm with
`--signal=B:TERM@300`. Pass `--max-failures N` to the client to log and skip up to
N windows with a non-retryable error; a later resume retries them.

```bash
PYTHONPATH=src python3.12 scripts/extraction_supervisor.py \
  --db /var/tmp/$USER/run/extraction.sqlite \
  --backup /ziob/$USER/features/runs/<run>/extraction.sqlite --interval 1800 -- \
  --input reviews.jsonl --dataset <dataset> --features features.json \
  --state-file state.txt --model-id <model-id> --model-metadata model-metadata.json \
  --url http://<gateway-ip>:8080 --concurrency 26 --max-failures 500
```

Use about two requests in flight per healthy worker. Run the client against the
internal gateway address from a lab host, not through the public tunnel.

To move a run to another host, stop it, copy the last backup to the new host's
local disk and start the same command there. Committed windows are reused.

## Central store

Merge finished run databases and backups into one central store, then browse it:

```bash
just merge-features /path/to/features.sqlite run-a.sqlite run-b.sqlite
just features-ui /path/to/features.sqlite
```

`just features-ui` counts the table rows once into `<store>.inspect.json`.
Without it, Datasette counts every row of an immutable store on each index page,
which takes minutes for a large store. `just merge-features` deletes the file,
because a merge changes the counts.

Do not merge a backup that a running supervisor may replace: on NFS, a replaced
file fails the reader with "disk I/O error". Copy it to local disk first with the
SQLite backup API (as in the backup example above) and merge the copy. Each source
merges in its own transaction, so a failed source leaves the others merged.

The merge opens sources read-only, rejects a changed feature definition, model
metadata or review text under an existing key, and skips windows that the store
already holds. `--rename OLD=NEW` stores a source dataset under its central name.
The `coverage` table and the `feature_catalog` view summarize what each dataset
has. See [ADR 0006](decisions/0006-central-feature-store.md).
