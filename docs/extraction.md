# Review feature extraction

**TL;DR:** Use `recsysup extract run` on `cymes` to run end-to-end cluster feature extraction (prepare shards → smoke pilot & GPU launch → watchdog → ingest into the Parquet feature store). Every run lives under `/Ziob/333490/recsys-runs/extractions/<run_id>/`. You can also run each stage separately (`prepare`, `launch`, `watch`, `status`, `stop`, `ingest`).

---

## 1. Pipeline overview

```mermaid
flowchart TD
    DEF["features.json + state.txt + --compute"] --> PREP["1. recsysup extract prepare"]
    STORE["Parquet feature store (PR #9)"] -->|"exclude done reviews"| PREP
    RAW["Raw dataset (.json.gz / .jsonl.gz)"] --> PREP
    PREP --> RUNDIR["/Ziob/333490/recsys-runs/extractions/&lt;run_id&gt;/"]
    RUNDIR --> PILOT["2a. Smoke pilot (1 GPU)"]
    PILOT --> REF["smoke/reference/answers.jsonl.gz"]
    REF --> LAUNCH["2b. recsysup extract launch"]
    LAUNCH --> SLURM["Slurm: opus0 (2x3090), opus2/3 (2x3080)"]
    LAUNCH --> FLEET["JEV fleet: lab RTX 3060 (q)"]
    SLURM --> OUT["out/&lt;shard&gt;/answers.jsonl.gz"]
    FLEET --> OUT
    OUT --> WATCH["3. recsysup extract watch (relaunch + disk guard)"]
    WATCH --> ING["4. recsysup extract ingest"]
    ING --> STORE
```

`recsysup extract run` chains all four stages into one resumable command. If a run is interrupted or stopped with `STOP`, run the exact same command (or `recsysup extract watch <run_id>`) to resume without repeating finished shards.

---

## 2. Canonical directory layout

Every run uses the same layout under `/Ziob/333490/recsys-runs/extractions/<run_id>/` (override with `RECSYSUP_EXTRACT_ROOT`):

```text
/Ziob/333490/recsys-runs/extractions/<run_id>/
  run.json                  # immutable run spec, recipe_id, compute, shard counts
  features.json             # frozen copy of selected feature definitions
  state.txt                 # frozen shared prompt prefix
  model-metadata.json       # frozen model weights SHA-256 and runtime build
  code/src/recsysup/        # frozen stdlib extraction worker (immune to git updates)
  shards/                   # omitted when reusing --shards-dir
    reviews/00000-n.jsonl   # normal shards (<= 750 words)
    reviews/00001-L.jsonl   # long-review shards (> 750 words)
    smoke/smoke.jsonl       # fixed 10-review smoke set
    manifest.tsv
    shards.sha256
    provenance.json
  scripts/                  # generated pilot.json, fleet.json, pilot.sbatch, slurm-*.sbatch
  smoke/
    reference/answers.jsonl.gz
    <worker>/answers.jsonl.gz
  out/<shard>/answers.jsonl.gz
  claims/<shard>/owner      # atomic mkdir lock with 30s heartbeat
  failed/<shard>.<worker>.<ts>
  failed.old/               # archived transient NFS errors
  logs/
    watch.log
    slurm-<jobid>.out
  submitted-jobs.txt
  ingest-result.json        # written after successful ingest
```

To extract multiple feature packs over the same review subset without duplicating shards, pass `--shards-dir /Ziob/333490/recsys-runs/extractions/<first-run>/shards`. `prepare` links `<run_id>/shards` as a **relative symlink** so both `/Ziob` (`cymes`/Slurm) and `/ziob` (lab 3060 hosts) resolve it cleanly.

Keep reusable feature schemas (`*.json`) and shared state files (`*.state.txt`) under `configs/features/` in the repository — never copy them from old experiment folders (`032`/`033`).

---

## 3. Compute pools

Pass `--compute` as a comma-separated list:

| Target | Hardware | Notes |
| --- | --- | --- |
| `all` (default) | `3060,opus0,opus2,opus3` | Excludes `opus1` (faulty GPUs). |
| `3060` | JEV lab RTX 3060 fleet via `q` | Uses `/ziob/` lowercase mount path automatically. |
| `opus0` | Slurm 2× RTX 3090 | Runs with `LLAMA_CTX=8192`. |
| `opus2`, `opus3` | Slurm 2× RTX 3080 | Probes `8192 -> 6144 -> 4096` context at job start. |
| `opus1` | Slurm 2× RTX 3080 | Excluded from `all`. Explicit selection prints a warning. |

`worker.py` uses only the Python 3.12 standard library, so GPU nodes do not need `pyarrow`, `duckdb`, or `torch`.

---

## 4. Quickstart on `cymes`

Run pre-flight checks first to avoid redundant GPU work:

```bash
recsysup features status --dataset movies --before 2013
recsysup features dry-run --dataset movies --before 2013 --recipe my-pack
```

### Option A: Single E2E command (recommended, inside `tmux`)

```bash
tmux new-session -d -s extract-mood \
  "/Ziob/333490/recsys-lab/.venv/bin/recsysup extract run \
    --run-id movies-mood-202612 \
    --dataset amazon-2014__movies_5core \
    --features path/to/features.json \
    --state-file path/to/state.txt \
    --recipe-name movies-mood \
    --before 2013 \
    --compute 3060,opus0,opus2,opus3"
```

Preview missing reviews and shard counts without creating any files or submitting jobs:

```bash
recsysup extract run ... --dry-run
```

### Option B: Stage by stage

```bash
# 1. Prepare shards, frozen code, and job scripts
recsysup extract prepare \
  --run-id movies-mood-202612 \
  --dataset amazon-2014__movies_5core \
  --features path/to/features.json \
  --state-file path/to/state.txt \
  --recipe-name movies-mood \
  --before 2013 \
  --compute all

# 2. Run smoke pilot and submit workers
recsysup extract launch movies-mood-202612

# 3. Monitor and auto-relaunch until complete
recsysup extract watch movies-mood-202612 --interval 300 --max-restarts 10

# Inspect or stop at any time
recsysup extract status movies-mood-202612
recsysup extract stop movies-mood-202612

# 4. Validate and ingest into /Ziob/333490/recsys-data/features/
recsysup extract ingest movies-mood-202612
```

Use `--select fid1 fid2` to extract a subset of features from a larger `features.json`. Use `--until 2026-12-27T18:00` to stop watching at a wall-clock cutoff.

---

## 5. Feature definitions

Supply a JSON object with a nonempty `features` list. Each feature has `id`, positive integer `version`, `description`, and `question` (`type`: `noul`, `choice`, or `score`, plus `instructions` and `criteria`):

```json
{
  "features": [
    {
      "id": "work_pacing",
      "version": 1,
      "description": "Perceived pacing of the movie.",
      "question": {
        "type": "score",
        "instructions": "How fast-paced is the movie according to this review?",
        "criteria": ["slow", "medium", "fast"]
      }
    }
  ]
}
```

- `noul`: `criteria` has keys `"true"` and `"false"`.
- `choice`: `criteria` maps 2–255 option IDs to descriptions.
- `score`: `criteria` is an ordered list of 2–10 distinct level descriptions.

Provide `state.txt` with the shared instruction prefix. Reviews are appended inside `<review>...</review>`. Increase `version` when changing a feature definition. See [docs/feature-store.md](feature-store.md) for how `recipe_id` and `variant_id` hashes work.

---

## 6. Fault tolerance and recovery

```mermaid
flowchart LR
    FREE["Free shard"] --> CLAIM["Atomic mkdir claim"]
    CLAIM --> RUN["Run llama-server + runner"]
    RUN -->|ok| PUB["Atomic rename -> out/&lt;shard&gt;/"]
    RUN -->|error| FAIL["Write failed/&lt;shard&gt;.&lt;worker&gt;.&lt;ts&gt;"]
    FAIL -->|"< 3 failures"| FREE
    FAIL -->|">= 3 failures"| SKIP["Skip shard (run continues)"]
    CLAIM -->|"heartbeat stale > 15m"| FREE
```

- **Smoke gate:** The first pilot worker creates `smoke/reference/answers.jsonl.gz`. Every other worker runs the same 10 reviews and exits with code `3` if any probability differs by more than `0.02`.
- **Per-shard isolation:** One failing shard never kills the run. After 3 failure records in `failed/`, workers and `watch` skip that shard and finish the rest. `ingest` prints a warning listing the skipped count.
- **Stale claims:** Each worker touches `claims/<shard>/owner` every 30 s. Claims idle for more than 15 minutes are reclaimed atomically.
- **Transient NFS errors:** `watch` automatically moves `lab007-14` `FileNotFoundError` records to `failed.old/` so those shards are retried.
- **Disk guard:** Workers and `watch` pause safely when free space on `/Ziob` drops to `5 GiB`.
- **Graceful stop:** `recsysup extract stop <run_id>` creates `STOP`. Workers finish cleanly without recording failures.
- **Partial ingest:** If a run paused early, ingest completed shards with `recsysup extract ingest <run_id> --allow-partial`.

---

## 7. Legacy single-client SQLite mode

For small direct-HTTP runs against a single endpoint (without Slurm or the JEV fleet), `python3.12 -m recsysup.extraction` remains available and writes directly to a local SQLite WAL store. See [ADR 0005](decisions/0005-extraction-store.md) for its schema and recovery rules. Cluster extraction uses `recsysup extract` and [ADR 0009](decisions/0009-unified-cluster-extraction.md).
