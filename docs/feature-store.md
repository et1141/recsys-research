# Feature Store, Cluster Extraction, and Unified Runs

**TL;DR:** Extracted review features live in one Parquet tree (`data/features/`, mirrored at `/Ziob/333490/recsys-data/features/` on `cymes`) with a lightweight, rebuildable DuckDB view layer (`catalog.duckdb`). Use `recsysup features list|status|dry-run` before launching GPU work, run heterogeneous extractions through `scripts/jev_cluster.py`, ingest results through `recsysup features ingest`, and run experiments through `recsysup exp` with `spec.toml` and `configs/profiles.toml`.

---

## 1. Data model

The feature store keeps all extracted values in one place with four core entities. For the historical background and rationale behind this design, see [ADR 0008](decisions/0008-parquet-duckdb-feature-store.md).

| Entity | What it represents | Example |
| --- | --- | --- |
| `feature` | What you want to measure | `work_genre`, `preference_violence_gore`, `author_expertise` |
| `recipe` | How a whole joint pack was extracted (`recipe_name` + `description`) | `core12`, `addon-v2`, `movies-keep4` (model, prompt, pack, decoding) |
| `variant` | One feature extracted by one recipe (`variant_name = <feature_id>@<recipe_name>`) | `preference_violence_gore@movies-keep4` |
| `run` | One concrete execution covering a subset of reviews | `full-keep-movies` (`< 2012`) and `fill-keep-movies` (missing `< 2013`) |

Multiple non-overlapping runs of the same `variant_id` combine automatically into one coverage view. An `experiment` stays outside the store (in `research/experiments/`, `spec.toml`, and W&B) so we do not maintain two registries.

### Tables and relationships

```mermaid
erDiagram
    DATASETS ||--o{ REVIEWS : contains
    DATASETS ||--o{ RUNS : scopes
    FEATURES ||--o{ VARIANTS : defines
    RECIPES ||--o{ VARIANTS : produces
    RECIPES ||--o{ RUNS : executed_by
    VARIANTS ||--o{ VALUES : stores
    RUNS ||--o{ VALUES : commits
    REVIEWS ||--o{ VALUES : annotated_by

    DATASETS {
        string dataset_id PK
        string raw_path
        string raw_sha256
        int total_reviews
        int blank_reviews
        string description
    }
    REVIEWS {
        string dataset_id PK
        string review_id PK
        string user_id
        string item_id
        float rating
        int year
        int word_count
        int char_count
        bool is_blank
    }
    FEATURES {
        string feature_id PK
        string axis
        string role
        string description
    }
    RECIPES {
        string recipe_id PK
        string recipe_name UK
        string description
        string model_name
        string model_weights_sha256
        int pack_size
        string state_prefix
    }
    VARIANTS {
        string variant_id PK
        string variant_name UK
        string feature_id FK
        string recipe_id FK
        string prompt_sha256
        string prompt_instructions
        string criteria_json
    }
    RUNS {
        string run_id PK
        string dataset_id FK
        string recipe_id FK
        string content_sha256
        string legacy_recipe_id
        int rows_count
        int unique_reviews
    }
    VALUES {
        string dataset_id PK
        string feature PK
        string variant PK
        string run PK
        string review_id PK
        int start PK
        int end PK
        map probs
        string top_label
        float top_prob
        float p_unknown
    }
```

### End-to-end flow

```mermaid
flowchart TD
    subgraph S1["1. Extract (on cymes / cluster)"]
        RAW["Raw reviews (*.json.gz)"]
        EXT["GPU workers (Slurm + 3060)"]
        SHARDS["answers.jsonl.gz shards"]
        RAW --> EXT --> SHARDS
    end

    subgraph S2["2. Store (Parquet + DuckDB)"]
        INIT["init-dataset -> reviews.parquet"]
        ING["ingest (validate + hash)"]
        PARQ["values/ + registry/ (Parquet)"]
        CAT["catalog.duckdb (SQL views)"]
        RAW --> INIT --> ING
        SHARDS --> ING --> PARQ
        PARQ -->|"rsync to Mac"| CAT
    end

    subgraph S3["3. Use"]
        EDA["EDA: list / status / random"]
        EXP["recsysup exp (profiles + k-NN)"]
        CAT --> EDA
        CAT --> EXP
    end
```

---

## 2. File layout on disk

```text
data/features/                                # mirrored at /Ziob/333490/recsys-data/features/
  catalog.duckdb                              # rebuildable SQL views only (no copied data)
  registry/
    datasets.parquet                          # dataset_id, raw_path, raw_sha256, counts
    features.parquet                          # feature_id, axis, role, description
    recipes.parquet                           # recipe_id, recipe_name, description, model, pack_size, state_prefix
    variants.parquet                          # variant_id, variant_name, feature_id, recipe_id, prompt_sha256, criteria_json
    runs.parquet                              # run_id, dataset_id, recipe_id, content_sha256, legacy_recipe_id, counts
  amazon-2014__movies_5core/
    reviews.parquet                           # metadata for every review (no duplicated text)
    values/
      feature=preference_violence_gore/
        variant=<sha256>/
          run=full-keep-movies.parquet
          run=fill-keep-movies.parquet
```

### What is inside each file

- **`reviews.parquet`** (1 file per dataset):
  `review_id`, `user_id`, `item_id`, `rating`, `timestamp`, `year` (UTC), `word_count`, `char_count`, `is_blank`.
  Review text stays in `data/raw/`. Keeping blank reviews with `is_blank = true` makes coverage queries show exact counts for total, eligible, and blank rows. `init-dataset` rejects duplicate `review_id`s and refuses to overwrite an existing `dataset_id` when `raw_sha256` changes.
- **`run=<run_id>.parquet`** (1 file per `(feature, variant, run)`, zstd-compressed):
  `review_id`, `start`, `end`, `input_tokens`, `probs` (`MAP<STRING, FLOAT32>`), `top_label`, `top_prob`, `p_unknown` (nullable when `"unknown"` is not an option).
  Each row is one extracted window `(review_id, start, end)`. Short reviews have one row; long reviews split into multiple windows keep every window.
- **`catalog.duckdb`**:
  Contains only SQL views built from the Parquet files:
  - `datasets`, `features`, `recipes`, `variants`, `runs`
  - `v_reviews` — all datasets' reviews with `dataset_id`
  - `v_values` — window-level values from committed runs only (`INNER JOIN runs` and `variants`), with `dataset_id`, `feature`, `variant`, `run`
  - `v_review_values` — auxiliary EDA view with 1 row per `(dataset_id, feature, variant, review_id)` (`n_windows`, summed `input_tokens`, and `top_label`/`top_prob`/`p_unknown` all taken from the single longest window so probabilities stay consistent). Use raw `v_values` for experiments and apply window aggregation inside profile configuration.
  - `v_coverage` — distinct done reviews per `(dataset_id, feature, variant, year)`

You can delete `catalog.duckdb` at any time and rebuild it in ~1 second with `recsysup features rebuild-catalog`. You can also `rsync` a single `feature=...` or `variant=...` directory without copying the whole store.

---

## 3. Canonical hashes (`prompt_sha256`, `recipe_id`, `variant_id`)

**Principle:** `recipe_id` uniquely identifies the mathematical extraction function $P(\text{answers} \mid \text{review\_text})$. Anything that changes the answer distribution goes into the hash; anything about hardware, scheduling, or labels goes into metadata on `recipes` / `runs` / `features` (or stays in the source run's logs).

All hashes use SHA-256 over canonical JSON (`sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")`). See [ADR 0008](decisions/0008-parquet-duckdb-feature-store.md).

```python
# 1. One question's prompt definition (independent of model and pack)
prompt_sha256 = sha256_canonical({
    "schema_version": "prompt-v1",
    "type": question["type"],
    "instructions": question["instructions"],
    "criteria": question["criteria"],
})

# 2. Whole joint-pack extraction method
recipe_id = sha256_canonical({
    "schema_version": "recipe-v1",
    "backend": "jev-systemone",
    "model_weights_sha256": "<sha256 of weights file>",
    "runtime_version": "llama.cpp-b12676",
    "decoding": {"mode": "systemone_logits"},
    "state_prefix": "<exact contents of movies.state.txt>",
    "state_wrapper": "\n<review>\n{text}\n</review>",
    "segmentation": {
        "strategy": "contiguous-word-windows-overflow-character-bisection-v1",
        "max_words": 1500,
    },
    "questions": {
        fid: {
            "type": q["type"],
            "instructions": q["instructions"],
            "criteria": q["criteria"],
        }
        for fid, q in pack_questions.items()
    },
})

# 3. One feature under one recipe
variant_id = sha256_canonical({
    "schema_version": "variant-v1",
    "recipe_id": recipe_id,
    "feature_id": feature_id,
})
```

### Intentionally excluded from `recipe_id`

- `LLAMA_CTX` (`8192` vs `4096`), GPU type, host, CUDA version — otherwise one heterogeneous run (`3090` + `3080` + `3060`) would split into separate `recipe_id`s despite passing the smoke gate. Any window split on long reviews stays explicit in `(start, end)`.
- `implementation_sha256` / git commit — code refactors do not change the answer distribution.
- `recipe_name`, `run_id`, `model_id` alias, `feature.description`, `feature.version` — human labels only; any real prompt edit changes `instructions` or `criteria` and rotates the hashes automatically. Keep `recipe_name` short and feature-focused without repeating model names (for example `core12`, `addon-v2`, `movies-keep4`); each `recipe_name` maps 1-to-1 and immutably to one `recipe_id`, giving every feature a readable alias `variant_name = <feature_id>@<recipe_name>`.
- **`recipes.description`:** Leave `description` empty (`""`) unless there is non-obvious context worth recording — for example why the recipe was created, what changed compared to an earlier version, or what screening/hypothesis selected it. Do not repeat structured columns (feature list, model name, pack size, runtime).
- Export flags (`--vectors`, `all_options`) and `dataset` — they do not alter answer probabilities.

Execution details such as `git_commit`, GPU model, and `LLAMA_CTX` remain in the source run's logs and metadata (`logs/`, `answers.jsonl.gz`); `runs.parquet` stores `run_id`, `dataset_id`, `recipe_id`, `content_sha256`, `legacy_recipe_id`, `model_id`, `source_path`, and counts.

---

## 4. CLI commands and EDA snippet

```bash
# Register a raw dataset (creates <dataset>/reviews.parquet)
recsysup features init-dataset \
  --dataset amazon-2014__movies_5core \
  --raw data/raw/amazon-2014/reviews_Movies_and_TV_5.json.gz \
  --description "Amazon 2014 Movies & TV 5-core"

# Ingest a completed extraction out/ directory (stdlib + pyarrow only)
recsysup features ingest \
  --dataset amazon-2014__movies_5core \
  --run-id full-keep-movies \
  --out-dir /path/to/run/out \
  --features-json /path/to/features/movies.json \
  --state-file /path/to/features/movies.state.txt \
  --model-metadata /path/to/code/pilot/model-metadata.json \
  --model-name clef-flash-q4km \
  --recipe-name movies-keep4 \
  --shard-suffix=-movies

# Browse registered variants
recsysup features list
recsysup features list --dataset movies --recipe movies-keep4

# Check coverage for a date range (substring match works for --dataset)
recsysup features status --dataset movies --before 2013

# Inspect all extracted features for one review
recsysup features status --dataset movies --review 159

# Spot-check a random review (all features by default, or one feature with bars)
recsysup features random
recsysup features random --recipe movies-keep4
recsysup features random --name preference_violence_gore --known

# Estimate missing reviews, windows, and shards before spending GPU time
recsysup features dry-run --dataset movies --before 2013 --recipe movies-keep4
recsysup features dry-run --dataset movies --before 2013 --variant preference_violence_gore@movies-keep4
recsysup features dry-run --dataset movies --before 2013 --feature my_new_feature --new

# Rebuild catalog.duckdb after rsyncing new Parquet files
recsysup features rebuild-catalog
```

`ingest` validates every row before publishing: unique `feature_id`s in the schema, one consistent `legacy_recipe_id` across all shards in the run, `review_id` exists in `reviews.parquet` and is not blank, `0 <= start < end <= char_count`, `input_tokens >= 0`, exact question set and option set match, finite probabilities in `[0, 1]` summing to `1.0 ± 0.02`, no partial window overlap, and exact gap-free `[0, char_count)` coverage across each review's windows (combined with committed sibling runs of the same `variant_id`). Each run records an order-independent `content_sha256` and writes `runs.parquet` last as the commit marker; re-ingesting an identical `run_id` skips silently, while conflicting content or recipe raises an error. `dry-run` requires an unambiguous target unless `--new` is passed, and `dry-run --recipe` counts a review as done only when every feature in the recipe is present.

### Quick DuckDB snippet for EDA notebooks

```python
import duckdb

con = duckdb.connect("data/features/catalog.duckdb", read_only=True)

# Join one feature with review ratings and timestamps
df = con.execute("""
    SELECT r.review_id, r.user_id, r.item_id, r.rating, r.year,
           v.top_label, v.top_prob, v.p_unknown, v.probs['seeks'] AS p_seeks
    FROM v_values v
    JOIN v_reviews r USING (dataset_id, review_id)
    WHERE v.dataset_id = 'amazon-2014__movies_5core'
      AND v.feature = 'preference_violence_gore'
      AND r.year < 2013
""").df()
```

---

## 5. Heterogeneous cluster extraction (`scripts/jev_cluster.py`)

Extraction runs combine two compute pools over one shared NFS folder (`/Ziob/333490/recsys-runs/<name>/run/`):

1. **Slurm nodes** (`opus0` 2× RTX 3090, `opus2` 2× RTX 3080, `opus3` 2× RTX 3080). `opus1` is excluded due to faulty GPUs.
2. **JEV lab fleet** (RTX 3060 workstations scheduled by the central `qd` daemon via `q`).

There is **no central shard dispatcher**: `qd` only assigns lab machines to workers. Once a worker starts (on Slurm or on a lab RTX 3060), it runs its own `llama-server` and atomically claims free shards in `run/claims/`, writes results to `run/out/`, and grabs the next shard.

Key operational details:

- **Relative symlinks only:** Storage mounts as `/Ziob/333490/...` on `cymes`/Slurm and `/ziob/333490/...` (lowercase) on lab 3060 hosts.
- **Long reviews:** `src/recsysup/extraction/runner.py` splits reviews longer than `1500` words into contiguous windows and bisects any window that overflows context. Exact `(start, end)` spans are stored per row. On smaller-context cards (`--small`), a shard that would need extra splitting is released for a larger-context card.
- **Watchdog (`watch.sh`):** Relaunches stopped Slurm/fleet workers up to `--max-restarts`, waits instead of exiting when `/Ziob` free space drops to the `5 GiB` disk guard, auto-archives transient `FileNotFoundError` records from `lab007-14` into `run/failed.old/`, and skips permanently failed shards (`>= 3` records in `run/failed/`) so one bad shard never stalls a multi-pack chain.
- **Pre-flight estimate:** `python scripts/jev_cluster.py stage ... --dry-run-store --dataset movies --before 2013` queries the feature store to report missing reviews, windows, and shards without uploading anything.

---

## 6. Unified experiment runs (`recsysup exp`)

An experiment defines its grid declaratively in `research/experiments/<id>/spec.toml` and refers to named feature profiles from `configs/profiles.toml`:

```toml
# research/experiments/<id>/spec.toml
dataset = "books-2018-l2o-v1"
seeds = 3
confirm_seeds = 3

[[arm]]
method = "mf"
params = { learning_rate = [1e-3, 1e-2], similarity_weight = [0, 0.01, 0.1] }
profile = ["f18", "minilm"]
```

```toml
# configs/profiles.toml
[f18]
source = "features"
features = ["group:mixed18"]
table = "mixed18"
similarity = "per_type"
aggregation.score = { window = "mean", user = "distribution_mean" }
aggregation.choice = { window = "mean", user = "distribution_mean", unknown_gate = true }
graph = { k = 20, weighting = "similarity" }
```

How execution works in practice:

1. **`recsysup exp plan <spec>`** expands every `(arm, method, profile, params, seed)` cell and shows which cells are already done (W&B is the done index when `--wandb online`).
2. **Profile & k-NN graph build:** For each `(dataset, split, profile)` combination, the pipeline builds user/item profiles **from training reviews only**, computes item/user similarity, and builds the k-NN neighbourhood lists (`graph.k`). These artifacts are cached by the hash of the resolved profile dict, so all hyperparameter combinations and seeds reuse the same neighbourhood lists.
3. **Two-stage execution:**
   - **Stage 1 (`VALID`):** Runs the hyperparameter grid with `recsysup exp run <spec> --stage 1`, then picks the best config per arm with `recsysup exp select <spec>`.
   - **Stage 2 (`TEST`):** Runs the selected configs on fresh `confirm_seeds` with `--stage 2` on a clean committed tree.
4. **Bridging from the feature store to training:** Today, `src/recsysup/profiles/` reads `data/processed/<split>/features/<table>.npz` (previously created by `recsysup export-features --store <sqlite>`). After ingesting runs into `data/features/`, you can query any feature subset directly in DuckDB for EDA; exporting a selected subset straight from DuckDB/Parquet to `.npz` (`features.npz`) keeps the existing training path unchanged.

See [docs/training.md](training.md) for executor options (`local`, `slurm`, `queue`, `modal`) and [docs/wandb-conventions.md](wandb-conventions.md) for run tracking.
