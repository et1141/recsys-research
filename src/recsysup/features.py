"""Centralized Parquet + DuckDB feature store for RECSYSUP.

Entity model (see docs/decisions/0008-parquet-duckdb-feature-store.md):
- feature: what is measured (`work_*`, `preference_*`, `author_*`).
- recipe:  how a whole joint pack is extracted (canonical hash of model weights,
           runtime, decoding, state prefix/wrapper, segmentation, all questions).
- variant: one feature under one recipe (`(recipe_id, feature_id)`).
- run:     one extraction execution covering a subset of reviews.

Ingestion (`init-dataset`, `ingest`) uses only stdlib + `pyarrow` so this module
can run standalone on remote hosts where `duckdb` is not installed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_STORE_ROOT = Path("data/features")
DEFAULT_BACKEND = "jev-systemone"
DEFAULT_STATE_WRAPPER = "\n<review>\n{text}\n</review>"
DEFAULT_DECODING: dict[str, Any] = {"mode": "systemone_logits"}
DEFAULT_SEGMENTATION_STRATEGY = (
    "contiguous-word-windows-overflow-character-bisection-v1"
)
DEFAULT_MAX_WORDS = 1500
PROB_SUM_TOL = 0.02
FLUSH_ROWS = 50_000

DATASETS_SCHEMA = pa.schema(
    [
        ("dataset_id", pa.string()),
        ("raw_path", pa.string()),
        ("raw_sha256", pa.string()),
        ("total_reviews", pa.int64()),
        ("blank_reviews", pa.int64()),
        ("description", pa.string()),
        ("created_at", pa.string()),
    ]
)

FEATURES_SCHEMA = pa.schema(
    [
        ("feature_id", pa.string()),
        ("axis", pa.string()),
        ("role", pa.string()),
        ("description", pa.string()),
    ]
)

RECIPES_SCHEMA = pa.schema(
    [
        ("recipe_id", pa.string()),
        ("backend", pa.string()),
        ("model_weights_sha256", pa.string()),
        ("runtime_version", pa.string()),
        ("model_name", pa.string()),
        ("decoding_json", pa.string()),
        ("pack_name", pa.string()),
        ("pack_size", pa.int32()),
        ("pack_features_json", pa.string()),
        ("state_prefix", pa.string()),
        ("state_wrapper", pa.string()),
        ("segmentation_json", pa.string()),
        ("created_at", pa.string()),
    ]
)

VARIANTS_SCHEMA = pa.schema(
    [
        ("variant_id", pa.string()),
        ("feature_id", pa.string()),
        ("recipe_id", pa.string()),
        ("prompt_sha256", pa.string()),
        ("prompt_version", pa.string()),
        ("prompt_type", pa.string()),
        ("prompt_instructions", pa.string()),
        ("options_json", pa.string()),
    ]
)

RUNS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("dataset_id", pa.string()),
        ("recipe_id", pa.string()),
        ("legacy_recipe_id", pa.string()),
        ("model_id", pa.string()),
        ("source_path", pa.string()),
        ("shards_count", pa.int64()),
        ("rows_count", pa.int64()),
        ("unique_reviews", pa.int64()),
        ("ingested_at", pa.string()),
        ("notes", pa.string()),
    ]
)

REVIEWS_SCHEMA = pa.schema(
    [
        ("review_id", pa.string()),
        ("user_id", pa.string()),
        ("item_id", pa.string()),
        ("rating", pa.float32()),
        ("timestamp", pa.int64()),
        ("year", pa.int16()),
        ("word_count", pa.int32()),
        ("is_blank", pa.bool_()),
    ]
)

VALUES_SCHEMA = pa.schema(
    [
        ("review_id", pa.string()),
        ("start", pa.int32()),
        ("end", pa.int32()),
        ("input_tokens", pa.int32()),
        ("probs", pa.map_(pa.string(), pa.float32())),
        ("top_label", pa.string()),
        ("top_prob", pa.float32()),
        ("p_unknown", pa.float32()),
    ]
)


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def canonical_json(value: Any) -> str:
    """Serialize deterministically with sorted keys and no NaN/Inf."""
    return json.dumps(
        value,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def sha256_canonical(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def compute_prompt_sha256(question: dict[str, Any]) -> str:
    return sha256_canonical(
        {
            "schema_version": "prompt-v1",
            "type": question["type"],
            "instructions": question["instructions"],
            "criteria": question["criteria"],
        }
    )


def compute_recipe_id(
    *,
    backend: str,
    model_weights_sha256: str,
    runtime_version: str,
    decoding: dict[str, Any],
    state_prefix: str,
    state_wrapper: str,
    segmentation: dict[str, Any],
    questions: dict[str, dict[str, Any]],
) -> str:
    return sha256_canonical(
        {
            "schema_version": "recipe-v1",
            "backend": backend,
            "model_weights_sha256": model_weights_sha256.lower(),
            "runtime_version": runtime_version,
            "decoding": decoding,
            "state_prefix": state_prefix,
            "state_wrapper": state_wrapper,
            "segmentation": segmentation,
            "questions": {
                fid: {
                    "type": q["type"],
                    "instructions": q["instructions"],
                    "criteria": q["criteria"],
                }
                for fid, q in questions.items()
            },
        }
    )


def compute_variant_id(*, recipe_id: str, feature_id: str) -> str:
    return sha256_canonical(
        {
            "schema_version": "variant-v1",
            "recipe_id": recipe_id.lower(),
            "feature_id": feature_id,
        }
    )


def parse_feature_role_axis(feature_id: str) -> tuple[str, str]:
    for prefix in ("work_", "preference_", "author_"):
        if feature_id.startswith(prefix):
            return prefix[:-1], feature_id.removeprefix(prefix)
    return "other", feature_id


def _sql_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _write_table_atomic(table: pa.Table, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def _upsert_registry(
    path: Path, schema: pa.Schema, pk_col: str, new_rows: list[dict[str, Any]]
) -> None:
    if not new_rows:
        if not path.exists():
            empty = pa.Table.from_pylist([], schema=schema)
            _write_table_atomic(empty, path)
        return
    new_keys = {row[pk_col] for row in new_rows}
    kept: list[dict[str, Any]] = []
    if path.exists():
        existing = pq.read_table(path).to_pylist()
        kept = [r for r in existing if r[pk_col] not in new_keys]
    merged = kept + new_rows
    merged.sort(key=lambda r: str(r[pk_col]))
    table = pa.Table.from_pylist(merged, schema=schema)
    _write_table_atomic(table, path)


def _load_registry_rows(root: Path, table_name: str) -> list[dict[str, Any]]:
    path = root / "registry" / f"{table_name}.parquet"
    if not path.exists():
        return []
    return pq.read_table(path).to_pylist()


def _file_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _maybe_rebuild_catalog(root: Path) -> bool:
    try:
        import duckdb  # noqa: F401
    except ImportError:
        return False
    rebuild_catalog(root)
    return True


def init_dataset(
    *,
    root: Path = DEFAULT_STORE_ROOT,
    dataset_id: str,
    raw_path: Path,
    description: str = "",
    skip_raw_sha: bool = False,
) -> dict[str, Any]:
    """Build `<dataset_id>/reviews.parquet` and register the dataset."""
    if not raw_path.exists():
        raise FileNotFoundError(raw_path)
    raw_sha = "" if skip_raw_sha else _file_sha256(raw_path)
    ds_dir = root / dataset_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    reviews_path = ds_dir / "reviews.parquet"
    tmp_path = reviews_path.with_name(f".{reviews_path.name}.tmp.{os.getpid()}")

    opener = gzip.open if raw_path.suffix == ".gz" else open
    buf: dict[str, list[Any]] = defaultdict(list)
    total = 0
    blanks = 0
    writer: pq.ParquetWriter | None = None
    try:
        writer = pq.ParquetWriter(tmp_path, REVIEWS_SCHEMA, compression="zstd")
        with opener(raw_path, "rt", encoding="utf-8") as fh:
            for index, line in enumerate(fh):
                if not line.strip():
                    continue
                row = json.loads(line)
                review_text = row.get("reviewText", "") or ""
                is_blank = not review_text.strip()
                if is_blank:
                    blanks += 1
                    word_count = 0
                else:
                    summary = row.get("summary")
                    full_text = (
                        f"Title: {summary}\n\n{review_text}"
                        if summary is not None
                        else review_text
                    )
                    word_count = len(full_text.split())
                ts = int(row.get("unixReviewTime", row.get("timestamp", 0)))
                year = datetime.fromtimestamp(ts, UTC).year
                rid = str(row.get("review_id", index))
                user_id = str(row.get("reviewerID", row.get("user_id", "")))
                item_id = str(row.get("asin", row.get("item_id", "")))
                rating = float(row.get("overall", row.get("rating", 0.0)))

                buf["review_id"].append(rid)
                buf["user_id"].append(user_id)
                buf["item_id"].append(item_id)
                buf["rating"].append(rating)
                buf["timestamp"].append(ts)
                buf["year"].append(year)
                buf["word_count"].append(word_count)
                buf["is_blank"].append(is_blank)
                total += 1
                if len(buf["review_id"]) >= FLUSH_ROWS:
                    writer.write_table(
                        pa.Table.from_pydict(dict(buf), schema=REVIEWS_SCHEMA)
                    )
                    buf.clear()
        if buf:
            writer.write_table(pa.Table.from_pydict(dict(buf), schema=REVIEWS_SCHEMA))
            buf.clear()
        writer.close()
        writer = None
        os.replace(tmp_path, reviews_path)
    finally:
        if writer is not None:
            writer.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    _upsert_registry(
        root / "registry" / "datasets.parquet",
        DATASETS_SCHEMA,
        "dataset_id",
        [
            {
                "dataset_id": dataset_id,
                "raw_path": str(raw_path),
                "raw_sha256": raw_sha,
                "total_reviews": total,
                "blank_reviews": blanks,
                "description": description,
                "created_at": _now_iso(),
            }
        ],
    )
    catalog_built = _maybe_rebuild_catalog(root)
    return {
        "dataset_id": dataset_id,
        "reviews_path": str(reviews_path),
        "raw_sha256": raw_sha,
        "total_reviews": total,
        "blank_reviews": blanks,
        "eligible_reviews": total - blanks,
        "catalog_rebuilt": catalog_built,
    }


def _resolve_model_info(
    *,
    model_metadata: Path | None,
    model_weights_sha256: str | None,
    runtime_version: str | None,
    model_name: str | None,
) -> tuple[str, str, str]:
    meta: dict[str, Any] = {}
    if model_metadata is not None:
        meta = json.loads(model_metadata.read_text(encoding="utf-8"))
    weights_sha = model_weights_sha256
    if not weights_sha:
        for key in ("model_weights_sha256", "weights_sha256", "sha256", "model_sha256"):
            val = meta.get(key)
            if isinstance(val, str) and len(val) == 64:
                weights_sha = val
                break
    if not weights_sha:
        raise ValueError(
            "model_weights_sha256 is required (pass --model-weights-sha256 or a metadata JSON containing weights_sha256)."
        )
    runtime = runtime_version
    if not runtime:
        build = meta.get("runtime_version") or meta.get("llama_cpp_build")
        if isinstance(build, str) and build:
            runtime = (
                build
                if build.startswith("llama.cpp-") or "/" in build or "-" in build
                else f"llama.cpp-{build}"
            )
    if not runtime:
        raise ValueError(
            "runtime_version is required (pass --runtime-version or a metadata JSON containing llama_cpp_build)."
        )
    name = model_name or str(meta.get("model_name") or meta.get("model") or meta.get("file") or "unknown")
    return weights_sha.lower(), runtime, name


def _options_from_question(question: dict[str, Any]) -> list[str]:
    criteria = question["criteria"]
    if isinstance(criteria, dict):
        return sorted(criteria.keys())
    if isinstance(criteria, list):
        return [str(x) for x in criteria]
    return []


def ingest_run(
    *,
    root: Path = DEFAULT_STORE_ROOT,
    dataset_id: str,
    run_id: str,
    out_dir: Path,
    features_json: Path,
    state_file: Path,
    model_metadata: Path | None = None,
    model_weights_sha256: str | None = None,
    runtime_version: str | None = None,
    model_name: str | None = None,
    pack_name: str | None = None,
    shard_suffix: str = "-movies",
    backend: str = DEFAULT_BACKEND,
    decoding: dict[str, Any] | None = None,
    state_wrapper: str = DEFAULT_STATE_WRAPPER,
    max_words: int = DEFAULT_MAX_WORDS,
    notes: str = "",
) -> dict[str, Any]:
    """Ingest a completed shard output directory into the Parquet feature store."""
    if not out_dir.is_dir():
        raise FileNotFoundError(out_dir)
    if not features_json.is_file():
        raise FileNotFoundError(features_json)
    if not state_file.is_file():
        raise FileNotFoundError(state_file)

    schema_data = json.loads(features_json.read_text(encoding="utf-8"))
    feature_defs: list[dict[str, Any]] = list(schema_data["features"])
    if not feature_defs:
        raise ValueError(f"No features found in {features_json}")
    questions: dict[str, dict[str, Any]] = {
        feat["id"]: {
            "type": feat["question"]["type"],
            "instructions": feat["question"]["instructions"],
            "criteria": feat["question"]["criteria"],
        }
        for feat in feature_defs
    }
    expected_qids = set(questions.keys())
    state_prefix = state_file.read_text(encoding="utf-8")
    if not state_prefix.strip():
        raise ValueError(f"State file is empty: {state_file}")

    weights_sha, runtime, resolved_model_name = _resolve_model_info(
        model_metadata=model_metadata,
        model_weights_sha256=model_weights_sha256,
        runtime_version=runtime_version,
        model_name=model_name,
    )
    decoding_obj = decoding if decoding is not None else dict(DEFAULT_DECODING)
    segmentation_obj = {
        "strategy": DEFAULT_SEGMENTATION_STRATEGY,
        "max_words": int(max_words),
    }
    recipe_id = compute_recipe_id(
        backend=backend,
        model_weights_sha256=weights_sha,
        runtime_version=runtime,
        decoding=decoding_obj,
        state_prefix=state_prefix,
        state_wrapper=state_wrapper,
        segmentation=segmentation_obj,
        questions=questions,
    )
    variant_ids = {
        fid: compute_variant_id(recipe_id=recipe_id, feature_id=fid)
        for fid in sorted(expected_qids)
    }

    shard_names = sorted(
        name
        for name in os.listdir(out_dir)
        if (not shard_suffix or name.endswith(shard_suffix))
        and (out_dir / name / "answers.jsonl.gz").is_file()
    )
    if not shard_names:
        raise ValueError(f"No matching shards found in {out_dir} (suffix={shard_suffix!r})")

    # Prepare writers to temporary files per feature
    values_root = root / dataset_id / "values"
    target_paths: dict[str, Path] = {}
    tmp_paths: dict[str, Path] = {}
    writers: dict[str, pq.ParquetWriter] = {}
    buffers: dict[str, dict[str, list[Any]]] = {}
    for fid in sorted(expected_qids):
        vid = variant_ids[fid]
        dest = values_root / f"feature={fid}" / f"variant={vid}" / f"run={run_id}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        target_paths[fid] = dest
        tmp_paths[fid] = tmp
        writers[fid] = pq.ParquetWriter(tmp, VALUES_SCHEMA, compression="zstd")
        buffers[fid] = defaultdict(list)

    # Check overlap against sibling runs of the same variant (using first feature as proxy;
    # we verify exact joint-pack keys on every row).
    sibling_keys: set[tuple[str, int, int]] = set()
    first_fid = min(expected_qids)
    first_dir = target_paths[first_fid].parent
    for sib in sorted(first_dir.glob("run=*.parquet")):
        if sib.name == f"run={run_id}.parquet":
            continue
        tbl = pq.read_table(sib, columns=["review_id", "start", "end"])
        rids = tbl.column("review_id").to_pylist()
        starts = tbl.column("start").to_pylist()
        ends = tbl.column("end").to_pylist()
        for key in zip(rids, starts, ends, strict=True):
            sibling_keys.add(key)

    seen_keys: set[tuple[str, int, int]] = set()
    unique_reviews: set[str] = set()
    rows_count = 0
    legacy_recipe_ids: set[str] = set()
    model_ids: set[str] = set()
    ordered_fids = sorted(expected_qids)

    try:
        for shard_name in shard_names:
            ans_path = out_dir / shard_name / "answers.jsonl.gz"
            with gzip.open(ans_path, "rt", encoding="utf-8") as fh:
                meta_line = fh.readline()
                if not meta_line:
                    raise ValueError(f"Empty answers file: {ans_path}")
                header = json.loads(meta_line)
                meta = header.get("meta", {})
                lrec = header.get("recipe_id") or meta.get("recipe_id")
                if lrec:
                    legacy_recipe_ids.add(str(lrec))
                mid = meta.get("model_id")
                if mid:
                    model_ids.add(str(mid))
                for line in fh:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    rid = str(row["review_id"])
                    start = int(row["start"])
                    end = int(row["end"])
                    in_tok = int(row.get("input_tokens", 0))
                    wkey = (rid, start, end)
                    if wkey in seen_keys:
                        raise ValueError(
                            f"Duplicate window key {wkey} inside run {run_id} (shard {shard_name})"
                        )
                    if wkey in sibling_keys:
                        raise ValueError(
                            f"Window key {wkey} in run {run_id} overlaps an existing run of variant {variant_ids[first_fid][:12]}"
                        )
                    seen_keys.add(wkey)
                    unique_reviews.add(rid)
                    answers = row["answers"]
                    if set(answers.keys()) != expected_qids:
                        raise ValueError(
                            f"Question mismatch in {shard_name} review {rid}: "
                            f"expected {sorted(expected_qids)}, got {sorted(answers.keys())}"
                        )
                    for fid in ordered_fids:
                        probs_raw = answers[fid]
                        probs_items: list[tuple[str, float]] = []
                        total_p = 0.0
                        top_label = ""
                        top_prob = -1.0
                        for opt, p in sorted(probs_raw.items()):
                            pf = float(p)
                            probs_items.append((opt, pf))
                            total_p += pf
                            if pf > top_prob:
                                top_prob = pf
                                top_label = opt
                        if abs(total_p - 1.0) > PROB_SUM_TOL:
                            raise ValueError(
                                f"Probability sum {total_p:.6f} out of tolerance in {shard_name} "
                                f"review {rid} feature {fid}"
                            )
                        p_unknown = (
                            float(probs_raw["unknown"]) if "unknown" in probs_raw else None
                        )
                        buf = buffers[fid]
                        buf["review_id"].append(rid)
                        buf["start"].append(start)
                        buf["end"].append(end)
                        buf["input_tokens"].append(in_tok)
                        buf["probs"].append(probs_items)
                        buf["top_label"].append(top_label)
                        buf["top_prob"].append(top_prob)
                        buf["p_unknown"].append(p_unknown)
                    rows_count += 1
                    if rows_count % FLUSH_ROWS == 0:
                        for fid in ordered_fids:
                            writers[fid].write_table(
                                pa.Table.from_pydict(dict(buffers[fid]), schema=VALUES_SCHEMA)
                            )
                            buffers[fid].clear()

        for fid in ordered_fids:
            if buffers[fid]:
                writers[fid].write_table(
                    pa.Table.from_pydict(dict(buffers[fid]), schema=VALUES_SCHEMA)
                )
                buffers[fid].clear()
            writers[fid].close()
        writers.clear()
        for fid in ordered_fids:
            os.replace(tmp_paths[fid], target_paths[fid])
    finally:
        for w in writers.values():
            w.close()
        for tmp in tmp_paths.values():
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    # Also verify no partial overlap across the remaining features' sibling files is impossible
    # since we enforce atomic joint-pack ingestion per run_id.
    reg_dir = root / "registry"
    feature_rows = []
    variant_rows = []
    for feat in feature_defs:
        fid = feat["id"]
        role, axis = parse_feature_role_axis(fid)
        feature_rows.append(
            {
                "feature_id": fid,
                "axis": axis,
                "role": role,
                "description": str(feat.get("description", "")),
            }
        )
        q = questions[fid]
        variant_rows.append(
            {
                "variant_id": variant_ids[fid],
                "feature_id": fid,
                "recipe_id": recipe_id,
                "prompt_sha256": compute_prompt_sha256(q),
                "prompt_version": f"v{feat['version']}" if "version" in feat else "v1",
                "prompt_type": q["type"],
                "prompt_instructions": q["instructions"],
                "options_json": canonical_json(_options_from_question(q)),
            }
        )

    existing_recipes = _load_registry_rows(root, "recipes")
    existing_pack_name = next(
        (r["pack_name"] for r in existing_recipes if r["recipe_id"] == recipe_id), None
    )
    resolved_pack_name = pack_name or existing_pack_name or run_id
    recipe_row = {
        "recipe_id": recipe_id,
        "backend": backend,
        "model_weights_sha256": weights_sha,
        "runtime_version": runtime,
        "model_name": resolved_model_name,
        "decoding_json": canonical_json(decoding_obj),
        "pack_name": resolved_pack_name,
        "pack_size": len(ordered_fids),
        "pack_features_json": canonical_json(ordered_fids),
        "state_prefix": state_prefix,
        "state_wrapper": state_wrapper,
        "segmentation_json": canonical_json(segmentation_obj),
        "created_at": _now_iso(),
    }
    run_row = {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "recipe_id": recipe_id,
        "legacy_recipe_id": ",".join(sorted(legacy_recipe_ids)),
        "model_id": ",".join(sorted(model_ids)),
        "source_path": str(out_dir),
        "shards_count": len(shard_names),
        "rows_count": rows_count,
        "unique_reviews": len(unique_reviews),
        "ingested_at": _now_iso(),
        "notes": notes,
    }

    _upsert_registry(reg_dir / "features.parquet", FEATURES_SCHEMA, "feature_id", feature_rows)
    _upsert_registry(reg_dir / "recipes.parquet", RECIPES_SCHEMA, "recipe_id", [recipe_row])
    _upsert_registry(reg_dir / "variants.parquet", VARIANTS_SCHEMA, "variant_id", variant_rows)
    _upsert_registry(reg_dir / "runs.parquet", RUNS_SCHEMA, "run_id", [run_row])

    catalog_built = _maybe_rebuild_catalog(root)
    return {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "recipe_id": recipe_id,
        "legacy_recipe_id": run_row["legacy_recipe_id"],
        "pack_name": resolved_pack_name,
        "features": len(ordered_fids),
        "shards": len(shard_names),
        "rows": rows_count,
        "unique_reviews": len(unique_reviews),
        "catalog_rebuilt": catalog_built,
    }


def _discover_datasets(root: Path) -> list[str]:
    if not root.exists():
        return []
    return sorted(
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name != "registry" and (p / "reviews.parquet").is_file()
    )


def rebuild_catalog(root: Path = DEFAULT_STORE_ROOT) -> Path:
    """Rebuild `catalog.duckdb` purely from Parquet registry and value partitions."""
    import duckdb

    root.mkdir(parents=True, exist_ok=True)
    db_path = root / "catalog.duckdb"
    tmp_path = db_path.with_name(f".{db_path.name}.tmp.{os.getpid()}")
    if tmp_path.exists():
        tmp_path.unlink()

    con = duckdb.connect(str(tmp_path))
    try:
        reg_schemas = {
            "datasets": "dataset_id VARCHAR, raw_path VARCHAR, raw_sha256 VARCHAR, total_reviews BIGINT, blank_reviews BIGINT, description VARCHAR, created_at VARCHAR",
            "features": "feature_id VARCHAR, axis VARCHAR, role VARCHAR, description VARCHAR",
            "recipes": "recipe_id VARCHAR, backend VARCHAR, model_weights_sha256 VARCHAR, runtime_version VARCHAR, model_name VARCHAR, decoding_json VARCHAR, pack_name VARCHAR, pack_size INTEGER, pack_features_json VARCHAR, state_prefix VARCHAR, state_wrapper VARCHAR, segmentation_json VARCHAR, created_at VARCHAR",
            "variants": "variant_id VARCHAR, feature_id VARCHAR, recipe_id VARCHAR, prompt_sha256 VARCHAR, prompt_version VARCHAR, prompt_type VARCHAR, prompt_instructions VARCHAR, options_json VARCHAR",
            "runs": "run_id VARCHAR, dataset_id VARCHAR, recipe_id VARCHAR, legacy_recipe_id VARCHAR, model_id VARCHAR, source_path VARCHAR, shards_count BIGINT, rows_count BIGINT, unique_reviews BIGINT, ingested_at VARCHAR, notes VARCHAR",
        }
        for name, empty_cols in reg_schemas.items():
            p = root / "registry" / f"{name}.parquet"
            if p.exists():
                con.execute(
                    f"CREATE VIEW {name} AS SELECT * FROM read_parquet({_sql_quote(str(p.resolve()))})"
                )
            else:
                con.execute(f"CREATE TABLE _empty_{name} ({empty_cols})")
                con.execute(f"CREATE VIEW {name} AS SELECT * FROM _empty_{name}")

        datasets = _discover_datasets(root)
        rev_selects = []
        val_selects = []
        for ds in datasets:
            rp = (root / ds / "reviews.parquet").resolve()
            rev_selects.append(
                f"SELECT {_sql_quote(ds)} AS dataset_id, review_id, user_id, item_id, rating, "
                f"timestamp, year, word_count, is_blank FROM read_parquet({_sql_quote(str(rp))})"
            )
            val_dir = root / ds / "values"
            if val_dir.is_dir() and any(val_dir.glob("feature=*/variant=*/run=*.parquet")):
                glob_pat = str((val_dir / "feature=*/variant=*/run=*.parquet").resolve())
                val_selects.append(
                    f"SELECT {_sql_quote(ds)} AS dataset_id, feature, variant, "
                    f"regexp_extract(filename, 'run=([^/]+)\\.parquet$', 1) AS run, "
                    f"review_id, start, \"end\", input_tokens, probs, top_label, top_prob, p_unknown "
                    f"FROM read_parquet({_sql_quote(glob_pat)}, hive_partitioning=true, filename=true)"
                )

        if rev_selects:
            con.execute(f"CREATE VIEW v_reviews AS {' UNION ALL '.join(rev_selects)}")
        else:
            con.execute(
                "CREATE TABLE _empty_reviews (dataset_id VARCHAR, review_id VARCHAR, user_id VARCHAR, "
                "item_id VARCHAR, rating FLOAT, timestamp BIGINT, year SMALLINT, word_count INTEGER, is_blank BOOLEAN)"
            )
            con.execute("CREATE VIEW v_reviews AS SELECT * FROM _empty_reviews")

        if val_selects:
            con.execute(f"CREATE VIEW v_values AS {' UNION ALL '.join(val_selects)}")
        else:
            con.execute(
                "CREATE TABLE _empty_values (dataset_id VARCHAR, feature VARCHAR, variant VARCHAR, "
                "run VARCHAR, review_id VARCHAR, start INTEGER, \"end\" INTEGER, input_tokens INTEGER, "
                "probs MAP(VARCHAR, FLOAT), top_label VARCHAR, top_prob FLOAT, p_unknown FLOAT)"
            )
            con.execute("CREATE VIEW v_values AS SELECT * FROM _empty_values")

        con.execute(
            """
            CREATE VIEW v_review_values AS
            SELECT
                dataset_id,
                feature,
                variant,
                review_id,
                CAST(COUNT(*) AS INTEGER) AS n_windows,
                arg_max(top_label, GREATEST("end" - start, 1)) AS top_label,
                arg_max(top_prob, GREATEST("end" - start, 1)) AS top_prob,
                CAST(
                    SUM(p_unknown * GREATEST("end" - start, 1))
                    / NULLIF(SUM(CASE WHEN p_unknown IS NOT NULL THEN GREATEST("end" - start, 1) ELSE 0 END), 0)
                    AS FLOAT
                ) AS p_unknown,
                CAST(SUM(input_tokens) AS BIGINT) AS input_tokens
            FROM v_values
            GROUP BY dataset_id, feature, variant, review_id
            """
        )

        con.execute(
            """
            CREATE VIEW v_coverage AS
            SELECT
                v.dataset_id,
                v.feature,
                v.variant,
                r.year,
                COUNT(DISTINCT v.review_id) AS done_reviews
            FROM v_values v
            JOIN v_reviews r
              ON r.dataset_id = v.dataset_id AND r.review_id = v.review_id
            GROUP BY v.dataset_id, v.feature, v.variant, r.year
            """
        )
    finally:
        con.close()
    os.replace(tmp_path, db_path)
    return db_path


def _connect_catalog(root: Path):
    import duckdb

    db_path = root / "catalog.duckdb"
    if not db_path.exists():
        rebuild_catalog(root)
    return duckdb.connect(str(db_path), read_only=True)


def resolve_dataset(root: Path, query: str) -> str:
    datasets = _discover_datasets(root)
    if not datasets:
        raise FileNotFoundError(f"No datasets registered in {root}")
    if query in datasets:
        return query
    q = query.lower()
    matches = [ds for ds in datasets if q in ds.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise ValueError(f"Unknown dataset {query!r}. Available: {', '.join(datasets)}")
    raise ValueError(f"Ambiguous dataset {query!r}. Matches: {', '.join(matches)}")


def _format_table(headers: list[str], rows: list[list[str]], align_right: set[int] | None = None) -> str:
    align_right = align_right or set()
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    fmt_cells = []
    for i, h in enumerate(headers):
        fmt_cells.append(h.rjust(widths[i]) if i in align_right else h.ljust(widths[i]))
    header_line = "  ".join(fmt_cells)
    sep = "─" * len(header_line)
    lines = [header_line, sep]
    for row in rows:
        cells = [
            cell.rjust(widths[i]) if i in align_right else cell.ljust(widths[i])
            for i, cell in enumerate(row)
        ]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def format_list(
    root: Path = DEFAULT_STORE_ROOT,
    *,
    dataset: str | None = None,
    feature: str | None = None,
    pack: str | None = None,
) -> str:
    con = _connect_catalog(root)
    try:
        where = ["1=1"]
        params: list[Any] = []
        if dataset:
            ds_id = resolve_dataset(root, dataset)
            where.append(
                "EXISTS (SELECT 1 FROM runs ru WHERE ru.recipe_id = v.recipe_id AND ru.dataset_id = ?)"
            )
            params.append(ds_id)
        if feature:
            where.append("v.feature_id LIKE ?")
            params.append(f"%{feature}%")
        if pack:
            where.append("rc.pack_name = ?")
            params.append(pack)
        sql = f"""
            SELECT
                v.feature_id,
                f.role,
                v.variant_id,
                rc.pack_name,
                rc.model_name,
                v.prompt_sha256,
                COUNT(DISTINCT ru.run_id) AS n_runs
            FROM variants v
            JOIN features f ON f.feature_id = v.feature_id
            JOIN recipes rc ON rc.recipe_id = v.recipe_id
            LEFT JOIN runs ru ON ru.recipe_id = v.recipe_id
            WHERE {' AND '.join(where)}
            GROUP BY v.feature_id, f.role, v.variant_id, rc.pack_name, rc.model_name, v.prompt_sha256
            ORDER BY rc.pack_name, v.feature_id, v.variant_id
        """
        data = con.execute(sql, params).fetchall()
    finally:
        con.close()

    if not data:
        return "No feature variants found."
    rows = [
        [fid, role, vid[:8], pname, mname, psha[:8], str(n_runs)]
        for fid, role, vid, pname, mname, psha, n_runs in data
    ]
    return _format_table(
        ["Feature", "Role", "Variant", "Pack", "Model", "Prompt", "Runs"],
        rows,
        align_right={6},
    )


def _period_filter(before: int | None, after: int | None) -> tuple[str, list[Any], str]:
    clauses = []
    params: list[Any] = []
    label_parts = []
    if after is not None:
        clauses.append("year >= ?")
        params.append(after)
        label_parts.append(f">= {after}")
    if before is not None:
        clauses.append("year < ?")
        params.append(before)
        label_parts.append(f"< {before}")
    if not clauses:
        return "TRUE", [], "all"
    return " AND ".join(clauses), params, " and ".join(label_parts)


def format_status(
    root: Path = DEFAULT_STORE_ROOT,
    *,
    dataset: str,
    before: int | None = None,
    after: int | None = None,
    review_id: str | None = None,
) -> str:
    ds_id = resolve_dataset(root, dataset)
    con = _connect_catalog(root)
    try:
        ds_row = con.execute(
            "SELECT dataset_id, description FROM datasets WHERE dataset_id = ?", [ds_id]
        ).fetchone()
        ds_label = ds_row[1] if ds_row and ds_row[1] else ds_id

        if review_id is not None:
            rev = con.execute(
                "SELECT review_id, user_id, item_id, rating, year, word_count, is_blank "
                "FROM v_reviews WHERE dataset_id = ? AND review_id = ?",
                [ds_id, str(review_id)],
            ).fetchone()
            if rev is None:
                return f"Review {review_id!r} not found in dataset {ds_id}."
            rid, uid, iid, rating, year, words, is_blank = rev
            vals = con.execute(
                """
                SELECT rv.feature, rv.variant, rc.pack_name, rv.top_label,
                       rv.top_prob, rv.p_unknown, rv.n_windows
                FROM v_review_values rv
                JOIN variants v ON v.variant_id = rv.variant
                JOIN recipes rc ON rc.recipe_id = v.recipe_id
                WHERE rv.dataset_id = ? AND rv.review_id = ?
                ORDER BY rc.pack_name, rv.feature, rv.variant
                """,
                [ds_id, str(review_id)],
            ).fetchall()
            lines = [
                f"Dataset: {ds_label} ({ds_id})",
                f"Review:  {rid}  user={uid}  item={iid}  rating={rating:.1f}  year={year}  words={words}  blank={is_blank}",
                "",
            ]
            if not vals:
                lines.append("No extracted features for this review.")
                return "\n".join(lines)
            rows = [
                [
                    feat,
                    vid[:8],
                    pname,
                    top_l,
                    f"{top_p:.3f}",
                    "-" if p_unk is None else f"{p_unk:.3f}",
                    str(nw),
                ]
                for feat, vid, pname, top_l, top_p, p_unk, nw in vals
            ]
            lines.append(
                _format_table(
                    ["Feature", "Variant", "Pack", "Top Label", "Top Prob", "p_unknown", "Windows"],
                    rows,
                    align_right={4, 5, 6},
                )
            )
            return "\n".join(lines)

        period_sql, period_params, period_label = _period_filter(before, after)
        total, eligible, blanks = con.execute(
            f"""
            SELECT
                COUNT(*),
                SUM(CASE WHEN NOT is_blank THEN 1 ELSE 0 END),
                SUM(CASE WHEN is_blank THEN 1 ELSE 0 END)
            FROM v_reviews
            WHERE dataset_id = ? AND ({period_sql})
            """,
            [ds_id, *period_params],
        ).fetchone()
        total = int(total or 0)
        eligible = int(eligible or 0)
        blanks = int(blanks or 0)

        cov_rows = con.execute(
            f"""
            SELECT
                v.feature_id,
                v.variant_id,
                rc.pack_name,
                COALESCE(SUM(CASE WHEN {period_sql.replace('year', 'c.year')} THEN c.done_reviews ELSE 0 END), 0) AS done
            FROM variants v
            JOIN recipes rc ON rc.recipe_id = v.recipe_id
            LEFT JOIN v_coverage c
              ON c.variant = v.variant_id AND c.dataset_id = ?
            GROUP BY v.feature_id, v.variant_id, rc.pack_name
            ORDER BY v.feature_id, rc.pack_name, v.variant_id
            """,
            [*period_params, ds_id],
        ).fetchall()
    finally:
        con.close()

    lines = [
        f"Dataset:  {ds_label} ({ds_id})",
        f"Period:   {period_label}",
        "",
        f"Reviews:  {total:>10,}",
        f"Eligible: {eligible:>10,}",
        f"Blank:    {blanks:>10,}",
        "",
    ]
    if not cov_rows:
        lines.append("No extracted variants registered.")
        return "\n".join(lines)
    rows = []
    for fid, vid, pname, done in cov_rows:
        done_i = int(done or 0)
        missing = max(eligible - done_i, 0)
        pct = (100.0 * done_i / eligible) if eligible else 0.0
        rows.append([fid, vid[:8], pname, f"{done_i:,}", f"{missing:,}", f"{pct:.1f}%"])
    lines.append(
        _format_table(
            ["Feature", "Variant", "Pack", "Done", "Missing", "Coverage"],
            rows,
            align_right={3, 4, 5},
        )
    )
    return "\n".join(lines)


def format_dry_run(
    root: Path = DEFAULT_STORE_ROOT,
    *,
    dataset: str,
    before: int | None = None,
    after: int | None = None,
    variant_id: str | None = None,
    pack: str | None = None,
    feature: str | None = None,
    shard_size: int = 48,
    max_words: int = DEFAULT_MAX_WORDS,
) -> str:
    ds_id = resolve_dataset(root, dataset)
    period_sql, period_params, period_label = _period_filter(before, after)
    con = _connect_catalog(root)
    try:
        eligible = int(
            con.execute(
                f"SELECT COUNT(*) FROM v_reviews WHERE dataset_id = ? AND NOT is_blank AND ({period_sql})",
                [ds_id, *period_params],
            ).fetchone()[0]
            or 0
        )
        matched_vid: str | None = None
        if variant_id:
            row = con.execute(
                "SELECT variant_id FROM variants WHERE variant_id LIKE ?",
                [f"{variant_id}%"],
            ).fetchone()
            matched_vid = row[0] if row else None
        elif pack and feature:
            row = con.execute(
                """
                SELECT v.variant_id FROM variants v
                JOIN recipes rc ON rc.recipe_id = v.recipe_id
                WHERE rc.pack_name = ? AND v.feature_id = ?
                """,
                [pack, feature],
            ).fetchone()
            matched_vid = row[0] if row else None
        elif pack:
            row = con.execute(
                """
                SELECT v.variant_id FROM variants v
                JOIN recipes rc ON rc.recipe_id = v.recipe_id
                WHERE rc.pack_name = ?
                ORDER BY v.feature_id
                LIMIT 1
                """,
                [pack],
            ).fetchone()
            matched_vid = row[0] if row else None
        elif feature:
            row = con.execute(
                "SELECT variant_id FROM variants WHERE feature_id = ? ORDER BY variant_id LIMIT 1",
                [feature],
            ).fetchone()
            matched_vid = row[0] if row else None

        if matched_vid is None:
            already_done = 0
            est_windows = int(
                con.execute(
                    f"""
                    SELECT COALESCE(SUM(CEIL(GREATEST(word_count, 1) / {float(max_words)})), 0)
                    FROM v_reviews
                    WHERE dataset_id = ? AND NOT is_blank AND ({period_sql})
                    """,
                    [ds_id, *period_params],
                ).fetchone()[0]
                or 0
            )
            label = variant_id or pack or feature or "(new variant)"
        else:
            already_done = int(
                con.execute(
                    f"""
                    SELECT COUNT(DISTINCT v.review_id)
                    FROM v_values v
                    JOIN v_reviews r
                      ON r.dataset_id = v.dataset_id AND r.review_id = v.review_id
                    WHERE v.dataset_id = ? AND v.variant = ? AND NOT r.is_blank AND ({period_sql.replace('year', 'r.year')})
                    """,
                    [ds_id, matched_vid, *period_params],
                ).fetchone()[0]
                or 0
            )
            est_windows = int(
                con.execute(
                    f"""
                    SELECT COALESCE(SUM(CEIL(GREATEST(r.word_count, 1) / {float(max_words)})), 0)
                    FROM v_reviews r
                    WHERE r.dataset_id = ? AND NOT r.is_blank AND ({period_sql.replace('year', 'r.year')})
                      AND NOT EXISTS (
                        SELECT 1 FROM v_values v
                        WHERE v.dataset_id = r.dataset_id AND v.variant = ? AND v.review_id = r.review_id
                      )
                    """,
                    [ds_id, *period_params, matched_vid],
                ).fetchone()[0]
                or 0
            )
            label = f"{matched_vid[:8]} (matched)"
    finally:
        con.close()

    missing = max(eligible - already_done, 0)
    est_shards = math.ceil(missing / shard_size) if missing else 0
    return "\n".join(
        [
            f"Dataset:           {ds_id}",
            f"Period:            {period_label}",
            f"Target:            {label}",
            f"Eligible reviews:  {eligible:>10,}",
            f"Already done:      {already_done:>10,}",
            f"Missing reviews:   {missing:>10,}",
            f"Estimated windows: {est_windows:>10,}  (max_words={max_words})",
            f"Estimated shards:  {est_shards:>10,}  (shard_size={shard_size})",
        ]
    )


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_STORE_ROOT)
    sub = parser.add_subparsers(dest="action", required=True)

    p_init = sub.add_parser("init-dataset")
    p_init.add_argument("--dataset", required=True)
    p_init.add_argument("--raw", type=Path, required=True)
    p_init.add_argument("--description", default="")
    p_init.add_argument("--skip-raw-sha", action="store_true")

    p_ing = sub.add_parser("ingest")
    p_ing.add_argument("--dataset", required=True)
    p_ing.add_argument("--run-id", required=True)
    p_ing.add_argument("--out-dir", type=Path, required=True)
    p_ing.add_argument("--features-json", type=Path, required=True)
    p_ing.add_argument("--state-file", type=Path, required=True)
    p_ing.add_argument("--model-metadata", type=Path)
    p_ing.add_argument("--model-weights-sha256")
    p_ing.add_argument("--runtime-version")
    p_ing.add_argument("--model-name")
    p_ing.add_argument("--pack-name")
    p_ing.add_argument("--shard-suffix", default="-movies")
    p_ing.add_argument("--backend", default=DEFAULT_BACKEND)
    p_ing.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    p_ing.add_argument("--notes", default="")

    sub.add_parser("rebuild-catalog")

    p_list = sub.add_parser("list")
    p_list.add_argument("--dataset")
    p_list.add_argument("--feature")
    p_list.add_argument("--pack")

    p_status = sub.add_parser("status")
    p_status.add_argument("--dataset", required=True)
    p_status.add_argument("--before", type=int)
    p_status.add_argument("--after", type=int)
    p_status.add_argument("--review", dest="review_id")

    p_dry = sub.add_parser("dry-run")
    p_dry.add_argument("--dataset", required=True)
    p_dry.add_argument("--before", type=int)
    p_dry.add_argument("--after", type=int)
    p_dry.add_argument("--variant-id")
    p_dry.add_argument("--pack")
    p_dry.add_argument("--feature")
    p_dry.add_argument("--shard-size", type=int, default=48)
    p_dry.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_cli_parser().parse_args(argv)
    if args.action == "init-dataset":
        print(
            json.dumps(
                init_dataset(
                    root=args.root,
                    dataset_id=args.dataset,
                    raw_path=args.raw,
                    description=args.description,
                    skip_raw_sha=args.skip_raw_sha,
                ),
                indent=2,
            )
        )
    elif args.action == "ingest":
        print(
            json.dumps(
                ingest_run(
                    root=args.root,
                    dataset_id=args.dataset,
                    run_id=args.run_id,
                    out_dir=args.out_dir,
                    features_json=args.features_json,
                    state_file=args.state_file,
                    model_metadata=args.model_metadata,
                    model_weights_sha256=args.model_weights_sha256,
                    runtime_version=args.runtime_version,
                    model_name=args.model_name,
                    pack_name=args.pack_name,
                    shard_suffix=args.shard_suffix,
                    backend=args.backend,
                    max_words=args.max_words,
                    notes=args.notes,
                ),
                indent=2,
            )
        )
    elif args.action == "rebuild-catalog":
        print(rebuild_catalog(args.root))
    elif args.action == "list":
        print(
            format_list(
                args.root,
                dataset=args.dataset,
                feature=args.feature,
                pack=args.pack,
            )
        )
    elif args.action == "status":
        print(
            format_status(
                args.root,
                dataset=args.dataset,
                before=args.before,
                after=args.after,
                review_id=args.review_id,
            )
        )
    elif args.action == "dry-run":
        print(
            format_dry_run(
                args.root,
                dataset=args.dataset,
                before=args.before,
                after=args.after,
                variant_id=args.variant_id,
                pack=args.pack,
                feature=args.feature,
                shard_size=args.shard_size,
                max_words=args.max_words,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
