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
import random
import re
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
RECIPE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")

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
        ("recipe_name", pa.string()),
        ("description", pa.string()),
        ("backend", pa.string()),
        ("model_weights_sha256", pa.string()),
        ("runtime_version", pa.string()),
        ("model_name", pa.string()),
        ("decoding_json", pa.string()),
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
        ("variant_name", pa.string()),
        ("feature_id", pa.string()),
        ("recipe_id", pa.string()),
        ("prompt_sha256", pa.string()),
        ("prompt_version", pa.string()),
        ("prompt_type", pa.string()),
        ("prompt_instructions", pa.string()),
        ("criteria_json", pa.string()),
    ]
)

RUNS_SCHEMA = pa.schema(
    [
        ("run_id", pa.string()),
        ("dataset_id", pa.string()),
        ("recipe_id", pa.string()),
        ("content_sha256", pa.string()),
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
        ("char_count", pa.int32()),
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


def _has_overlap(intervals: list[tuple[int, int]], start: int, end: int) -> bool:
    return any(start < e and s < end for s, e in intervals)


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

    existing_datasets = {
        r["dataset_id"]: r for r in _load_registry_rows(root, "datasets")
    }
    raw_sha = "" if skip_raw_sha else _file_sha256(raw_path)
    if dataset_id in existing_datasets:
        old_sha = existing_datasets[dataset_id].get("raw_sha256", "")
        if old_sha and skip_raw_sha:
            raise ValueError(
                f"Dataset {dataset_id!r} already exists with raw_sha256={old_sha}; "
                "refusing to overwrite with --skip-raw-sha."
            )
        if old_sha and raw_sha and old_sha != raw_sha:
            raise ValueError(
                f"Dataset {dataset_id!r} changed (old raw_sha256={old_sha}, "
                f"new raw_sha256={raw_sha}). Use a new dataset_id."
            )

    ds_dir = root / dataset_id
    ds_dir.mkdir(parents=True, exist_ok=True)
    reviews_path = ds_dir / "reviews.parquet"
    tmp_path = reviews_path.with_name(f".{reviews_path.name}.tmp.{os.getpid()}")

    opener = gzip.open if raw_path.suffix == ".gz" else open
    buf: dict[str, list[Any]] = defaultdict(list)
    seen_rids: set[str] = set()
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
                rid = str(row.get("review_id", index))
                if rid in seen_rids:
                    raise ValueError(
                        f"Duplicate review_id {rid!r} in {raw_path}"
                    )
                seen_rids.add(rid)
                review_text = row.get("reviewText", "") or ""
                is_blank = not review_text.strip()
                if is_blank:
                    blanks += 1
                    word_count = 0
                    char_count = 0
                else:
                    summary = row.get("summary")
                    full_text = (
                        f"Title: {summary}\n\n{review_text}"
                        if summary is not None
                        else review_text
                    )
                    word_count = len(full_text.split())
                    char_count = len(full_text)
                ts = int(row.get("unixReviewTime", row.get("timestamp", 0)))
                year = datetime.fromtimestamp(ts, UTC).year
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
                buf["char_count"].append(char_count)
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
    recipe_name: str | None = None,
    recipe_description: str = "",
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
    reviews_path = root / dataset_id / "reviews.parquet"
    if not reviews_path.is_file():
        raise FileNotFoundError(
            f"{reviews_path} not found. Run init-dataset for {dataset_id!r} before ingesting."
        )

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
    if len(feature_defs) != len(expected_qids):
        seen_fids: set[str] = set()
        dups: list[str] = []
        for feat in feature_defs:
            fid = feat["id"]
            if fid in seen_fids:
                dups.append(fid)
            seen_fids.add(fid)
        raise ValueError(f"Duplicate feature_id(s) in {features_json}: {sorted(set(dups))}")
    expected_options: dict[str, set[str]] = {
        fid: set(_options_from_question(q)) for fid, q in questions.items()
    }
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
    ordered_fids = sorted(expected_qids)
    variant_ids = {
        fid: compute_variant_id(recipe_id=recipe_id, feature_id=fid)
        for fid in ordered_fids
    }

    existing_recipes = _load_registry_rows(root, "recipes")
    recipe_by_id = {r["recipe_id"]: r for r in existing_recipes}
    recipe_by_name = {r["recipe_name"]: r for r in existing_recipes}
    if recipe_name is not None:
        if not RECIPE_NAME_RE.fullmatch(recipe_name):
            raise ValueError(
                f"Invalid recipe_name {recipe_name!r}; expected lowercase slug matching {RECIPE_NAME_RE.pattern}"
            )
        if recipe_name in recipe_by_name and recipe_by_name[recipe_name]["recipe_id"] != recipe_id:
            other_id = recipe_by_name[recipe_name]["recipe_id"]
            raise ValueError(
                f"recipe_name {recipe_name!r} is already assigned to recipe {other_id[:12]} "
                f"(got {recipe_id[:12]}). Choose a unique recipe_name."
            )
        if recipe_id in recipe_by_id and recipe_by_id[recipe_id]["recipe_name"] != recipe_name:
            old_name = recipe_by_id[recipe_id]["recipe_name"]
            raise ValueError(
                f"recipe {recipe_id[:12]} is already named {old_name!r} (got {recipe_name!r}). "
                "recipe_name aliases are immutable."
            )
        resolved_recipe_name = recipe_name
    elif recipe_id in recipe_by_id:
        resolved_recipe_name = recipe_by_id[recipe_id]["recipe_name"]
    else:
        resolved_recipe_name = run_id
        if not RECIPE_NAME_RE.fullmatch(resolved_recipe_name):
            resolved_recipe_name = f"r-{recipe_id[:8]}"
        if resolved_recipe_name in recipe_by_name:
            resolved_recipe_name = f"{resolved_recipe_name}-{recipe_id[:6]}"
    resolved_recipe_desc = recipe_description or (
        recipe_by_id[recipe_id].get("description", "") if recipe_id in recipe_by_id else ""
    )

    existing_runs = {r["run_id"]: r for r in _load_registry_rows(root, "runs")}
    if run_id in existing_runs:
        prev = existing_runs[run_id]
        if prev["dataset_id"] != dataset_id or prev["recipe_id"] != recipe_id:
            raise ValueError(
                f"Run {run_id!r} already exists with dataset={prev['dataset_id']!r}, "
                f"recipe={prev['recipe_id'][:12]} (got dataset={dataset_id!r}, recipe={recipe_id[:12]})."
            )

    shard_names = sorted(
        name
        for name in os.listdir(out_dir)
        if (not shard_suffix or name.endswith(shard_suffix))
        and (out_dir / name / "answers.jsonl.gz").is_file()
    )
    if not shard_names:
        raise ValueError(f"No matching shards found in {out_dir} (suffix={shard_suffix!r})")

    # Load review metadata for strict membership, blank, and char-bound checks.
    rev_tbl = pq.read_table(reviews_path, columns=["review_id", "is_blank", "char_count"])
    review_meta: dict[str, tuple[bool, int]] = dict(
        zip(
            rev_tbl.column("review_id").to_pylist(),
            zip(
                rev_tbl.column("is_blank").to_pylist(),
                rev_tbl.column("char_count").to_pylist(),
                strict=True,
            ),
            strict=True,
        )
    )

    values_root = root / dataset_id / "values"
    target_paths: dict[str, Path] = {}
    tmp_paths: dict[str, Path] = {}
    writers: dict[str, pq.ParquetWriter] = {}
    buffers: dict[str, dict[str, list[Any]]] = {}
    for fid in ordered_fids:
        vid = variant_ids[fid]
        dest = values_root / f"feature={fid}" / f"variant={vid}" / f"run={run_id}.parquet"
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
        target_paths[fid] = dest
        tmp_paths[fid] = tmp
        writers[fid] = pq.ParquetWriter(tmp, VALUES_SCHEMA, compression="zstd")
        buffers[fid] = defaultdict(list)

    # Load intervals from committed sibling runs of the same (dataset_id, recipe_id).
    first_fid = ordered_fids[0]
    first_dir = target_paths[first_fid].parent
    sibling_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for sib_run_id, sib_row in existing_runs.items():
        if sib_run_id == run_id:
            continue
        if sib_row["dataset_id"] != dataset_id or sib_row["recipe_id"] != recipe_id:
            continue
        sib_path = first_dir / f"run={sib_run_id}.parquet"
        if not sib_path.is_file():
            continue
        tbl = pq.read_table(sib_path, columns=["review_id", "start", "end"])
        for rid, s, e in zip(
            tbl.column("review_id").to_pylist(),
            tbl.column("start").to_pylist(),
            tbl.column("end").to_pylist(),
            strict=True,
        ):
            sibling_intervals[rid].append((int(s), int(e)))

    seen_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    row_digests: list[bytes] = []
    unique_reviews: set[str] = set()
    rows_count = 0
    legacy_recipe_ids: set[str] = set()
    model_ids: set[str] = set()
    published_paths: list[Path] = []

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
                    if rid not in review_meta:
                        raise ValueError(
                            f"Unknown review_id {rid!r} in shard {shard_name} (not in {dataset_id}/reviews.parquet)"
                        )
                    is_blank, char_count = review_meta[rid]
                    if is_blank:
                        raise ValueError(
                            f"Refusing to ingest extracted values for blank review_id {rid!r} (shard {shard_name})"
                        )
                    start = int(row["start"])
                    end = int(row["end"])
                    if not (0 <= start < end <= char_count):
                        raise ValueError(
                            f"Invalid window span [{start}, {end}) for review_id {rid!r} "
                            f"(char_count={char_count}, shard={shard_name})"
                        )
                    in_tok = int(row.get("input_tokens", 0))
                    if in_tok < 0:
                        raise ValueError(
                            f"Negative input_tokens={in_tok} for review_id {rid!r} (shard {shard_name})"
                        )
                    if _has_overlap(seen_intervals[rid], start, end):
                        raise ValueError(
                            f"Overlapping window [{start}, {end}) for review_id {rid!r} inside run {run_id} (shard {shard_name})"
                        )
                    if _has_overlap(sibling_intervals[rid], start, end):
                        raise ValueError(
                            f"Window [{start}, {end}) for review_id {rid!r} in run {run_id} "
                            f"overlaps an existing run of variant {variant_ids[first_fid][:12]}"
                        )
                    seen_intervals[rid].append((start, end))
                    unique_reviews.add(rid)

                    answers = row["answers"]
                    if set(answers.keys()) != expected_qids:
                        raise ValueError(
                            f"Question mismatch in {shard_name} review {rid}: "
                            f"expected {ordered_fids}, got {sorted(answers.keys())}"
                        )
                    for fid in ordered_fids:
                        probs_raw = answers[fid]
                        if set(probs_raw.keys()) != expected_options[fid]:
                            raise ValueError(
                                f"Option mismatch in {shard_name} review {rid} feature {fid}: "
                                f"expected {sorted(expected_options[fid])}, got {sorted(probs_raw.keys())}"
                            )
                        probs_items: list[tuple[str, float]] = []
                        total_p = 0.0
                        top_label = ""
                        top_prob = -1.0
                        for opt, p in sorted(probs_raw.items()):
                            if isinstance(p, bool) or not isinstance(p, (int, float)):
                                raise TypeError(
                                    f"Non-numeric probability {p!r} in {shard_name} review {rid} feature {fid} option {opt}"
                                )
                            pf = float(p)
                            if not math.isfinite(pf) or not (0.0 <= pf <= 1.0):
                                raise ValueError(
                                    f"Probability {pf!r} out of [0, 1] in {shard_name} review {rid} feature {fid} option {opt}"
                                )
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
                    row_digests.append(
                        hashlib.sha256(
                            canonical_json([rid, start, end, in_tok, answers]).encode("utf-8")
                        ).digest()
                    )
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

        row_digests.sort()
        content_sha256 = hashlib.sha256(b"".join(row_digests)).hexdigest()

        if len(legacy_recipe_ids) > 1:
            raise ValueError(
                f"Mixed legacy_recipe_id values in run {run_id!r}: {sorted(legacy_recipe_ids)}"
            )

        for rid, new_spans in seen_intervals.items():
            _, char_count = review_meta[rid]
            spans = sorted(new_spans + sibling_intervals.get(rid, []))
            if spans[0][0] != 0 or spans[-1][1] != char_count or any(
                spans[i][1] != spans[i + 1][0] for i in range(len(spans) - 1)
            ):
                raise ValueError(
                    f"Incomplete or gapped window coverage for review_id {rid!r} "
                    f"(expected [0, {char_count}), got {spans})"
                )

        # Immutability check against an existing committed run_id.
        if run_id in existing_runs:
            prev = existing_runs[run_id]
            if prev.get("content_sha256") == content_sha256:
                for tmp in tmp_paths.values():
                    tmp.unlink(missing_ok=True)
                return {
                    "run_id": run_id,
                    "dataset_id": dataset_id,
                    "recipe_id": recipe_id,
                    "content_sha256": content_sha256,
                    "skipped": True,
                    "rows": rows_count,
                    "unique_reviews": len(unique_reviews),
                }
            raise ValueError(
                f"Run {run_id!r} already exists with different content_sha256 "
                f"({prev.get('content_sha256')} != {content_sha256}). Use a new run_id."
            )

        for fid in ordered_fids:
            os.replace(tmp_paths[fid], target_paths[fid])
            published_paths.append(target_paths[fid])
    except Exception:
        for w in writers.values():
            w.close()
        writers.clear()
        for tmp in tmp_paths.values():
            tmp.unlink(missing_ok=True)
        if run_id not in existing_runs:
            for pub in published_paths:
                pub.unlink(missing_ok=True)
        raise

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
                "variant_name": f"{fid}@{resolved_recipe_name}",
                "feature_id": fid,
                "recipe_id": recipe_id,
                "prompt_sha256": compute_prompt_sha256(q),
                "prompt_version": f"v{feat['version']}" if "version" in feat else "v1",
                "prompt_type": q["type"],
                "prompt_instructions": q["instructions"],
                "criteria_json": canonical_json(q["criteria"]),
            }
        )

    recipe_row = {
        "recipe_id": recipe_id,
        "recipe_name": resolved_recipe_name,
        "description": resolved_recipe_desc,
        "backend": backend,
        "model_weights_sha256": weights_sha,
        "runtime_version": runtime,
        "model_name": resolved_model_name,
        "decoding_json": canonical_json(decoding_obj),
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
        "content_sha256": content_sha256,
        "legacy_recipe_id": ",".join(sorted(legacy_recipe_ids)),
        "model_id": ",".join(sorted(model_ids)),
        "source_path": str(out_dir),
        "shards_count": len(shard_names),
        "rows_count": rows_count,
        "unique_reviews": len(unique_reviews),
        "ingested_at": _now_iso(),
        "notes": notes,
    }

    # Commit order: metadata first, runs.parquet LAST (commit marker).
    _upsert_registry(reg_dir / "features.parquet", FEATURES_SCHEMA, "feature_id", feature_rows)
    _upsert_registry(reg_dir / "recipes.parquet", RECIPES_SCHEMA, "recipe_id", [recipe_row])
    _upsert_registry(reg_dir / "variants.parquet", VARIANTS_SCHEMA, "variant_id", variant_rows)
    _upsert_registry(reg_dir / "runs.parquet", RUNS_SCHEMA, "run_id", [run_row])

    catalog_built = _maybe_rebuild_catalog(root)
    return {
        "run_id": run_id,
        "dataset_id": dataset_id,
        "recipe_id": recipe_id,
        "recipe_name": resolved_recipe_name,
        "content_sha256": content_sha256,
        "legacy_recipe_id": run_row["legacy_recipe_id"],
        "features": len(ordered_fids),
        "shards": len(shard_names),
        "rows": rows_count,
        "unique_reviews": len(unique_reviews),
        "skipped": False,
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
            "recipes": "recipe_id VARCHAR, recipe_name VARCHAR, description VARCHAR, backend VARCHAR, model_weights_sha256 VARCHAR, runtime_version VARCHAR, model_name VARCHAR, decoding_json VARCHAR, pack_size INTEGER, pack_features_json VARCHAR, state_prefix VARCHAR, state_wrapper VARCHAR, segmentation_json VARCHAR, created_at VARCHAR",
            "variants": "variant_id VARCHAR, variant_name VARCHAR, feature_id VARCHAR, recipe_id VARCHAR, prompt_sha256 VARCHAR, prompt_version VARCHAR, prompt_type VARCHAR, prompt_instructions VARCHAR, criteria_json VARCHAR",
            "runs": "run_id VARCHAR, dataset_id VARCHAR, recipe_id VARCHAR, content_sha256 VARCHAR, legacy_recipe_id VARCHAR, model_id VARCHAR, source_path VARCHAR, shards_count BIGINT, rows_count BIGINT, unique_reviews BIGINT, ingested_at VARCHAR, notes VARCHAR",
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
                f"timestamp, year, word_count, char_count, is_blank FROM read_parquet({_sql_quote(str(rp))})"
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
                "item_id VARCHAR, rating FLOAT, timestamp BIGINT, year SMALLINT, word_count INTEGER, "
                "char_count INTEGER, is_blank BOOLEAN)"
            )
            con.execute("CREATE VIEW v_reviews AS SELECT * FROM _empty_reviews")

        if val_selects:
            con.execute(
                f"""
                CREATE VIEW v_values AS
                SELECT raw.*
                FROM ({' UNION ALL '.join(val_selects)}) raw
                INNER JOIN runs ru
                  ON ru.dataset_id = raw.dataset_id
                 AND ru.run_id = raw.run
                INNER JOIN variants va
                  ON va.variant_id = raw.variant
                 AND va.recipe_id = ru.recipe_id
                """
            )
        else:
            con.execute(
                "CREATE TABLE _empty_values (dataset_id VARCHAR, feature VARCHAR, variant VARCHAR, "
                "run VARCHAR, review_id VARCHAR, start INTEGER, \"end\" INTEGER, input_tokens INTEGER, "
                "probs MAP(VARCHAR, FLOAT), top_label VARCHAR, top_prob FLOAT, p_unknown FLOAT)"
            )
            con.execute("CREATE VIEW v_values AS SELECT * FROM _empty_values")

        # Auxiliary EDA view: all summary columns come from the single longest window
        # (tie-broken by earliest start) so top_prob and p_unknown remain consistent.
        con.execute(
            """
            CREATE VIEW v_review_values AS
            WITH ranked AS (
                SELECT
                    dataset_id,
                    feature,
                    variant,
                    review_id,
                    top_label,
                    top_prob,
                    p_unknown,
                    COUNT(*) OVER (PARTITION BY dataset_id, feature, variant, review_id) AS n_windows,
                    SUM(input_tokens) OVER (PARTITION BY dataset_id, feature, variant, review_id) AS input_tokens,
                    ROW_NUMBER() OVER (
                        PARTITION BY dataset_id, feature, variant, review_id
                        ORDER BY GREATEST("end" - start, 1) DESC, start ASC
                    ) AS rn
                FROM v_values
            )
            SELECT
                dataset_id,
                feature,
                variant,
                review_id,
                CAST(n_windows AS INTEGER) AS n_windows,
                top_label,
                top_prob,
                p_unknown,
                CAST(input_tokens AS BIGINT) AS input_tokens
            FROM ranked
            WHERE rn = 1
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
    recipe: str | None = None,
) -> str:
    con = _connect_catalog(root)
    try:
        where = ["1=1"]
        params: list[Any] = []
        run_join = "LEFT JOIN runs ru ON ru.recipe_id = v.recipe_id"
        if dataset:
            ds_id = resolve_dataset(root, dataset)
            run_join = "INNER JOIN runs ru ON ru.recipe_id = v.recipe_id AND ru.dataset_id = ?"
            params.append(ds_id)
        if feature:
            where.append("v.feature_id LIKE ?")
            params.append(f"%{feature}%")
        if recipe:
            where.append("rc.recipe_name = ?")
            params.append(recipe)
        sql = f"""
            SELECT
                v.variant_name,
                f.role,
                v.variant_id,
                rc.model_name,
                v.prompt_sha256,
                COUNT(DISTINCT ru.run_id) AS n_runs
            FROM variants v
            JOIN features f ON f.feature_id = v.feature_id
            JOIN recipes rc ON rc.recipe_id = v.recipe_id
            {run_join}
            WHERE {' AND '.join(where)}
            GROUP BY v.variant_name, f.role, v.variant_id, rc.model_name, v.prompt_sha256
            ORDER BY v.variant_name, v.variant_id
        """
        data = con.execute(sql, params).fetchall()
    finally:
        con.close()

    if not data:
        return "No feature variants found."
    rows = [
        [vname, role, vid[:8], mname, psha[:8], str(n_runs)]
        for vname, role, vid, mname, psha, n_runs in data
    ]
    return _format_table(
        ["Variant Name", "Role", "Variant", "Model", "Prompt", "Runs"],
        rows,
        align_right={5},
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
                SELECT v.variant_name, rv.variant, rv.top_label,
                       rv.top_prob, rv.p_unknown, rv.n_windows
                FROM v_review_values rv
                JOIN variants v ON v.variant_id = rv.variant
                WHERE rv.dataset_id = ? AND rv.review_id = ?
                ORDER BY v.variant_name, rv.variant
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
                    vname,
                    vid[:8],
                    top_l,
                    f"{top_p:.3f}",
                    "-" if p_unk is None else f"{p_unk:.3f}",
                    str(nw),
                ]
                for vname, vid, top_l, top_p, p_unk, nw in vals
            ]
            lines.append(
                _format_table(
                    ["Variant Name", "Variant", "Top Label", "Top Prob", "p_unknown", "Windows"],
                    rows,
                    align_right={3, 4, 5},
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
                v.variant_name,
                v.variant_id,
                COALESCE(SUM(CASE WHEN {period_sql.replace('year', 'c.year')} THEN c.done_reviews ELSE 0 END), 0) AS done
            FROM variants v
            LEFT JOIN v_coverage c
              ON c.variant = v.variant_id AND c.dataset_id = ?
            GROUP BY v.variant_name, v.variant_id
            ORDER BY v.variant_name, v.variant_id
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
    for vname, vid, done in cov_rows:
        done_i = int(done or 0)
        missing = max(eligible - done_i, 0)
        pct = (100.0 * done_i / eligible) if eligible else 0.0
        rows.append([vname, vid[:8], f"{done_i:,}", f"{missing:,}", f"{pct:.1f}%"])
    lines.append(
        _format_table(
            ["Variant Name", "Variant", "Done", "Missing", "Coverage"],
            rows,
            align_right={2, 3, 4},
        )
    )
    return "\n".join(lines)


def format_dry_run(
    root: Path = DEFAULT_STORE_ROOT,
    *,
    dataset: str,
    before: int | None = None,
    after: int | None = None,
    variant: str | None = None,
    recipe: str | None = None,
    feature: str | None = None,
    new: bool = False,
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
        target_vids: list[str] | None = None
        if new:
            label = f"{variant or recipe or feature or 'custom'} (new)"
        elif variant:
            rows = con.execute(
                "SELECT variant_id, variant_name FROM variants "
                "WHERE variant_name = ? OR variant_id LIKE ? ORDER BY variant_id",
                [variant, f"{variant}%"],
            ).fetchall()
            if not rows:
                raise ValueError(
                    f"Unknown variant {variant!r}. Pass --new to estimate full extraction for a new variant."
                )
            if len(rows) > 1:
                opts = ", ".join(r[1] for r in rows[:10])
                raise ValueError(
                    f"Ambiguous variant {variant!r}. Matches: {opts}"
                )
            target_vids = [rows[0][0]]
            label = f"{rows[0][1]} ({target_vids[0][:8]})"
        elif recipe and feature:
            rows = con.execute(
                """
                SELECT v.variant_id, v.variant_name FROM variants v
                JOIN recipes rc ON rc.recipe_id = v.recipe_id
                WHERE rc.recipe_name = ? AND v.feature_id = ?
                ORDER BY v.variant_id
                """,
                [recipe, feature],
            ).fetchall()
            if not rows:
                raise ValueError(
                    f"No variant found for recipe={recipe!r}, feature={feature!r}. Pass --new for a new variant."
                )
            if len(rows) > 1:
                opts = ", ".join(r[1] for r in rows[:10])
                raise ValueError(
                    f"Ambiguous recipe={recipe!r}, feature={feature!r}. Matches: {opts}"
                )
            target_vids = [rows[0][0]]
            label = f"{rows[0][1]} ({target_vids[0][:8]})"
        elif recipe:
            recipes = con.execute(
                """
                SELECT DISTINCT rc.recipe_id
                FROM recipes rc
                JOIN variants v ON v.recipe_id = rc.recipe_id
                WHERE rc.recipe_name = ?
                ORDER BY rc.recipe_id
                """,
                [recipe],
            ).fetchall()
            if not recipes:
                raise ValueError(
                    f"Unknown recipe {recipe!r}. Pass --new to estimate full extraction for a new recipe."
                )
            rec_id = recipes[0][0]
            target_vids = [
                r[0]
                for r in con.execute(
                    "SELECT variant_id FROM variants WHERE recipe_id = ? ORDER BY variant_id",
                    [rec_id],
                ).fetchall()
            ]
            label = f"{recipe} (recipe {rec_id[:8]}, {len(target_vids)} features)"
        elif feature:
            rows = con.execute(
                "SELECT variant_id, variant_name FROM variants WHERE feature_id = ? ORDER BY variant_id",
                [feature],
            ).fetchall()
            if not rows:
                raise ValueError(
                    f"Unknown feature {feature!r}. Pass --new to estimate full extraction for a new feature."
                )
            if len(rows) > 1:
                opts = ", ".join(r[1] for r in rows[:10])
                raise ValueError(
                    f"Ambiguous feature {feature!r} has {len(rows)} variants ({opts}). "
                    "Specify --variant or --recipe."
                )
            target_vids = [rows[0][0]]
            label = f"{rows[0][1]} ({target_vids[0][:8]})"
        else:
            raise ValueError(
                "Specify --variant, --recipe, or --feature (or pass --new)."
            )

        if target_vids is None:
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
        else:
            placeholders = ", ".join("?" for _ in target_vids)
            n_target = len(target_vids)
            done_cte = (
                f"SELECT v.review_id FROM v_values v "
                f"WHERE v.dataset_id = ? AND v.variant IN ({placeholders}) "
                f"GROUP BY v.review_id HAVING COUNT(DISTINCT v.variant) = ?"
            )
            already_done = int(
                con.execute(
                    f"""
                    WITH done AS ({done_cte})
                    SELECT COUNT(*)
                    FROM v_reviews r
                    JOIN done d ON d.review_id = r.review_id
                    WHERE r.dataset_id = ? AND NOT r.is_blank AND ({period_sql.replace('year', 'r.year')})
                    """,
                    [ds_id, *target_vids, n_target, ds_id, *period_params],
                ).fetchone()[0]
                or 0
            )
            est_windows = int(
                con.execute(
                    f"""
                    WITH done AS ({done_cte})
                    SELECT COALESCE(SUM(CEIL(GREATEST(r.word_count, 1) / {float(max_words)})), 0)
                    FROM v_reviews r
                    LEFT JOIN done d ON d.review_id = r.review_id
                    WHERE r.dataset_id = ? AND NOT r.is_blank AND ({period_sql.replace('year', 'r.year')})
                      AND d.review_id IS NULL
                    """,
                    [ds_id, *target_vids, n_target, ds_id, *period_params],
                ).fetchone()[0]
                or 0
            )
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


def _read_raw_review_text(raw_path: Path, review_id: str) -> tuple[str | None, str | None]:
    if not raw_path.is_file():
        return None, None
    opener = gzip.open if raw_path.suffix == ".gz" else open
    target_idx = int(review_id) if review_id.isdigit() else None
    with opener(raw_path, "rt", encoding="utf-8") as fh:
        if target_idx is not None:
            for idx, line in enumerate(fh):
                if idx == target_idx:
                    if not line.strip():
                        break
                    row = json.loads(line)
                    if "review_id" not in row or str(row["review_id"]) == review_id:
                        return row.get("summary"), str(row.get("reviewText", "") or "")
                    break
        fh.seek(0)
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("review_id", "")) == review_id:
                return row.get("summary"), str(row.get("reviewText", "") or "")
    return None, None


def format_random(
    root: Path = DEFAULT_STORE_ROOT,
    *,
    dataset: str | None = None,
    name: str | None = None,
    recipe: str | None = None,
    before: int | None = None,
    after: int | None = None,
    known: bool = False,
    seed: int | None = None,
) -> str:
    if dataset is not None:
        ds_id = resolve_dataset(root, dataset)
    else:
        datasets = _discover_datasets(root)
        if not datasets:
            raise FileNotFoundError(f"No datasets registered in {root}")
        if len(datasets) > 1:
            raise ValueError(
                f"Multiple datasets found ({', '.join(datasets)}). Pass --dataset."
            )
        ds_id = datasets[0]

    rng = random.Random(seed)
    con = _connect_catalog(root)
    try:
        ds_row = con.execute(
            "SELECT raw_path, description FROM datasets WHERE dataset_id = ?", [ds_id]
        ).fetchone()
        raw_path = Path(ds_row[0]) if ds_row and ds_row[0] else None
        ds_label = ds_row[1] if ds_row and ds_row[1] else ds_id

        v_clauses = ["c.dataset_id = ?"]
        v_params: list[Any] = [ds_id]
        if recipe is not None:
            v_clauses.append("rc.recipe_name = ?")
            v_params.append(recipe)
        if name is not None:
            if "@" in name:
                v_clauses.append("v.variant_name = ?")
            else:
                v_clauses.append("v.feature_id = ?")
            v_params.append(name)

        matched_variants = con.execute(
            f"""
            SELECT DISTINCT v.variant_id, v.variant_name
            FROM variants v
            JOIN recipes rc ON rc.recipe_id = v.recipe_id
            JOIN v_coverage c ON c.variant = v.variant_id AND c.dataset_id = ?
            WHERE {' AND '.join(v_clauses)}
            ORDER BY v.variant_name, v.variant_id
            """,
            [ds_id, *v_params],
        ).fetchall()
        if not matched_variants:
            target = name or recipe or "any feature"
            raise ValueError(f"No extracted variants matching {target!r} in dataset {ds_id}.")

        vids = [r[0] for r in matched_variants]
        placeholders = ", ".join("?" for _ in vids)
        period_sql, period_params, _period_label = _period_filter(before, after)
        where = (
            f"rv.dataset_id = ? AND rv.variant IN ({placeholders}) "
            f"AND ({period_sql.replace('year', 'r.year')})"
        )
        params: list[Any] = [ds_id, *vids, *period_params]
        if known:
            where += " AND rv.top_label != 'unknown'"

        count = int(
            con.execute(
                f"""
                SELECT COUNT(DISTINCT rv.review_id)
                FROM v_review_values rv
                JOIN v_reviews r ON r.dataset_id = rv.dataset_id AND r.review_id = rv.review_id
                WHERE {where}
                """,
                params,
            ).fetchone()[0]
            or 0
        )
        if count == 0:
            raise ValueError(f"No matching reviews found in {ds_id}.")
        offset = rng.randrange(count)
        rev = con.execute(
            f"""
            SELECT DISTINCT rv.review_id, r.user_id, r.item_id, r.rating, r.year, r.word_count
            FROM v_review_values rv
            JOIN v_reviews r ON r.dataset_id = rv.dataset_id AND r.review_id = rv.review_id
            WHERE {where}
            ORDER BY rv.review_id
            LIMIT 1 OFFSET ?
            """,
            [*params, offset],
        ).fetchone()
        rid, uid, iid, rating, year, words = rev

        if name is None:
            summary_rows = con.execute(
                f"""
                SELECT v.variant_name, rv.top_label, rv.top_prob, rv.p_unknown, rv.n_windows
                FROM v_review_values rv
                JOIN variants v ON v.variant_id = rv.variant
                WHERE rv.dataset_id = ? AND rv.review_id = ? AND rv.variant IN ({placeholders})
                ORDER BY v.variant_name
                """,
                [ds_id, rid, *vids],
            ).fetchall()
            windows = []
        else:
            summary_rows = []
            windows = con.execute(
                f"""
                SELECT v.variant_name, rv.variant, rv.start, rv."end",
                       rv.top_label, rv.top_prob, rv.p_unknown, rv.probs
                FROM v_values rv
                JOIN variants v ON v.variant_id = rv.variant
                WHERE rv.dataset_id = ? AND rv.review_id = ? AND rv.variant IN ({placeholders})
                ORDER BY v.variant_name, rv.start
                """,
                [ds_id, rid, *vids],
            ).fetchall()
    finally:
        con.close()

    summary, review_text = (
        _read_raw_review_text(raw_path, rid) if raw_path is not None else (None, None)
    )

    lines = [
        f"Dataset: {ds_label} ({ds_id})",
        f"Review:  {rid}  user={uid}  item={iid}  rating={rating:.1f}/5  year={year}  words={words}",
        "─" * 72,
    ]
    if review_text is None:
        lines.append(f"(raw review text not found at {raw_path})")
    else:
        if summary:
            lines.append(f"Title: {summary}")
            lines.append("")
        lines.append(review_text)
    lines.append("─" * 72)

    if name is None:
        rows = [
            [
                vname,
                top_l,
                f"{top_p:.3f}",
                "-" if p_unk is None else f"{p_unk:.3f}",
                str(nw),
            ]
            for vname, top_l, top_p, p_unk, nw in summary_rows
        ]
        lines.append(
            _format_table(
                ["Variant Name", "Top Label", "Top Prob", "p_unknown", "Windows"],
                rows,
                align_right={2, 3, 4},
            )
        )
    else:
        for vname, vid, start, end, top_label, top_prob, p_unk, probs_val in windows:
            unk_str = "-" if p_unk is None else f"{p_unk:.3f}"
            lines.append(
                f"{vname} ({vid[:8]})  Window [{start}, {end})  top={top_label} ({top_prob:.3f})  p_unknown={unk_str}"
            )
            items = list(probs_val.items()) if isinstance(probs_val, dict) else list(probs_val)
            items.sort(key=lambda kv: (-float(kv[1]), str(kv[0])))
            opt_w = max((len(str(k)) for k, _ in items), default=1)
            for opt, p in items:
                pf = float(p)
                bar = "█" * round(pf * 30)
                lines.append(f"  {str(opt).ljust(opt_w)}  {pf:5.3f}  {bar}")
    return "\n".join(lines)


def export_npz(
    *,
    root: Path = DEFAULT_STORE_ROOT,
    dataset: str,
    split_dir: Path,
    out: Path,
    recipes: list[str] | None = None,
    variants: list[str] | None = None,
) -> dict[str, Any]:
    """Export selected variants for a split directory to ``profiles/features.py`` FORMAT=1 ``.npz``."""
    import uuid

    import numpy as np

    from recsysup.datasets import normalize_text
    from recsysup.datasets import sha256 as file_sha256

    if out.exists():
        raise FileExistsError(f"{out} exists; feature tables are immutable")
    if not recipes and not variants:
        raise ValueError("Pass --recipes or --variants.")

    review_id_set: set[str] = set()
    for split_name in ("train", "valid", "test"):
        tsv = split_dir / f"{split_name}.tsv"
        if not tsv.is_file():
            raise FileNotFoundError(tsv)
        with tsv.open("r", encoding="utf-8") as fh:
            next(fh)  # header
            for line in fh:
                if line.strip():
                    review_id_set.add(line.rstrip("\n").split("\t")[3])
    review_ids = sorted(review_id_set)
    rid_to_idx = {rid: i for i, rid in enumerate(review_ids)}
    n_reviews = len(review_ids)

    ds_id = resolve_dataset(root, dataset)
    con = _connect_catalog(root)
    try:
        ds_row = con.execute(
            "SELECT raw_path FROM datasets WHERE dataset_id = ?", [ds_id]
        ).fetchone()
        raw_path = Path(ds_row[0]) if ds_row and ds_row[0] else None
        if raw_path is None or not raw_path.is_file():
            raise FileNotFoundError(f"Raw file for {ds_id} not found: {raw_path}")

        clauses = []
        params: list[Any] = []
        if recipes:
            ph = ", ".join("?" for _ in recipes)
            clauses.append(f"rc.recipe_name IN ({ph})")
            params.extend(recipes)
        if variants:
            ph = ", ".join("?" for _ in variants)
            clauses.append(f"(v.variant_name IN ({ph}) OR v.variant_id IN ({ph}))")
            params.extend(variants)
            params.extend(variants)
        selected = con.execute(
            f"""
            SELECT v.variant_id, v.variant_name, v.feature_id, v.recipe_id,
                   rc.recipe_name, v.prompt_type, v.prompt_version, v.criteria_json
            FROM variants v
            JOIN recipes rc ON rc.recipe_id = v.recipe_id
            WHERE {' OR '.join(clauses)}
            ORDER BY v.feature_id, v.variant_id
            """,
            params,
        ).fetchall()
        if not selected:
            raise ValueError("No variants matched the given --recipes / --variants.")
        seen_fids: set[str] = set()
        for row in selected:
            if row[2] in seen_fids:
                raise ValueError(f"Duplicate feature_id {row[2]!r} in export selection.")
            seen_fids.add(row[2])

        fids: list[str] = []
        types: list[str] = []
        options_list: list[list[str]] = []
        for row in selected:
            fid, ptype, crit_json = row[2], row[5], row[7]
            crit = json.loads(crit_json)
            if ptype == "noul":
                opts = ["true"]
            elif ptype == "score":
                opts = [str(i) for i in range(len(crit))]
            else:
                opts = sorted(crit.keys())
            fids.append(fid)
            types.append(ptype)
            options_list.append(opts)
        width = max(len(o) for o in options_list)
        n_feat = len(selected)

        # Register target review_ids once via PyArrow for instant joins.
        import duckdb

        tmp_con = duckdb.connect(":memory:")
        tmp_con.register("target_reviews", pa.table({"review_id": review_ids}))
        review_ids_arr = np.array(review_ids, dtype=object)

        # Collect window spans per review per distinct recipe (fast: 1 feature per recipe).
        val_dir = (root / ds_id / "values").resolve()
        recipe_first_feat: dict[str, tuple[str, str]] = {}
        for row in selected:
            vid, _vname, fid, rec_id = row[0], row[1], row[2], row[3]
            if rec_id not in recipe_first_feat:
                recipe_first_feat[rec_id] = (fid, vid)

        rec_spans: dict[str, dict[str, list[tuple[int, int]]]] = {}
        for rec_id, (fid, vid) in recipe_first_feat.items():
            glob_pat = str(val_dir / f"feature={fid}" / f"variant={vid}" / "run=*.parquet")
            # Only fetch reviews with >1 window; single-window reviews are fast-pathed!
            multi = tmp_con.execute(
                f"""
                WITH w AS (
                    SELECT v.review_id, v.start, v."end",
                           COUNT(*) OVER (PARTITION BY v.review_id) AS nw
                    FROM read_parquet({_sql_quote(glob_pat)}) v
                    JOIN target_reviews t ON t.review_id = v.review_id
                )
                SELECT review_id, start, "end" FROM w WHERE nw > 1 ORDER BY review_id, start
                """
            ).fetchall()
            rmap: dict[str, list[tuple[int, int]]] = defaultdict(list)
            for rid, s, e in multi:
                rmap[str(rid)].append((int(s), int(e)))
            rec_spans[rec_id] = rmap

        multi_rids = set()
        for rmap in rec_spans.values():
            multi_rids.update(rmap.keys())
        ref_rec_id = selected[0][3]
        collapsed_rids: set[str] = set()
        review_w_counts = np.ones(n_reviews, dtype=np.int64)
        for rid in sorted(multi_rids):
            ref_sp = rec_spans[ref_rec_id].get(rid)
            if ref_sp and all(
                rec_spans[rec_id].get(rid) == ref_sp for rec_id in recipe_first_feat
            ):
                review_w_counts[rid_to_idx[rid]] = len(ref_sp)
            else:
                collapsed_rids.add(rid)
                review_w_counts[rid_to_idx[rid]] = 1

        total_w = int(review_w_counts.sum())
        collapsed = len(collapsed_rids)
        window_review = np.repeat(np.arange(n_reviews, dtype=np.int64), review_w_counts)
        starts_offset = np.zeros(n_reviews, dtype=np.int64)
        np.cumsum(review_w_counts[:-1], out=starts_offset[1:])
        values = np.full((total_w, n_feat, width), np.nan, dtype=np.float32)

        # Vectorized fill per feature!
        for f_idx, (vid, _vname, fid, _rec_id, _rname, _ptype, _pver, _cjson) in enumerate(selected):
            opts = options_list[f_idx]
            glob_pat = str(val_dir / f"feature={fid}" / f"variant={vid}" / "run=*.parquet")
            opt_exprs = ", ".join(
                f"CAST(COALESCE(v.probs[{_sql_quote(o)}], 0.0) AS FLOAT)" for o in opts
            )
            tbl = tmp_con.execute(
                f"""
                SELECT v.review_id, v.start, v."end", {opt_exprs}
                FROM read_parquet({_sql_quote(glob_pat)}) v
                JOIN target_reviews t ON t.review_id = v.review_id
                ORDER BY v.review_id, v.start
                """
            ).fetchnumpy()
            rids_col = tbl["review_id"].astype(object)
            starts_col = tbl["start"]
            ends_col = tbl["end"]
            col_names = list(tbl.keys())[3:]
            mat = np.column_stack([tbl[c] for c in col_names]).astype(np.float32, copy=False)
            row_sums = mat.sum(axis=1, keepdims=True)
            if np.any(row_sums <= 0):
                raise ValueError(f"Zero-sum probability row in feature {fid}")
            mat /= row_sums
            k = mat.shape[1]

            # Map each row to review index; verify all reviews covered
            r_idx = np.searchsorted(review_ids_arr, rids_col)
            if len(np.unique(r_idx)) != n_reviews:
                missing = n_reviews - len(np.unique(r_idx))
                raise ValueError(
                    f"Feature {fid!r} ({vid[:8]}) is missing {missing} split reviews."
                )

            # Fast path: rows already sorted by (review_id, start)
            is_new = np.empty(len(r_idx), dtype=bool)
            is_new[0] = True
            is_new[1:] = r_idx[1:] != r_idx[:-1]
            group_starts = np.flatnonzero(is_new)
            group_counts = np.diff(np.append(group_starts, len(r_idx)))

            if not multi_rids:
                values[starts_offset[r_idx], f_idx, :k] = mat
            else:
                # Vectorized assignment for single-window reviews (O(1) index lookup)
                multi_flag = np.zeros(n_reviews, dtype=bool)
                for _mr in multi_rids:
                    multi_flag[rid_to_idx[_mr]] = True
                single_pos = ~multi_flag[r_idx]
                values[starts_offset[r_idx[single_pos]], f_idx, :k] = mat[single_pos]
                # Handle only multi-window reviews (~0.5%) in Python
                for gs, gc in zip(group_starts, group_counts, strict=True):
                    ri = int(r_idx[gs])
                    rid = review_ids[ri]
                    if rid not in multi_rids:
                        continue
                    dst = int(starts_offset[ri])
                    if rid in collapsed_rids:
                        w = np.maximum(ends_col[gs : gs + gc] - starts_col[gs : gs + gc], 1).astype(np.float64)
                        w /= w.sum()
                        avg = (mat[gs : gs + gc].astype(np.float64) * w[:, None]).sum(axis=0)
                        avg /= avg.sum()
                        values[dst, f_idx, :k] = avg.astype(np.float32)
                    else:
                        values[dst : dst + gc, f_idx, :k] = mat[gs : gs + gc]
        tmp_con.close()
    finally:
        con.close()

    # Compute units from raw review text
    units = [""] * n_reviews
    opener = gzip.open if raw_path.suffix == ".gz" else open
    found = 0
    with opener(raw_path, "rt", encoding="utf-8") as fh:
        for index, line in enumerate(fh):
            rid = str(index)
            if rid not in rid_to_idx:
                continue
            row = json.loads(line)
            norm = normalize_text(row.get("reviewText") or "")
            units[rid_to_idx[rid]] = (
                hashlib.sha256(norm.encode("utf-8")).hexdigest() if norm else f"review:{rid}"
            )
            found += 1
            if found == n_reviews:
                break
    if found != n_reviews:
        raise ValueError(f"Raw file matched {found}/{n_reviews} split reviews.")

    meta = {
        "format": 1,
        "dataset_id": ds_id,
        "split_dir": str(split_dir),
        "recipes": sorted({r[4] for r in selected}),
        "variant_ids": {r[2]: r[0] for r in selected},
        "variant_names": {r[2]: r[1] for r in selected},
        "feature_versions": {r[2]: r[6] for r in selected},
        "collapsed_misaligned_reviews": collapsed,
    }
    arrays = {
        "review_ids": np.array(review_ids, dtype=str),
        "units": np.array(units, dtype=str),
        "feature_ids": np.array(fids, dtype=str),
        "types": np.array(types, dtype=str),
        "options": np.array([o + [""] * (width - len(o)) for o in options_list], dtype=str),
        "window_review": window_review,
        "values": values,
        "meta": np.array(json.dumps(meta, sort_keys=True)),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{uuid.uuid4().hex}.tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **arrays)
    os.replace(tmp, out)
    digest = file_sha256(out)
    return {
        "out": str(out),
        "sha256": digest,
        "reviews": n_reviews,
        "windows": total_w,
        "features": n_feat,
        "collapsed_reviews": collapsed,
    }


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
    p_ing.add_argument("--recipe-name")
    p_ing.add_argument("--recipe-description", default="")
    p_ing.add_argument("--shard-suffix", default="-movies")
    p_ing.add_argument("--backend", default=DEFAULT_BACKEND)
    p_ing.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)
    p_ing.add_argument("--notes", default="")

    sub.add_parser("rebuild-catalog")

    p_list = sub.add_parser("list")
    p_list.add_argument("--dataset")
    p_list.add_argument("--feature")
    p_list.add_argument("--recipe")

    p_status = sub.add_parser("status")
    p_status.add_argument("--dataset", required=True)
    p_status.add_argument("--before", type=int)
    p_status.add_argument("--after", type=int)
    p_status.add_argument("--review", dest="review_id")

    p_dry = sub.add_parser("dry-run")
    p_dry.add_argument("--dataset", required=True)
    p_dry.add_argument("--before", type=int)
    p_dry.add_argument("--after", type=int)
    p_dry.add_argument("--variant")
    p_dry.add_argument("--recipe")
    p_dry.add_argument("--feature")
    p_dry.add_argument("--new", action="store_true")
    p_dry.add_argument("--shard-size", type=int, default=48)
    p_dry.add_argument("--max-words", type=int, default=DEFAULT_MAX_WORDS)

    p_rand = sub.add_parser("random")
    p_rand.add_argument("--dataset")
    p_rand.add_argument("--name")
    p_rand.add_argument("--recipe")
    p_rand.add_argument("--before", type=int)
    p_rand.add_argument("--after", type=int)
    p_rand.add_argument("--known", action="store_true")
    p_rand.add_argument("--seed", type=int)

    p_exp = sub.add_parser("export-npz")
    p_exp.add_argument("--dataset", required=True)
    p_exp.add_argument("--split-dir", type=Path, required=True)
    p_exp.add_argument("--out", type=Path, required=True)
    p_exp.add_argument("--recipes", help="Comma-separated recipe_names")
    p_exp.add_argument("--variants", help="Comma-separated variant_names or variant_ids")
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
                    recipe_name=args.recipe_name,
                    recipe_description=args.recipe_description,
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
                recipe=args.recipe,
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
                variant=args.variant,
                recipe=args.recipe,
                feature=args.feature,
                new=args.new,
                shard_size=args.shard_size,
                max_words=args.max_words,
            )
        )
    elif args.action == "random":
        print(
            format_random(
                args.root,
                dataset=args.dataset,
                name=args.name,
                recipe=args.recipe,
                before=args.before,
                after=args.after,
                known=args.known,
                seed=args.seed,
            )
        )
    elif args.action == "export-npz":
        print(
            json.dumps(
                export_npz(
                    root=args.root,
                    dataset=args.dataset,
                    split_dir=args.split_dir,
                    out=args.out,
                    recipes=[x.strip() for x in args.recipes.split(",") if x.strip()] if args.recipes else None,
                    variants=[x.strip() for x in args.variants.split(",") if x.strip()] if args.variants else None,
                ),
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
