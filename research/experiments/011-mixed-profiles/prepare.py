"""Independently prepare TRAIN-only mixed profiles from the read-only extraction store.

No extraction implementation or experiment 009 code is imported. Output user rows
are explicit raw tokens; consumers must map them to their model token IDs, with
an all-zero PAD row. Full categorical unknown probabilities remain in the artifact.
"""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import numpy as np

RECIPE = "b002ba05498e4f2b4febda73070cd28537e0d023739a17c283d9106c55478c40"
RAW_SHA256 = "e3ae8a3f0d70bf63242a49539a8847d30216a3aa2938c049c7f43d0473fef1bc"
DATASET = "amazon-instruments-009-reviews-v1"


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_protocol(path):
    # This maintained implementation determines tie handling and split units.
    import sys

    spec = importlib.util.spec_from_file_location("mixed_profile_protocol", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def feature_metadata(recipe):
    result = []
    for f in recipe["features"]:
        question = f["question"]
        kind = question["type"]
        categories = (
            list(question["criteria"])
            if kind == "choice"
            else [str(i) for i in range(len(question["criteria"]))]
        )
        result.append(
            {
                "id": f["id"],
                "version": f["version"],
                "type": kind,
                "categories": categories,
                "unknown_index": categories.index("unknown")
                if "unknown" in categories
                else -1,
            }
        )
    return result


def validate_distribution(value, feature):
    answer = json.loads(value)
    require(answer["type"] == feature["type"], "answer type mismatch: " + feature["id"])
    p = answer["probabilities"]
    require(set(p) == set(feature["categories"]), "category mismatch: " + feature["id"])
    vector = np.array([p[k] for k in feature["categories"]], dtype=np.float64)
    require(
        np.isfinite(vector).all() and (vector >= 0).all() and (vector <= 1).all(),
        "invalid probability",
    )
    require(abs(vector.sum() - 1) < 1e-6, "probabilities do not sum to one")
    return vector


def aggregate_text(connection, digest, text, metadata, recipe_id=RECIPE):
    """Equal window average, with strict complete feature and text coverage checks."""
    windows = connection.execute(
        "SELECT id,start,end FROM windows WHERE text_hash=? AND recipe_id=? ORDER BY start,end",
        (digest, recipe_id),
    ).fetchall()
    require(bool(windows), "missing TRAIN extraction: " + digest)
    total = np.zeros(
        (len(metadata), max(len(f["categories"]) for f in metadata)), dtype=np.float64
    )
    previous_end = 0
    for window_id, start, end in windows:
        require(0 <= start <= end <= len(text), "window bounds invalid: " + digest)
        require(
            start >= previous_end and not text[previous_end:start].strip(),
            "window overlap or uncovered text: " + digest,
        )
        previous_end = end
        answers = connection.execute(
            "SELECT feature_id,feature_version,value FROM answers WHERE window_id=?",
            (window_id,),
        ).fetchall()
        by_feature = {fid: (version, value) for fid, version, value in answers}
        require(
            len(answers) == len(metadata)
            and set(by_feature) == {f["id"] for f in metadata},
            "incomplete TRAIN window: " + str(window_id),
        )
        for i, f in enumerate(metadata):
            version, value = by_feature[f["id"]]
            require(version == f["version"], "feature version mismatch")
            p = validate_distribution(value, f)
            total[i, : len(p)] += p
    require(not text[previous_end:].strip(), "uncovered trailing text: " + digest)
    return total / len(windows), len(windows)


def unit_average(review_profiles, unit_keys):
    """Equal reviews within normalized-text unit, then equal units within user."""
    units = defaultdict(list)
    for profile, key in zip(review_profiles, unit_keys, strict=True):
        units[key].append(profile)
    return np.mean([np.mean(group, axis=0) for group in units.values()], axis=0), len(
        units
    )


def read_splits(split_dir):
    manifest = json.loads((split_dir / "manifest.json").read_text())
    splits = {}
    for name in ("train", "valid", "test"):
        candidates = list(split_dir.glob("*." + name + ".inter"))
        require(len(candidates) == 1, "ambiguous split input")
        path = candidates[0]
        require(
            sha256(path) == manifest["outputs"][path.name],
            "split hash mismatch: " + name,
        )
        with path.open() as f:
            reader = csv.reader(f, delimiter="\t")
            require(
                next(reader) == ["user_id:token", "item_id:token", "timestamp:float"],
                "unexpected inter header",
            )
            splits[name] = [(u, item, int(float(time))) for u, item, time in reader]
        require(
            len(splits[name]) == manifest["splits"][name]["interactions"],
            "split count mismatch",
        )
        require(len(set(splits[name])) == len(splits[name]), "duplicate split rows")
    all_keys = [key for rows in splits.values() for key in rows]
    require(len(set(all_keys)) == len(all_keys), "split interaction leakage")
    return manifest, splits


def prepare(raw, database, split_dir, protocol_path, output):
    require(sha256(raw) == RAW_SHA256, "raw file SHA256 mismatch")
    manifest, splits = read_splits(split_dir)
    require(manifest["source"]["sha256"] == RAW_SHA256, "manifest source mismatch")
    protocol = load_protocol(protocol_path)
    db = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA cache_size=-262144")
    recipe_row = db.execute(
        "SELECT definition FROM recipes WHERE id=?", (RECIPE,)
    ).fetchone()
    require(recipe_row is not None, "missing required recipe")
    recipe = json.loads(recipe_row[0])
    metadata = feature_metadata(recipe)
    require(len(metadata) == 18, "expected all 18 features")
    output.mkdir(parents=True, exist_ok=True)
    (output / "feature_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Independently validate every raw review ID/text hash, without fetching review text blobs.
    stored = dict(
        db.execute(
            "SELECT review_id,text_hash FROM reviews WHERE dataset=?", (DATASET,)
        )
    )
    latest = {}
    texts = {}
    raw_count = 0
    with gzip.open(raw, "rt", encoding="utf-8") as f:
        for row_id, line in enumerate(f):
            record = json.loads(line)
            text = record.get("reviewText") or ""
            digest = text_hash(text)
            require(
                stored.get(str(row_id)) == digest,
                "raw row/text hash mismatch: " + str(row_id),
            )
            row = {
                "row_id": row_id,
                "user": record["reviewerID"],
                "item": record["asin"],
                "time": int(record["unixReviewTime"]),
                "text_hash": digest,
                "text": text,
            }
            key = (row["user"], row["item"])
            kept = latest.get(key)
            if kept is None or (row["time"], text) > (kept["time"], kept["text"]):
                latest[key] = row
            raw_count += 1
    require(len(stored) == raw_count, "raw review row coverage mismatch")
    selected = {}
    for name, keys in splits.items():
        selected[name] = []
        for u, item, time in keys:
            row = latest.get((u, item))
            require(
                row is not None and row["time"] == time,
                "split does not use latest pair",
            )
            selected[name].append(row)
            if name == "train" and protocol.normalize_text(row["text"]):
                texts[row["text_hash"]] = row["text"]
    # The existing manifest is authoritative; reproduce the temporal assignment on its
    # complete selected population to verify normalized-text units never cross splits.
    selected_all = [
        protocol.Review(r["user"], r["item"], r["time"], r["text"])
        for rows in selected.values()
        for r in rows
    ]
    reproduced = protocol.temporal_split(
        sorted(selected_all, key=lambda r: (r.user, r.time, r.item)),
        seed=manifest["preprocessing"]["tie_break_seed"],
    )
    for name in splits:
        require(
            {(r.user, r.item, r.time) for r in reproduced[name]} == set(splits[name]),
            "temporal split reconstruction mismatch: " + name,
        )
    train_units = {
        (r["user"], protocol.normalize_text(r["text"]))
        for r in selected["train"]
        if protocol.normalize_text(r["text"])
    }
    for name in ("valid", "test"):
        held_units = {
            (r["user"], protocol.normalize_text(r["text"]))
            for r in selected[name]
            if protocol.normalize_text(r["text"])
        }
        require(
            not train_units.intersection(held_units), "normalized text unit leakage"
        )
    excluded = [r for r in selected["train"] if not protocol.normalize_text(r["text"])]
    output.mkdir(parents=True, exist_ok=True)
    with (output / "excluded_no_evidence_rows.tsv").open("w") as f:
        f.write("row_id\tuser\titem\ttext_hash\n")
        for row in excluded:
            f.write(
                "\t".join(
                    map(
                        str, [row["row_id"], row["user"], row["item"], row["text_hash"]]
                    )
                )
                + "\n"
            )
    require(not (output / "profiles.npz").exists(), "profiles output already exists")
    # Read the covering index, not multi-kilobyte model request/response columns.
    available = {
        row[0]
        for row in db.execute(
            "SELECT text_hash FROM windows INDEXED BY sqlite_autoindex_windows_1 WHERE recipe_id=?",
            (RECIPE,),
        )
    }
    missing = set(texts) - available
    coverage_audit = {
        "recipe_id": RECIPE,
        "source_sha256": RAW_SHA256,
        "raw_row_hashes_verified": raw_count,
        "latest_pairs": len(latest),
        "train_unique_texts": len(texts),
        "excluded_no_evidence_reviews": len(excluded),
        "excluded_no_evidence_unique_texts": len({r["text_hash"] for r in excluded}),
        "recipe18_unique_texts": len(available),
        "train_unique_texts_missing_recipe18": len(missing),
        "train_reviews_missing_recipe18": sum(
            r["text_hash"] in missing
            for r in selected["train"]
            if protocol.normalize_text(r["text"])
        ),
        "train_users_with_missing_recipe18": len(
            {r["user"] for r in selected["train"] if r["text_hash"] in missing}
        ),
        "status": "blocked_incomplete_recipe18"
        if missing
        else "text_coverage_complete",
    }
    (output / "coverage_audit.json").write_text(
        json.dumps(coverage_audit, indent=2) + "\n"
    )
    with (output / "coverage_missing_train.tsv").open("w") as f:
        f.write("row_id\tuser\titem\ttext_hash\n")
        for row in selected["train"]:
            if row["text_hash"] in missing:
                f.write(
                    "\t".join(
                        map(
                            str,
                            [row["row_id"], row["user"], row["item"], row["text_hash"]],
                        )
                    )
                    + "\n"
                )
    require(
        not missing,
        f"incomplete required recipe: {len(missing)} TRAIN texts lack extraction; see coverage_audit.json",
    )
    profiles = {}
    window_counts = {}
    for index, (digest, text) in enumerate(sorted(texts.items())):
        # Verify the stored content itself, as well as the reviews foreign key.
        stored_text = db.execute(
            "SELECT text FROM texts WHERE hash=?", (digest,)
        ).fetchone()
        require(
            stored_text is not None and stored_text[0] == text,
            "stored TRAIN text mismatch: " + digest,
        )
        profiles[digest], window_counts[digest] = aggregate_text(
            db, digest, text, metadata
        )
        if (index + 1) % 10000 == 0:
            print(f"Validated {index + 1}/{len(texts)} TRAIN texts", flush=True)
    # Persist the already validated text-level distributions before user assembly.
    # This checkpoint is audit evidence and prevents loss after a later output failure.
    cache_hashes = sorted(profiles)
    np.savez_compressed(
        output / "validated_text_profiles.npz",
        text_hashes=np.array(cache_hashes),
        probabilities=np.array([profiles[h] for h in cache_hashes]),
        window_counts=np.array([window_counts[h] for h in cache_hashes]),
    )
    (output / "validated_text_profiles.provenance.json").write_text(
        json.dumps(
            {
                "raw_sha256": RAW_SHA256,
                "database_sha256": sha256(database),
                "recipe_id": RECIPE,
                "protocol_source_sha256": sha256(protocol_path),
                "prepare_source_sha256": sha256(Path(__file__)),
                "checkpoint_sha256": sha256(output / "validated_text_profiles.npz"),
            },
            indent=2,
        )
        + "\n"
    )
    users = sorted({r["user"] for r in selected["train"]})
    by_user = defaultdict(list)
    for row in selected["train"]:
        if protocol.normalize_text(row["text"]):
            by_user[row["user"]].append(row)
    zero_evidence_users = [user for user in users if not by_user[user]]
    matrices, review_counts, unit_counts = [], [], []
    total_review_counts = defaultdict(int)
    for row in selected["train"]:
        total_review_counts[row["user"]] += 1
    for user in users:
        rows = by_user[user]
        keys = [
            protocol.normalize_text(r["text"]) or "\0row" + str(r["row_id"])
            for r in rows
        ]
        if rows:
            profile, n_units = unit_average(
                [profiles[r["text_hash"]] for r in rows], keys
            )
        else:
            profile = np.zeros(
                (len(metadata), max(len(f["categories"]) for f in metadata))
            )
            n_units = 0
        matrices.append(profile)
        review_counts.append(len(rows))
        unit_counts.append(n_units)
    probabilities = np.asarray(matrices, dtype=np.float32)
    reliability = np.ones(probabilities.shape[:2], dtype=np.float32)
    for i, feature in enumerate(metadata):
        if feature["unknown_index"] >= 0:
            reliability[:, i] = 1 - probabilities[:, i, feature["unknown_index"]]
    reliability[np.array(review_counts) == 0] = 0
    np.savez_compressed(
        output / "profiles.npz",
        users=np.array(users),
        probabilities=probabilities,
        reliability=reliability,
        has_evidence=np.array(review_counts) > 0,
        review_counts=np.array([total_review_counts[u] for u in users]),
        usable_review_counts=np.array(review_counts),
        unit_counts=np.array(unit_counts),
    )
    (output / "feature_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (output / "row_mapping.tsv").open("w") as f:
        f.write("profile_row\tuser_token\n")
        for i, user in enumerate(users):
            f.write(f"{i}\t{user}\n")
    with (output / "selected_rows.tsv").open("w") as f:
        f.write("split\trow_id\tuser\titem\ttimestamp\ttext_hash\tunit_hash\n")
        for name, rows in selected.items():
            for row in rows:
                unit = protocol.normalize_text(row["text"]) or "\0row" + str(
                    row["row_id"]
                )
                f.write(
                    "\t".join(
                        map(
                            str,
                            [
                                name,
                                row["row_id"],
                                row["user"],
                                row["item"],
                                row["time"],
                                row["text_hash"],
                                text_hash(unit),
                            ],
                        )
                    )
                    + "\n"
                )
    audit = {
        "recipe_id": RECIPE,
        "dataset": DATASET,
        "source_sha256": RAW_SHA256,
        "raw_rows": raw_count,
        "raw_rows_hash_verified": raw_count,
        "latest_pairs": len(latest),
        "users": len(users),
        "train_reviews": len(selected["train"]),
        "usable_train_reviews": sum(review_counts),
        "excluded_no_evidence_reviews": len(excluded),
        "excluded_no_evidence_unique_texts": len({r["text_hash"] for r in excluded}),
        "train_units": sum(unit_counts),
        "train_unique_texts": len(texts),
        "train_windows": sum(window_counts.values()),
        "feature_count": len(metadata),
        "missing_train_texts": 0,
        "zero_evidence_users": zero_evidence_users,
        "zero_evidence_policy": "all-zero probabilities and reliability; consumer must exclude all incident graph edges",
        "incomplete_train_windows": 0,
        "train_heldout_unit_overlap": 0,
        "temporal_split_reconstructed": True,
        "aggregation": "equal windows within review; equal reviews within normalized-text unit; equal units within user",
        "user_alignment": "profiles.npz users are explicit raw tokens; map to model user tokens; add zero PAD row",
        "source_database": str(database.resolve()),
        "source_database_size": database.stat().st_size,
        "source_database_sha256": sha256(database),
        "split_manifest_sha256": sha256(split_dir / "manifest.json"),
        "protocol_source_sha256": sha256(protocol_path),
        "prepare_source_sha256": sha256(Path(__file__)),
        "outputs": {},
    }
    audit["outputs"] = {
        name: sha256(output / name)
        for name in (
            "profiles.npz",
            "feature_metadata.json",
            "row_mapping.tsv",
            "selected_rows.tsv",
            "excluded_no_evidence_rows.tsv",
        )
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    db.close()
    print(json.dumps(audit, indent=2), flush=True)
    return audit


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--database", type=Path, required=True)
    p.add_argument("--split-dir", type=Path, required=True)
    p.add_argument("--protocol-source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    prepare(args.raw, args.database, args.split_dir, args.protocol_source, args.output)
