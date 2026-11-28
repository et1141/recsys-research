"""Coarse-time chronological Amazon histories for experiment 007."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from recsysup.data.amazon_magazine import (
    Review,
    latest_per_pair,
    load_reviews,
    normalize_text,
    sha256,
    write_inter,
)

PROTOCOL = "amazon-instruments-sequential-v1-draft"


@dataclass
class SequentialBenchmark:
    user_tokens: np.ndarray
    item_tokens: np.ndarray
    train: dict[int, list[int]]
    valid: dict[int, int]
    test: dict[int, int]
    manifest: dict
    manifest_sha256: str


def chronological_rows(rows: list[Review]) -> tuple[list[Review], dict]:
    """Discard ambiguous repetitions before core filtering; never reintroduce rows."""
    unique = latest_per_pair(rows)
    text_seen: set[tuple[str, str]] = set()
    text_filtered = []
    for row in unique:
        text = normalize_text(row.text)
        if text and (row.user, text) in text_seen:
            continue
        if text:
            text_seen.add((row.user, text))
        text_filtered.append(row)
    ordered = text_filtered
    before_core = len(ordered)
    while True:
        users = Counter(row.user for row in ordered)
        kept = [row for row in ordered if users[row.user] >= 5]
        items = Counter(row.item for row in kept)
        kept = [row for row in kept if items[row.item] >= 5]
        if len(kept) == len(ordered):
            break
        ordered = kept
    if not kept:
        raise ValueError("chronological filtering produced no 5-core")
    return kept, {
        "raw_rows": len(rows),
        "unique_pairs": len(unique),
        "unique_user_text_rows": len(text_filtered),
        "rows_before_core": before_core,
        "retained_rows": len(kept),
    }


def prepare_sequential(raw: Path, directory: Path) -> SequentialBenchmark:
    """Create immutable split files or validate an existing prepared version."""
    source_sha = sha256(raw)
    recipe_sha = sha256(Path(__file__))
    manifest_path = directory / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest["source_sha256"] != source_sha
            or manifest["recipe_sha256"] != recipe_sha
            or manifest["protocol_id"] != PROTOCOL
        ):
            raise ValueError("prepared sequential data identity differs")
        for name, digest in manifest["outputs"].items():
            if Path(name).name != name or sha256(directory / name) != digest:
                raise ValueError("prepared sequential split checksum mismatch")
        splits = {}
        import csv

        for name in ("train", "valid", "test"):
            with (directory / f"{name}.inter").open(encoding="utf-8") as handle:
                splits[name] = [
                    Review(
                        r["user_id:token"],
                        r["item_id:token"],
                        int(r["timestamp:float"]),
                        "",
                    )
                    for r in csv.DictReader(handle, delimiter="\t")
                ]
    else:
        if directory.exists() and any(directory.iterdir()):
            raise ValueError("refuse to overwrite incomplete sequential dataset")
        retained, counts = chronological_rows(load_reviews(raw))
        by_user: dict[str, list[Review]] = defaultdict(list)
        for row in retained:
            by_user[row.user].append(row)
        splits = {name: [] for name in ("train", "valid", "test")}
        for rows in by_user.values():
            if len(rows) < 5 or any(a.time > b.time for a, b in pairwise(rows)):
                raise ValueError(
                    "histories must have nondecreasing times and at least five items"
                )
            splits["train"].extend(rows[:-2])
            splits["valid"].append(rows[-2])
            splits["test"].append(rows[-1])
        directory.mkdir(parents=True, exist_ok=True)
        for name, rows in splits.items():
            write_inter(directory / f"{name}.inter", rows)
        manifest = {
            "protocol_id": PROTOCOL,
            "source_sha256": source_sha,
            "recipe_sha256": recipe_sha,
            "counts": counts,
            "users": len(by_user),
            "items": len({row.item for row in retained}),
            "split_counts": {name: len(rows) for name, rows in splits.items()},
            "outputs": {
                f"{name}.inter": sha256(directory / f"{name}.inter") for name in splits
            },
        }
        manifest_path.write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    users = ["[PAD]", *sorted({r.user for r in splits["train"]})]
    items = ["[PAD]", *sorted({r.item for rows in splits.values() for r in rows})]
    user_map, item_map = (
        {t: i for i, t in enumerate(users)},
        {t: i for i, t in enumerate(items)},
    )
    train: dict[int, list[int]] = defaultdict(list)
    for row in splits["train"]:
        train[user_map[row.user]].append(item_map[row.item])
    valid = {user_map[r.user]: item_map[r.item] for r in splits["valid"]}
    test = {user_map[r.user]: item_map[r.item] for r in splits["test"]}
    if set(train) != set(valid) or set(train) != set(test):
        raise ValueError("held-out users differ from training cohort")
    return SequentialBenchmark(
        np.asarray(users),
        np.asarray(items),
        dict(train),
        valid,
        test,
        manifest,
        sha256(manifest_path),
    )
