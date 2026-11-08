"""Amazon Magazine Subscriptions (2018) preparation for protocol `amazon-magazine-v1`.

Rules are defined in research/eval_protocol.md: latest row per (user, item) pair,
split units (rows of one user with the same normalized text), iterative 5-core on
units/interactions before the split, per-user temporal split with seeded tie-break.
"""

import gzip
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROTOCOL_ID = "amazon-magazine-v1"
SPLITS = ("train", "valid", "test")
INTER_HEADER = "user_id:token\titem_id:token\ttimestamp:float\n"


@dataclass(frozen=True)
class Review:
    user: str
    item: str
    time: int
    text: str


@dataclass(frozen=True)
class Unit:
    user: str
    rows: tuple[Review, ...]

    @property
    def time(self) -> int:
        return max(row.time for row in self.rows)


def load_reviews(path: Path) -> list[Review]:
    with gzip.open(path, "rt", encoding="utf-8") as file:
        return [
            Review(
                user=record["reviewerID"],
                item=record["asin"],
                time=int(record["unixReviewTime"]),
                text=record.get("reviewText") or "",
            )
            for record in map(json.loads, file)
        ]


def latest_per_pair(rows: list[Review]) -> list[Review]:
    """Keep one row per (user, item): the latest; equal times keep the larger text."""
    latest: dict[tuple[str, str], Review] = {}
    for row in rows:
        key = (row.user, row.item)
        kept = latest.get(key)
        if kept is None or (row.time, row.text) > (kept.time, kept.text):
            latest[key] = row
    return sorted(latest.values(), key=lambda r: (r.user, r.time, r.item))


def normalize_text(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    return " ".join(re.sub(r"[^\w\s]|_", " ", text.lower()).split())


def build_units(rows: list[Review]) -> list[Unit]:
    """Group each user's rows with the same non-empty normalized text into one unit."""
    groups: dict[tuple[str, str], list[Review]] = defaultdict(list)
    for index, row in enumerate(rows):
        text = normalize_text(row.text)
        key = text if text else f"\0row{index}"
        groups[(row.user, key)].append(row)
    units = [Unit(user, tuple(group)) for (user, _), group in groups.items()]
    return sorted(units, key=lambda u: (u.user, u.time, [r.item for r in u.rows]))


def counts(rows: list[Review]) -> dict[str, int]:
    return {
        "interactions": len(rows),
        "users": len({r.user for r in rows}),
        "items": len({r.item for r in rows}),
        "units": len(build_units(rows)),
    }


def iterative_core(
    rows: list[Review], min_user_units: int = 5, min_item_interactions: int = 5
) -> tuple[list[Review], list[dict[str, Any]]]:
    """Alternate user and item filters until both hold; return rows and per-step counts."""
    steps: list[dict[str, Any]] = []
    while True:
        units_per_user = Counter(unit.user for unit in build_units(rows))
        kept = [r for r in rows if units_per_user[r.user] >= min_user_units]
        steps.append({"step": f"users >= {min_user_units} units", **counts(kept)})
        interactions_per_item = Counter(r.item for r in kept)
        kept = [
            r for r in kept if interactions_per_item[r.item] >= min_item_interactions
        ]
        steps.append(
            {"step": f"items >= {min_item_interactions} interactions", **counts(kept)}
        )
        if len(kept) == len(rows):
            return kept, steps
        rows = kept


def split_sizes(n_units: int) -> tuple[int, int]:
    """Test and validation unit counts for a user with n_units units."""
    n_test = max(1, n_units // 10)
    n_valid = max(1, (n_units - n_test) // 10)
    return n_test, n_valid


def temporal_split(rows: list[Review], seed: int = 0) -> dict[str, list[Review]]:
    """Per-user split of units by time: latest to test, next to validation."""
    rng = random.Random(seed)
    by_user: dict[str, list[Unit]] = defaultdict(list)
    for unit in build_units(rows):
        by_user[unit.user].append(unit)
    result: dict[str, list[Review]] = {name: [] for name in SPLITS}
    for user in sorted(by_user):
        units = by_user[user]
        if len(units) < 3:
            raise ValueError(f"user {user} has {len(units)} units; at least 3 needed")
        tie_keys = [rng.random() for _ in units]
        order = sorted(range(len(units)), key=lambda i: (units[i].time, tie_keys[i]))
        n_test, n_valid = split_sizes(len(units))
        n_train = len(units) - n_test - n_valid
        for position, index in enumerate(order):
            name = (
                "train"
                if position < n_train
                else "valid"
                if position < n_train + n_valid
                else "test"
            )
            result[name].extend(units[index].rows)
    for name in SPLITS:
        result[name].sort(key=lambda r: (r.user, r.time, r.item))
    return result


def split_summary(splits: dict[str, list[Review]]) -> dict[str, Any]:
    train_items = {r.item for r in splits["train"]}
    summary: dict[str, Any] = {name: counts(splits[name]) for name in SPLITS}
    for name in ("valid", "test"):
        summary[name]["items_without_train_interaction"] = len(
            {r.item for r in splits[name]} - train_items
        )
        summary[name]["interactions_on_such_items"] = sum(
            r.item not in train_items for r in splits[name]
        )
    summary["train"]["rows_without_text"] = sum(
        not normalize_text(r.text) for r in splits["train"]
    )
    return summary


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_inter(path: Path, rows: list[Review]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as file:
        file.write(INTER_HEADER)
        for r in rows:
            file.write(f"{r.user}\t{r.item}\t{r.time}\n")


def prepare(
    raw_path: Path,
    out_dir: Path,
    *,
    seed: int = 0,
    code_version: dict[str, Any],
    dataset: str = "Amazon Review Data (2018), Magazine Subscriptions",
    protocol_id: str = PROTOCOL_ID,
) -> dict[str, Any]:
    """Write RecBole benchmark files and manifest.json to out_dir, which must not exist."""
    if out_dir.exists():
        raise FileExistsError(
            f"{out_dir} exists; processed versions are not overwritten"
        )
    raw = load_reviews(raw_path)
    steps: list[dict[str, Any]] = [{"step": "raw", **counts(raw)}]
    rows = latest_per_pair(raw)
    steps.append({"step": "latest row per (user, item)", **counts(rows)})
    rows, core_steps = iterative_core(rows)
    steps.extend(core_steps)
    splits = temporal_split(rows, seed=seed)

    out_dir.mkdir(parents=True)
    name = out_dir.name
    outputs = {}
    for split in SPLITS:
        path = out_dir / f"{name}.{split}.inter"
        write_inter(path, splits[split])
        outputs[path.name] = sha256(path)

    manifest = {
        "dataset": dataset,
        "source": {"file": raw_path.name, "sha256": sha256(raw_path)},
        "protocol": {"id": protocol_id, "status": "draft"},
        "preprocessing": {
            "dedup": "latest row per (user, item); equal times keep the larger text",
            "units": "rows of one user with the same non-empty normalized text",
            "filter": "iterative 5-core: users >= 5 units, items >= 5 interactions",
            "split": "per-user temporal; test = max(1, floor(0.1 n)) latest units, "
            "valid = max(1, floor(0.1 (n - n_test))) next units",
            "tie_break_seed": seed,
        },
        "code_version": code_version,
        "filter_steps": steps,
        "splits": split_summary(splits),
        "outputs": outputs,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest
