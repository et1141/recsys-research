"""Registered datasets and the leave-last-two split protocol.

A dataset entry pins the raw file and, after preparation, the manifest. The
manifest pins every split file, so ``load_split`` refuses changed data.
"""

import gzip
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from recsysup.core import Row, Split

PROTOCOL_ID = "leave-last-two-v1"
CHRONO_PROTOCOL_ID = "chronological-pre2012-valid2012-v1"
CUTOFF_2012 = 1325376000  # 2012-01-01 00:00:00 UTC
CUTOFF_2013 = 1356998400  # 2013-01-01 00:00:00 UTC
SPLITS = ("train", "valid", "test")
HEADER = "user\titem\ttime\treview_id\n"
RULES = (
    "review_id = 0-based line index of the raw file",
    "latest row per (user, item); equal times keep the larger text, then the first line",
    "drop a user's later rows whose normalized non-empty text repeats an earlier row",
    "iterative 5-core on rows: users >= 5, items >= 5",
    "order each user's rows by (time, sha256(f'{seed}|{user}|{item}'))",
    "last row = test, second-to-last = valid, rest = train",
)
CHRONO_RULES = (
    "review_id = 0-based line index of the raw file",
    "drop rows with blank reviewText",
    "latest row per (user, item); equal times keep the larger text, then the first line",
    "drop a user's later rows whose normalized non-empty text repeats an earlier row",
    "train: timestamp < 2012-01-01 UTC",
    "valid: 2012-01-01 UTC <= timestamp < 2013-01-01 UTC, warm users and warm items present in train",
    "test: empty",
)


@dataclass(frozen=True)
class DatasetEntry:
    name: str
    directory: str  # relative to data_root(); split files and manifest.json
    raw: str  # relative to data_root()
    raw_sha256: str
    manifest_sha256: str | None  # None: not prepared yet, load_split refuses
    store_dataset: str  # extraction-store `reviews.dataset` value
    feature_tables: dict[str, str]  # name -> sha256 of <directory>/features/<name>.npz


DATASETS: dict[str, DatasetEntry] = {
    "instruments-2018-l2o-v1": DatasetEntry(
        name="instruments-2018-l2o-v1",
        directory="processed/instruments-2018-l2o-v1",
        raw="raw/amazon-2018/Musical_Instruments_5.json.gz",
        raw_sha256="e3ae8a3f0d70bf63242a49539a8847d30216a3aa2938c049c7f43d0473fef1bc",
        manifest_sha256="57c910c6d8447d9ca9ff382b92f1e20d79ce273f240a6fe3494b4433fb4f0c00",
        store_dataset="amazon-instruments-009-reviews-v1",
        feature_tables={},
    ),
    "movies-2014-chrono-pre2013-v1": DatasetEntry(
        name="movies-2014-chrono-pre2013-v1",
        directory="processed/movies-2014-chrono-pre2013-v1",
        raw="raw/amazon-2014/reviews_Movies_and_TV_5.json.gz",
        raw_sha256="f2ee2fef817bce192addc145ebc6d560073973996000dd6aafbd11ec3d843b5b",
        manifest_sha256="3234bdc062f4cf810c7c0ad5197a93a4cc021fde001cf41808078e12b5ffb1ac",
        store_dataset="amazon-2014__movies_5core",
        feature_tables={
            "movies36": "583f95ec8faea8a288e92ebbec7e5f4f809c0b4e329644f4f86e7a0124700a5c",
        },
    ),
}


def normalize_text(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    return " ".join(re.sub(r"[^\w\s]|_", " ", text.lower()).split())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_root() -> Path:
    return Path(
        os.environ.get("RECSYSUP_DATA") or Path(__file__).resolve().parents[2] / "data"
    )


def _raw_records(entry: DatasetEntry):
    path = data_root() / entry.raw
    if sha256(path) != entry.raw_sha256:
        raise ValueError(f"raw file checksum differs: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as file:
        for line, text in enumerate(file):
            yield str(line), json.loads(text)


def raw_texts(entry: DatasetEntry, review_ids: set[str]) -> dict[str, str]:
    """Review text of each requested review_id, read from the verified raw file."""
    texts = {
        rid: record.get("reviewText") or ""
        for rid, record in _raw_records(entry)
        if rid in review_ids
    }
    if len(texts) != len(review_ids):
        raise KeyError(
            f"{len(review_ids) - len(texts)} review_ids are not in the raw file"
        )
    return texts


def tie_key(seed: int, row: Row) -> tuple[int, str]:
    return row.time, hashlib.sha256(
        f"{seed}|{row.user}|{row.item}".encode()
    ).hexdigest()


def leave_last_two(records, seed: int) -> tuple[dict[str, list[Row]], dict]:
    """Apply the protocol rules to (review_id, raw record) pairs."""
    latest: dict[tuple[str, str], tuple[Row, str]] = {}
    n_raw = 0
    for rid, record in records:
        n_raw += 1
        row = Row(
            record["reviewerID"], record["asin"], int(record["unixReviewTime"]), rid
        )
        text = record.get("reviewText") or ""
        kept = latest.get((row.user, row.item))
        if kept is None or (row.time, text) > (kept[0].time, kept[1]):
            latest[(row.user, row.item)] = (row, text)
    rows, seen = [], set()
    for row, text in sorted(
        latest.values(), key=lambda p: (p[0].user, tie_key(seed, p[0]))
    ):
        normalized = normalize_text(text)
        if normalized and (row.user, normalized) in seen:
            continue
        if normalized:
            seen.add((row.user, normalized))
        rows.append(row)
    counts = {
        "raw_rows": n_raw,
        "unique_pairs": len(latest),
        "text_dedup_rows": len(rows),
    }
    while True:
        users = Counter(row.user for row in rows)
        kept = [row for row in rows if users[row.user] >= 5]
        items = Counter(row.item for row in kept)
        kept = [row for row in kept if items[row.item] >= 5]
        if len(kept) == len(rows):
            break
        rows = kept
    if not rows:
        raise ValueError("the 5-core is empty")
    by_user: dict[str, list[Row]] = {}
    for row in sorted(rows, key=lambda r: (r.user, tie_key(seed, r))):
        by_user.setdefault(row.user, []).append(row)
    splits: dict[str, list[Row]] = {name: [] for name in SPLITS}
    ties = Counter()
    for history in by_user.values():
        times = [row.time for row in history]
        ties["rows_sharing_time_within_user"] += sum(
            Counter(times)[t] > 1 for t in times
        )
        ties["users_tied_train_valid"] += times[-3] == times[-2]
        ties["users_tied_valid_test"] += times[-2] == times[-1]
        splits["train"] += history[:-2]
        splits["valid"].append(history[-2])
        splits["test"].append(history[-1])
    counts.update(
        core_rows=len(rows),
        users=len(splits["test"]),
        items=len({row.item for row in rows}),
        **{name: len(splits[name]) for name in SPLITS},
    )
    return splits, {"counts": counts, "ties": dict(sorted(ties.items()))}


def prepare_leave_last_two(name: str, *, seed: int = 0) -> dict:
    """Write split files and manifest.json for ``name``; never overwrite."""
    entry = DATASETS[name]
    directory = data_root() / entry.directory
    if directory.exists():
        raise FileExistsError(
            f"{directory} exists; prepared versions are not overwritten"
        )
    splits, statistics = leave_last_two(_raw_records(entry), seed)
    staging = directory.with_name(f"{directory.name}.partial-{os.getpid()}")
    staging.mkdir(parents=True)
    files = {}
    for split, rows in splits.items():
        path = staging / f"{split}.tsv"
        with path.open("w", encoding="utf-8", newline="\n") as file:
            file.write(HEADER)
            file.writelines(
                f"{r.user}\t{r.item}\t{r.time}\t{r.review_id}\n" for r in rows
            )
        files[path.name] = sha256(path)
    manifest = {
        "dataset": name,
        "protocol": PROTOCOL_ID,
        "rules": list(RULES),
        "seed": seed,
        "raw": {"path": entry.raw, "sha256": entry.raw_sha256},
        **statistics,
        "files": files,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(directory)
    return manifest


def chronological_split(records, seed: int = 0) -> tuple[dict[str, list[Row]], dict]:
    """Chronological split: train < 2012, valid in 2012 (warm users & items), empty test."""
    latest: dict[tuple[str, str], tuple[Row, str]] = {}
    n_raw = 0
    n_blank = 0
    for rid, record in records:
        n_raw += 1
        text = record.get("reviewText") or ""
        if not text.strip():
            n_blank += 1
            continue
        row = Row(
            record["reviewerID"], record["asin"], int(record["unixReviewTime"]), rid
        )
        kept = latest.get((row.user, row.item))
        if kept is None or (row.time, text) > (kept[0].time, kept[1]):
            latest[(row.user, row.item)] = (row, text)
    rows: list[Row] = []
    seen: set[tuple[str, str]] = set()
    for row, text in sorted(
        latest.values(), key=lambda p: (p[0].user, tie_key(seed, p[0]))
    ):
        normalized = normalize_text(text)
        if normalized and (row.user, normalized) in seen:
            continue
        if normalized:
            seen.add((row.user, normalized))
        rows.append(row)

    train = [r for r in rows if r.time < CUTOFF_2012]
    train_users = {r.user for r in train}
    train_items = {r.item for r in train}
    valid_all_2012 = [r for r in rows if CUTOFF_2012 <= r.time < CUTOFF_2013]
    valid = [r for r in valid_all_2012 if r.user in train_users and r.item in train_items]
    splits = {
        "train": sorted(train, key=lambda r: (r.user, tie_key(seed, r))),
        "valid": sorted(valid, key=lambda r: (r.user, tie_key(seed, r))),
        "test": [],
    }
    counts = {
        "raw_rows": n_raw,
        "blank_skipped": n_blank,
        "unique_pairs": len(latest),
        "text_dedup_rows": len(rows),
        "train": len(train),
        "train_users": len(train_users),
        "train_items": len(train_items),
        "valid_all_2012": len(valid_all_2012),
        "valid": len(valid),
        "valid_users": len({r.user for r in valid}),
        "valid_items": len({r.item for r in valid}),
        "test": 0,
    }
    return splits, {"counts": counts}


def prepare_chronological_split(name: str, *, seed: int = 0) -> dict:
    """Write chronological split files and manifest.json for ``name``; never overwrite."""
    entry = DATASETS[name]
    directory = data_root() / entry.directory
    if directory.exists():
        raise FileExistsError(
            f"{directory} exists; prepared versions are not overwritten"
        )
    splits, statistics = chronological_split(_raw_records(entry), seed)
    staging = directory.with_name(f"{directory.name}.partial-{os.getpid()}")
    staging.mkdir(parents=True)
    files = {}
    for split, rows in splits.items():
        path = staging / f"{split}.tsv"
        with path.open("w", encoding="utf-8", newline="\n") as file:
            file.write(HEADER)
            file.writelines(
                f"{r.user}\t{r.item}\t{r.time}\t{r.review_id}\n" for r in rows
            )
        files[path.name] = sha256(path)
    manifest = {
        "dataset": name,
        "protocol": CHRONO_PROTOCOL_ID,
        "rules": list(CHRONO_RULES),
        "seed": seed,
        "raw": {"path": entry.raw, "sha256": entry.raw_sha256},
        **statistics,
        "files": files,
    }
    (staging / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    staging.rename(directory)
    return manifest


def check_chronological(parts: dict[str, tuple[Row, ...]]) -> None:
    rows = [row for split in SPLITS for row in parts[split]]
    if len({(r.user, r.item) for r in rows}) != len(rows):
        raise ValueError("a (user, item) pair occurs more than once")
    if len({r.review_id for r in rows}) != len(rows):
        raise ValueError("a review_id occurs more than once")
    train_users = {r.user for r in parts["train"]}
    train_items = {r.item for r in parts["train"]}
    if any(r.time >= CUTOFF_2012 for r in parts["train"]):
        raise ValueError("train rows must precede 2012-01-01 UTC")
    if any(not (CUTOFF_2012 <= r.time < CUTOFF_2013) for r in parts["valid"]):
        raise ValueError("valid rows must fall in 2012 UTC")
    if any(r.user not in train_users or r.item not in train_items for r in parts["valid"]):
        raise ValueError("valid rows must be warm users and warm items from train")


def load_split(name: str) -> Split:
    """Verified split; rows grouped by user (sorted tokens), each user in protocol order."""
    entry = DATASETS[name]
    directory = data_root() / entry.directory
    if entry.manifest_sha256 is None:
        raise ValueError(
            f"{name} has no pinned manifest; prepare it and pin the sha256"
        )
    if not (directory / "manifest.json").exists():
        raise FileNotFoundError(
            f"{directory / 'manifest.json'} not found: set $RECSYSUP_DATA to the "
            f"data root (now {data_root()}) or run `recsysup prepare-split {name}`"
        )
    if sha256(directory / "manifest.json") != entry.manifest_sha256:
        raise ValueError(f"{name}: manifest.json differs from the pinned sha256")
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset"] != name or manifest["raw"]["sha256"] != entry.raw_sha256:
        raise ValueError(f"{name}: manifest belongs to other data")
    if set(manifest["files"]) != {f"{s}.tsv" for s in SPLITS}:
        raise ValueError(f"{name}: manifest lists unexpected files")
    parts = {}
    for split in SPLITS:
        path = directory / f"{split}.tsv"
        if sha256(path) != manifest["files"][path.name]:
            raise ValueError(f"{name}: {path.name} differs from the manifest")
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        if lines[0] != HEADER:
            raise ValueError(f"{name}: bad header in {path.name}")
        parts[split] = tuple(
            Row(u, i, int(t), r)
            for u, i, t, r in (x.rstrip("\n").split("\t") for x in lines[1:])
        )
    if manifest.get("protocol") == CHRONO_PROTOCOL_ID:
        check_chronological(parts)
    else:
        check_leave_last_two(parts)
    return Split(
        name, entry.manifest_sha256, parts["train"], parts["valid"], parts["test"]
    )


def check_leave_last_two(parts: dict[str, tuple[Row, ...]]) -> None:
    rows = [row for split in SPLITS for row in parts[split]]
    if len({(r.user, r.item) for r in rows}) != len(rows):
        raise ValueError("a (user, item) pair occurs more than once")
    if len({r.review_id for r in rows}) != len(rows):
        raise ValueError("a review_id occurs more than once")
    last_train: dict[str, int] = {}
    for row in parts["train"]:
        last_train[row.user] = max(row.time, last_train.get(row.user, row.time))
    for held_out in ("valid", "test"):
        users = [row.user for row in parts[held_out]]
        if len(set(users)) != len(users) or set(users) != set(last_train):
            raise ValueError(
                f"every user needs exactly one {held_out} row and train rows"
            )
    valid = {row.user: row.time for row in parts["valid"]}
    if any(not last_train[r.user] <= valid[r.user] <= r.time for r in parts["test"]):
        raise ValueError("held-out rows must not precede earlier splits")
