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
SPLITS = ("train", "valid", "test")
HEADER = "user\titem\ttime\treview_id\n"


FORMATS = ("amazon-2018", "amazon-2023")


def rules(core: int, fmt: str = "amazon-2018", min_words: int = 0) -> tuple[str, ...]:
    prefix = (
        ("amazon-2023 fields: user_id, parent_asin, timestamp // 1000 (seconds), text",)
        if fmt == "amazon-2023"
        else ()
    )
    word_rule = (
        (f"keep rows with >= {min_words} normalized words",) if min_words > 0 else ()
    )
    return (
        *prefix,
        "review_id = 0-based line index of the raw file",
        "latest row per (user, item); equal times keep the larger text, then the first line",
        *word_rule,
        "drop a user's later rows whose normalized non-empty text repeats an earlier row",
        f"iterative {core}-core on rows: users >= {core}, items >= {core}",
        "order each user's rows by (time, sha256(f'{seed}|{user}|{item}'))",
        "last row = test, second-to-last = valid, rest = train",
    )


def _extract_fields(record: dict, fmt: str) -> tuple[str, str, int, str]:
    if fmt == "amazon-2018":
        return (
            record["reviewerID"],
            record["asin"],
            int(record["unixReviewTime"]),
            record.get("reviewText") or "",
        )
    if fmt == "amazon-2023":
        return (
            record["user_id"],
            record["parent_asin"],
            int(record["timestamp"]) // 1000,
            record.get("text") or "",
        )
    raise ValueError(f"unknown dataset format {fmt!r}")


@dataclass(frozen=True)
class DatasetEntry:
    name: str
    directory: str  # relative to data_root(); split files and manifest.json
    raw: str  # relative to data_root()
    raw_sha256: str
    manifest_sha256: str | None  # None: not prepared yet, load_split refuses
    store_dataset: str  # extraction-store `reviews.dataset` value
    feature_tables: dict[str, str]  # name -> sha256 of <directory>/features/<name>.npz
    core: int = 5  # iterative k-core on users and items
    format: str = "amazon-2018"  # raw JSONL schema: amazon-2018 | amazon-2023
    min_words: int = 0  # minimum normalized words per review (0 = no filter)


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
    "books-2018-l2o-v1": DatasetEntry(
        name="books-2018-l2o-v1",
        directory="processed/books-2018-l2o-v1",
        raw="raw/amazon-2018/Books_5_sample_014.json.gz",
        raw_sha256="f56de8bfed3950c2d01ef2fdb487457d988cca7423474db07cd1e1f56c0879c9",
        manifest_sha256="85c7f770399bf967952491e47f0797670142570f9c74fb771df1c53032c8cf87",
        store_dataset="amazon-books-014-reviews-v1",
        feature_tables={},
        core=10,
    ),
    "books-2023-rich5-l2o-v1": DatasetEntry(
        name="books-2023-rich5-l2o-v1",
        directory="processed/books-2023-rich5-l2o-v1",
        raw="raw/amazon-2023/Books_sample_019.jsonl.gz",
        raw_sha256="bf0d9e5f3eab21ff2ff3bdce02cfd95ddced800948bc8892b5890112c31ad542",
        manifest_sha256="af4a30a196e7ebbab787431521c38d24aaae258d469c80239f032186a2d3bec6",
        store_dataset="amazon-books-2023-rich5-019-reviews-v1",
        feature_tables={},
        core=5,
        format="amazon-2023",
        min_words=50,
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
    if entry.format not in FORMATS:
        raise ValueError(f"unknown dataset format {entry.format!r}")
    text_key = "text" if entry.format == "amazon-2023" else "reviewText"
    texts = {
        rid: record.get(text_key) or ""
        for rid, record in _raw_records(entry)
        if rid in review_ids
    }
    if len(texts) != len(review_ids):
        raise KeyError(
            f"{len(review_ids) - len(texts)} review_ids are not in the raw file"
        )
    return texts


def user_sampled(user: str, salt: str, fraction: float) -> bool:
    """Seeded, order-free user sample: sha256(f'{salt}|{user}') below ``fraction``."""
    digest = hashlib.sha256(f"{salt}|{user}".encode()).hexdigest()
    return int(digest[:15], 16) < fraction * 16**15


def sample_users(
    source: Path,
    target: Path,
    *,
    fraction: float,
    salt: str,
    user_key: str = "reviewerID",
) -> dict:
    """Copy every raw line of the sampled users, in source order, to ``target``.

    Writes a byte-reproducible gzip (mtime 0, no name) and ``<target>.json``
    with the provenance; never overwrites.
    """
    source, target = Path(source), Path(target)
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    sidecar = target.with_name(target.name + ".json")
    if target.exists() or sidecar.exists():
        raise FileExistsError(f"{target} exists; samples are not overwritten")
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = target.with_name(f"{target.name}.partial-{os.getpid()}")
    counts = {"source_rows": 0, "rows": 0}
    users: set[str] = set()
    try:
        with (
            gzip.open(source, "rb") as lines,
            staging.open("wb") as raw,
            gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as out,
        ):
            for line in lines:
                counts["source_rows"] += 1
                user = json.loads(line)[user_key]
                if user_sampled(user, salt, fraction):
                    users.add(user)
                    counts["rows"] += 1
                    out.write(line)
        staging.rename(target)
    except BaseException:
        staging.unlink(missing_ok=True)
        raise
    provenance = {
        "source": source.name,
        "source_sha256": sha256(source),
        "sampling": "every row of users with int(sha256(f'{salt}|{user}')[:15], 16) "
        "< fraction * 16**15",
        "user_key": user_key,
        "salt": salt,
        "fraction": fraction,
        **counts,
        "users": len(users),
        "sha256": sha256(target),
    }
    sidecar.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return provenance


def tie_key(seed: int, row: Row) -> tuple[int, str]:
    return row.time, hashlib.sha256(
        f"{seed}|{row.user}|{row.item}".encode()
    ).hexdigest()


def leave_last_two(
    records, seed: int, core: int = 5, fmt: str = "amazon-2018", min_words: int = 0
) -> tuple[dict[str, list[Row]], dict]:
    """Apply the protocol rules to (review_id, raw record) pairs."""
    if core < 3:
        raise ValueError("core must be >= 3 (leave-last-two needs train, valid, test)")
    if fmt not in FORMATS:
        raise ValueError(f"unknown dataset format {fmt!r}")
    if min_words < 0:
        raise ValueError("min_words must be >= 0")
    latest: dict[tuple[str, str], tuple[Row, str]] = {}
    n_raw = 0
    for rid, record in records:
        n_raw += 1
        user, item, time_sec, text = _extract_fields(record, fmt)
        row = Row(user, item, time_sec, rid)
        kept = latest.get((row.user, row.item))
        if kept is None or (row.time, text) > (kept[0].time, kept[1]):
            latest[(row.user, row.item)] = (row, text)
    pairs = sorted(latest.values(), key=lambda p: (p[0].user, tie_key(seed, p[0])))
    if min_words > 0:
        pairs = [
            (row, text)
            for row, text in pairs
            if len(normalize_text(text).split()) >= min_words
        ]
    n_min_words = len(pairs)
    rows, seen = [], set()
    for row, text in pairs:
        normalized = normalize_text(text)
        if normalized and (row.user, normalized) in seen:
            continue
        if normalized:
            seen.add((row.user, normalized))
        rows.append(row)
    counts = {
        "raw_rows": n_raw,
        "unique_pairs": len(latest),
        **({"min_words_rows": n_min_words} if min_words > 0 else {}),
        "text_dedup_rows": len(rows),
    }
    while True:
        users = Counter(row.user for row in rows)
        kept = [row for row in rows if users[row.user] >= core]
        items = Counter(row.item for row in kept)
        kept = [row for row in kept if items[row.item] >= core]
        if len(kept) == len(rows):
            break
        rows = kept
    if not rows:
        raise ValueError(f"the {core}-core is empty")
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
    splits, statistics = leave_last_two(
        _raw_records(entry), seed, entry.core, entry.format, entry.min_words
    )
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
        "format": entry.format,
        **({"min_words": entry.min_words} if entry.min_words > 0 else {}),
        "rules": list(rules(entry.core, entry.format, entry.min_words)),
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
