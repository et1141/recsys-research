"""Leave-last-two preparation and verified loading on a synthetic raw file."""

import dataclasses
import gzip
import hashlib
import json

import pytest

from recsysup import datasets
from recsysup.datasets import (
    DATASETS,
    DatasetEntry,
    load_split,
    prepare_leave_last_two,
    raw_texts,
    sha256,
)

DAY = 86400


def raw_records():
    """7 users x 6 items of a 7-item set, plus rows each rule must remove.

    User k reviews every item except i{k}; rows come in same-day pairs, so the
    last two rows of every user share a day.
    """
    # u1 repeats one text on two same-day rows: the later in protocol order goes.
    texts = {("u1", "i0"): "Great guitar!", ("u1", "i2"): "great  GUITAR"}
    records = []
    for k in range(7):
        items = [f"i{j}" for j in range(7) if j != k]
        for j, item in enumerate(items):
            text = texts.get((f"u{k}", item), f"review {k} {item}")
            records.append((f"u{k}", item, DAY * (j // 2), text))
    records += [
        ("u0", "i1", DAY * 9, "updated"),  # duplicate pair: the later row wins
        ("u2", "i3", DAY, "zzz"),  # duplicate pair, equal time: larger text wins
        ("u7", "i0", 0, "a"),  # u7 has 4 rows: removed
        ("u7", "i2", 0, "b"),
        ("u7", "i3", 0, "c"),
        ("u7", "i4", 0, "d"),
        ("u8", "i0", 0, "e"),  # u8 loses "rare" in the item filter, then itself
        ("u8", "i2", 0, "f"),
        ("u8", "i3", 0, "g"),
        ("u8", "i4", 0, "h"),
        ("u8", "rare", 0, "i"),
        ("u0", "rare", 0, "j"),
        ("u2", "rare", 0, "k"),
    ]
    return records


def write_raw(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as file:
        for user, item, time, text in records:
            record = {"reviewerID": user, "asin": item, "unixReviewTime": time}
            file.write(json.dumps({**record, "reviewText": text}) + "\n")


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """Registered toy dataset under a temporary data root."""
    root = tmp_path / "data"
    write_raw(root / "raw" / "toy.json.gz", raw_records())
    monkeypatch.setenv("RECSYSUP_DATA", str(root))
    entry = DatasetEntry(
        name="toy",
        directory="processed/toy",
        raw="raw/toy.json.gz",
        raw_sha256=sha256(root / "raw" / "toy.json.gz"),
        manifest_sha256=None,
        store_dataset="toy-store",
        feature_tables={},
    )
    monkeypatch.setitem(DATASETS, "toy", entry)
    return root


def pin(root, monkeypatch):
    digest = sha256(root / "processed" / "toy" / "manifest.json")
    monkeypatch.setitem(
        DATASETS, "toy", dataclasses.replace(DATASETS["toy"], manifest_sha256=digest)
    )


def line_of(user, item, text):
    for line, record in enumerate(raw_records()):
        if record[:2] == (user, item) and record[3] == text:
            return str(line)
    raise KeyError((user, item, text))


def hash_key(seed, row):
    return row.time, hashlib.sha256(
        f"{seed}|{row.user}|{row.item}".encode()
    ).hexdigest()


def test_registry_entry():
    entry = DATASETS["instruments-2018-l2o-v1"]
    assert entry.raw == "raw/amazon-2018/Musical_Instruments_5.json.gz"
    assert entry.raw_sha256.startswith("e3ae8a3f")
    assert entry.manifest_sha256.startswith("57c910c6")
    assert entry.store_dataset == "amazon-instruments-009-reviews-v1"
    books = DATASETS["books-2018-l2o-v1"]
    assert books.raw == "raw/amazon-2018/Books_5_sample_014.json.gz"
    assert books.raw_sha256.startswith("f56de8bf")
    assert books.manifest_sha256.startswith("85c7f770")
    assert books.core == 10


def test_rules_dedup_text_and_iterative_core(toy, monkeypatch):
    manifest = prepare_leave_last_two("toy")
    pin(toy, monkeypatch)
    split = load_split("toy")
    rows = {(r.user, r.item): r for r in (*split.train, *split.valid, *split.test)}
    assert {u for u, _ in rows} == {f"u{k}" for k in range(7)}
    assert "rare" not in {i for _, i in rows}
    assert rows["u0", "i1"].review_id == line_of("u0", "i1", "updated")
    assert rows["u2", "i3"].review_id == line_of("u2", "i3", "zzz")
    first, later = sorted(
        [("u1", "i0"), ("u1", "i2")],
        key=lambda p: hashlib.sha256(f"0|{p[0]}|{p[1]}".encode()).hexdigest(),
    )
    assert first in rows and later not in rows
    assert manifest["counts"] == {
        "raw_rows": len(raw_records()),
        "unique_pairs": len(raw_records()) - 2,
        "text_dedup_rows": len(raw_records()) - 3,
        "core_rows": 41,
        "users": 7,
        "items": 7,
        "train": 27,
        "valid": 7,
        "test": 7,
    }
    assert manifest["ties"] == {
        "rows_sharing_time_within_user": 38,
        "users_tied_train_valid": 1,
        "users_tied_valid_test": 6,
    }
    assert manifest["seed"] == 0 and manifest["raw"]["sha256"] == sha256(
        toy / "raw" / "toy.json.gz"
    )


def test_order_uses_time_then_seeded_hash(toy, monkeypatch):
    prepare_leave_last_two("toy", seed=3)
    pin(toy, monkeypatch)
    split = load_split("toy")
    for user in {r.user for r in split.test}:
        history = [r for part in (split.train, split.valid, split.test) for r in part]
        history = [r for r in history if r.user == user]
        assert history == sorted(history, key=lambda r: hash_key(3, r))
    assert [r.user for r in split.train] == sorted(r.user for r in split.train)


def test_prepare_is_deterministic_and_refuses_overwrite(toy, tmp_path, monkeypatch):
    first = prepare_leave_last_two("toy")
    with pytest.raises(FileExistsError):
        prepare_leave_last_two("toy")
    other = tmp_path / "other"
    write_raw(other / "raw" / "toy.json.gz", raw_records())
    monkeypatch.setenv("RECSYSUP_DATA", str(other))
    assert prepare_leave_last_two("toy") == first
    for name in ("train.tsv", "valid.tsv", "test.tsv", "manifest.json"):
        a = (toy / "processed" / "toy" / name).read_bytes()
        assert a == (other / "processed" / "toy" / name).read_bytes()
    reseeded = tmp_path / "reseeded"
    write_raw(reseeded / "raw" / "toy.json.gz", raw_records())
    monkeypatch.setenv("RECSYSUP_DATA", str(reseeded))
    assert prepare_leave_last_two("toy", seed=1)["files"] != first["files"]


def test_prepare_refuses_changed_raw(toy):
    write_raw(toy / "raw" / "toy.json.gz", raw_records()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        prepare_leave_last_two("toy")


def test_load_split_detects_tampering(toy, monkeypatch):
    with pytest.raises(ValueError, match="no pinned manifest"):
        load_split("toy")
    prepare_leave_last_two("toy")
    pin(toy, monkeypatch)
    split = load_split("toy")
    assert split.manifest_sha256 == DATASETS["toy"].manifest_sha256
    train = toy / "processed" / "toy" / "train.tsv"
    original = train.read_text(encoding="utf-8")
    train.write_text(original.replace("\t0\t", "\t1\t", 1), encoding="utf-8")
    with pytest.raises(ValueError, match="train.tsv differs"):
        load_split("toy")
    train.write_text(original, encoding="utf-8")
    manifest = toy / "processed" / "toy" / "manifest.json"
    manifest.write_text(manifest.read_text() + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="manifest.json differs"):
        load_split("toy")


def test_missing_split_names_data_root_and_prepare(toy, monkeypatch):
    monkeypatch.setitem(
        DATASETS, "toy", dataclasses.replace(DATASETS["toy"], manifest_sha256="x")
    )
    with pytest.raises(FileNotFoundError, match=r"\$RECSYSUP_DATA.*prepare-split toy"):
        load_split("toy")


def test_split_shape_and_stages(toy, monkeypatch):
    prepare_leave_last_two("toy")
    pin(toy, monkeypatch)
    split = load_split("toy")
    test_ids = {r.review_id for r in split.test}
    stage1 = split.stage(1)
    assert stage1.targets == split.valid
    assert not test_ids & {r.review_id for r in (*stage1.train, *stage1.targets)}
    stage2 = split.stage(2)
    assert stage2.targets == split.test
    assert set(stage2.train) == set(split.train) | set(split.valid)


def test_raw_texts_reads_lines_by_review_id(toy, monkeypatch):
    prepare_leave_last_two("toy")
    entry = DATASETS["toy"]
    wanted = {line_of("u0", "i1", "updated"), line_of("u2", "i3", "zzz")}
    assert raw_texts(entry, wanted) == {
        line_of("u0", "i1", "updated"): "updated",
        line_of("u2", "i3", "zzz"): "zzz",
    }
    with pytest.raises(KeyError):
        raw_texts(entry, {"999999"})


def test_check_rejects_overlapping_or_misordered_rows():
    row = datasets.Row
    good = {
        "train": (row("u", "a", 1, "0"), row("u", "b", 2, "1")),
        "valid": (row("u", "c", 3, "2"),),
        "test": (row("u", "d", 3, "3"),),
    }
    datasets.check_leave_last_two(good)
    with pytest.raises(ValueError, match="more than once"):
        datasets.check_leave_last_two({**good, "test": (row("u", "a", 4, "3"),)})
    with pytest.raises(ValueError, match="precede"):
        datasets.check_leave_last_two({**good, "test": (row("u", "d", 2, "3"),)})


def test_user_sampled_and_sample_users(tmp_path):
    src = tmp_path / "src.json.gz"
    write_raw(src, raw_records())
    assert datasets.user_sampled("u0", "s", 0.5) == datasets.user_sampled(
        "u0", "s", 0.5
    )
    assert datasets.user_sampled("u0", "s", 1.0) is True
    assert datasets.user_sampled("u0", "s", 0.0) is False

    out1 = tmp_path / "sub" / "a.json.gz"
    out2 = tmp_path / "sub" / "b.json.gz"
    p1 = datasets.sample_users(src, out1, fraction=0.5, salt="test-salt")
    p2 = datasets.sample_users(src, out2, fraction=0.5, salt="test-salt")
    assert out1.read_bytes() == out2.read_bytes()
    assert p1["sha256"] == p2["sha256"] == sha256(out1)
    assert p1["source_sha256"] == sha256(src)
    assert p1["rows"] > 0 and p1["users"] > 0
    assert (tmp_path / "sub" / "a.json.gz.json").exists()

    with pytest.raises(FileExistsError):
        datasets.sample_users(src, out1, fraction=0.5, salt="test-salt")
    with pytest.raises(ValueError, match="fraction"):
        datasets.sample_users(src, tmp_path / "bad.json.gz", fraction=0.0, salt="x")

    # 0-row sample still includes the "rows" key.
    empty_out = tmp_path / "empty.json.gz"
    p0 = datasets.sample_users(src, empty_out, fraction=1e-12, salt="zero-salt")
    assert p0["rows"] == 0 and p0["users"] == 0

    # Corrupt stream cleans up its .partial staging file.
    bad_src = tmp_path / "corrupt.json.gz"
    with gzip.open(bad_src, "wt", encoding="utf-8") as f:
        f.write("{not json\n")
    bad_out = tmp_path / "corrupt_out.json.gz"
    with pytest.raises(json.JSONDecodeError):
        datasets.sample_users(bad_src, bad_out, fraction=0.5, salt="s")
    assert not list(tmp_path.glob("corrupt_out.json.gz*"))


def test_core_parameter_and_validation(tmp_path, monkeypatch):
    root = tmp_path / "data"
    # 7 users x 6 items (every user & item has degree 6), plus u9 with 5 rows.
    recs = [
        (f"u{u}", f"i{i}", DAY * i, f"r {u} {i}")
        for u in range(7)
        for i in range(7)
        if u != i
    ] + [("u9", f"i{i}", DAY * i, f"r 9 {i}") for i in range(5)]
    write_raw(root / "raw" / "c6.json.gz", recs)
    monkeypatch.setenv("RECSYSUP_DATA", str(root))
    entry = DatasetEntry(
        name="c6",
        directory="processed/c6",
        raw="raw/c6.json.gz",
        raw_sha256=sha256(root / "raw" / "c6.json.gz"),
        manifest_sha256=None,
        store_dataset="c6-store",
        feature_tables={},
        core=6,
    )
    monkeypatch.setitem(DATASETS, "c6", entry)
    manifest = prepare_leave_last_two("c6")
    assert "iterative 6-core on rows: users >= 6, items >= 6" in manifest["rules"]
    assert manifest["counts"]["users"] == 7  # u9 (5 rows) dropped
    with pytest.raises(ValueError, match="core must be >= 3"):
        datasets.leave_last_two([], seed=0, core=2)


def test_amazon_2023_format_split_texts_and_sampling(tmp_path, monkeypatch):
    root = tmp_path / "data"
    raw_path = root / "raw" / "books23.jsonl.gz"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    # 6 users x 5 items (each user & item has degree 5); timestamps in milliseconds.
    rows_23 = []
    for u in range(6):
        for i in range(6):
            if u == i:
                continue
            rows_23.append(
                {
                    "user_id": f"U{u}",
                    "parent_asin": f"P{i}",
                    "asin": f"A{i}",
                    "timestamp": (1_700_000_000 + i * 3600) * 1000 + 456,
                    "text": f"book review {u} {i}",
                }
            )
    # Duplicate (U0, P1) with newer ms timestamp should win.
    rows_23.append(
        {
            "user_id": "U0",
            "parent_asin": "P1",
            "asin": "A1",
            "timestamp": (1_700_000_000 + 99 * 3600) * 1000 + 999,
            "text": "updated 2023 review",
        }
    )
    with gzip.open(raw_path, "wt", encoding="utf-8") as f:
        for r in rows_23:
            f.write(json.dumps(r) + "\n")

    monkeypatch.setenv("RECSYSUP_DATA", str(root))
    entry = DatasetEntry(
        name="books23-toy",
        directory="processed/books23-toy",
        raw="raw/books23.jsonl.gz",
        raw_sha256=sha256(raw_path),
        manifest_sha256=None,
        store_dataset="books23-store",
        feature_tables={},
        core=5,
        format="amazon-2023",
    )
    monkeypatch.setitem(DATASETS, "books23-toy", entry)
    manifest = prepare_leave_last_two("books23-toy")
    assert manifest["format"] == "amazon-2023"
    assert manifest["counts"]["users"] == 6
    assert manifest["counts"]["items"] == 6
    assert manifest["counts"]["core_rows"] == 30
    assert manifest["ties"]["users_tied_valid_test"] == 0

    digest = sha256(root / "processed" / "books23-toy" / "manifest.json")
    monkeypatch.setitem(
        DATASETS,
        "books23-toy",
        dataclasses.replace(entry, manifest_sha256=digest),
    )
    split = load_split("books23-toy")
    all_rows = {(r.user, r.item): r for r in (*split.train, *split.valid, *split.test)}
    # Timestamp converted from ms to seconds.
    assert all_rows["U0", "P1"].time == 1_700_000_000 + 99 * 3600
    assert all_rows["U0", "P1"].review_id == str(len(rows_23) - 1)
    assert raw_texts(DATASETS["books23-toy"], {all_rows["U0", "P1"].review_id}) == {
        all_rows["U0", "P1"].review_id: "updated 2023 review"
    }

    # sample_users with user_key="user_id"
    sampled = tmp_path / "sampled23.jsonl.gz"
    prov = datasets.sample_users(
        raw_path, sampled, fraction=1.0, salt="s23", user_key="user_id"
    )
    assert prov["user_key"] == "user_id"
    assert prov["users"] == 6 and prov["rows"] == len(rows_23)

    with pytest.raises(ValueError, match="unknown dataset format"):
        datasets.leave_last_two([], seed=0, fmt="amazon-1999")


def test_min_words_filter_before_core(tmp_path, monkeypatch):
    root = tmp_path / "data"
    raw_path = root / "raw" / "rich.jsonl.gz"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    long_text = " ".join(f"word{k}" for k in range(12))
    rows = []
    # 6 users x 5 items with >= 10 words, plus u6 with short 2-word reviews.
    for u in range(6):
        for i in range(6):
            if u == i:
                continue
            rows.append(
                {
                    "user_id": f"U{u}",
                    "parent_asin": f"P{i}",
                    "timestamp": (1_700_000_000 + i * 60) * 1000,
                    "text": f"{long_text} u{u} i{i}",
                }
            )
    for i in range(5):
        rows.append(
            {
                "user_id": "U6",
                "parent_asin": f"P{i}",
                "timestamp": (1_700_000_000 + i * 60) * 1000,
                "text": "too short",
            }
        )
    with gzip.open(raw_path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    monkeypatch.setenv("RECSYSUP_DATA", str(root))
    entry = DatasetEntry(
        name="rich-toy",
        directory="processed/rich-toy",
        raw="raw/rich.jsonl.gz",
        raw_sha256=sha256(raw_path),
        manifest_sha256=None,
        store_dataset="rich-store",
        feature_tables={},
        core=5,
        format="amazon-2023",
        min_words=10,
    )
    monkeypatch.setitem(DATASETS, "rich-toy", entry)
    manifest = prepare_leave_last_two("rich-toy")
    assert manifest["min_words"] == 10
    assert "keep rows with >= 10 normalized words" in manifest["rules"]
    assert manifest["counts"]["min_words_rows"] == 30
    assert manifest["counts"]["users"] == 6  # U6 dropped by min_words before core
    with pytest.raises(ValueError, match="min_words must be >= 0"):
        datasets.leave_last_two([], seed=0, min_words=-1)
