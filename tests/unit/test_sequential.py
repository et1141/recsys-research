import gzip
import json

import pytest

from recsysup.data.amazon_magazine import Review, normalize_text
from recsysup.data.sequential import chronological_rows, prepare_sequential


def records():
    return [
        Review(f"u{u}", f"i{i}", i // 2, f"unique text user{u} item{i}")
        for u in range(6)
        for i in range(7)
    ]


def test_earliest_text_survives_without_moving_old_rows_to_future():
    rows = records()
    rows[1] = Review("u0", "i1", 0, "SAME!")
    rows[4] = Review("u0", "i4", 2, "same")
    kept, _ = chronological_rows(rows)
    assert ("u0", "i1") in {(r.user, r.item) for r in kept}
    assert ("u0", "i4") not in {(r.user, r.item) for r in kept}
    # Both tied-time interactions survive; ordering is explicit, not timestamp thinning.
    assert [(r.item, r.time) for r in kept if r.user == "u1"][:2] == [
        ("i0", 0),
        ("i1", 0),
    ]


def test_latest_pair_policy_precedes_text_dedup():
    kept, _ = chronological_rows(
        records() + [Review("u0", "i0", 10, "latest distinct")]
    )
    assert [(r.time, r.text) for r in kept if r.user == "u0" and r.item == "i0"] == [
        (10, "latest distinct")
    ]


def test_prepared_split_roundtrip_and_hash_guard(tmp_path):
    raw = tmp_path / "raw.gz"
    with gzip.open(raw, "wt", encoding="utf-8") as stream:
        for r in records():
            stream.write(
                json.dumps(
                    {
                        "reviewerID": r.user,
                        "asin": r.item,
                        "unixReviewTime": r.time,
                        "reviewText": r.text,
                    }
                )
                + "\n"
            )
    directory = tmp_path / "prepared"
    benchmark = prepare_sequential(raw, directory)
    again = prepare_sequential(raw, directory)
    assert benchmark.manifest_sha256 == again.manifest_sha256
    assert benchmark.train == again.train
    assert list(benchmark.train.values()) == [[1, 2, 3, 4, 5]] * 6
    assert list(benchmark.valid.values()) == [6] * 6
    assert list(benchmark.test.values()) == [7] * 6
    assert benchmark.manifest["counts"]["retained_rows"] == 42
    # Retained exact-pair profiles cannot contain normalized held-out texts.
    for u in range(6):
        texts = [normalize_text(r.text) for r in records() if r.user == f"u{u}"]
        assert not set(texts[:-2]) & set(texts[-2:])
    with (directory / "train.inter").open("a") as stream:
        stream.write("corruption")
    with pytest.raises(ValueError, match="checksum"):
        prepare_sequential(raw, directory)
