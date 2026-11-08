import gzip
import json
from pathlib import Path

import pytest

from recsysup.data.amazon_magazine import (
    Review,
    build_units,
    iterative_core,
    latest_per_pair,
    normalize_text,
    prepare,
    split_sizes,
    temporal_split,
)


def test_latest_per_pair_keeps_latest_row() -> None:
    rows = [
        Review("u", "i", 1, "old"),
        Review("u", "i", 5, "new"),
        Review("u", "j", 2, ""),
    ]
    kept = latest_per_pair(rows)
    assert {(r.item, r.text) for r in kept} == {("i", "new"), ("j", "")}


def test_normalize_text() -> None:
    assert normalize_text("  Great   MAG!!\nLoved_it. ") == "great mag loved it"


def test_units_group_same_text_and_keep_empty_text_separate() -> None:
    rows = [
        Review("u", "a", 1, "Great magazine!"),
        Review("u", "b", 3, "great magazine"),
        Review("u", "c", 2, ""),
        Review("u", "d", 2, "  "),
        Review("v", "a", 1, "Great magazine!"),
    ]
    units = build_units(rows)
    u_units = [unit for unit in units if unit.user == "u"]
    assert len(u_units) == 3
    grouped = next(unit for unit in u_units if len(unit.rows) == 2)
    assert {r.item for r in grouped.rows} == {"a", "b"}
    assert grouped.time == 3
    assert len([unit for unit in units if unit.user == "v"]) == 1


def _user_rows(user: str, items: list[str], text: str | None = None) -> list[Review]:
    return [
        Review(user, item, t, text if text is not None else f"{user} {item}")
        for t, item in enumerate(items)
    ]


def test_iterative_core_cascades() -> None:
    items = ["a", "b", "c", "d", "e"]
    core_users = [f"u{k}" for k in range(1, 7)]
    rows = []
    for user in core_users:
        rows += _user_rows(user, items)
    rows += [Review(u, "f", 9, f"{u} f") for u in ["u1", "u2", "u3"]]
    # u7: 5 interactions with one copied text = 1 unit, so it is removed. Item "f"
    # then has 4 interactions and is removed, so u8 drops to 4 units and is removed.
    rows += _user_rows("u7", ["a", "b", "c", "d", "f"], text="same text")
    rows += _user_rows("u8", ["a", "b", "c", "d", "f"])
    kept, steps = iterative_core(rows)
    assert {r.user for r in kept} == set(core_users)
    assert {r.item for r in kept} == set(items)
    assert [s["users"] for s in steps[:3]] == [7, 7, 6]
    assert steps[-1]["interactions"] == steps[-2]["interactions"] == 30


@pytest.mark.parametrize(
    ("n", "expected"),
    [(3, (1, 1)), (5, (1, 1)), (10, (1, 1)), (20, (2, 1)), (23, (2, 2))],
)
def test_split_sizes(n: int, expected: tuple[int, int]) -> None:
    assert split_sizes(n) == expected


def test_temporal_split_is_per_user_and_keeps_units_together() -> None:
    rows = _user_rows("u", [f"i{k}" for k in range(20)])
    rows += [Review("u", "x", 100, "Copied"), Review("u", "y", 50, "copied!")]
    splits = temporal_split(rows)
    # 21 units: test 2 latest (copied unit at t=100, then i19), validation 1 (i18).
    assert {r.item for r in splits["test"]} == {"x", "y", "i19"}
    assert {r.item for r in splits["valid"]} == {"i18"}
    assert len(splits["train"]) == 18


def test_temporal_split_tie_break_is_seeded() -> None:
    rows = [Review("u", f"i{k}", 0, f"t{k}") for k in range(10)]
    first = temporal_split(rows, seed=0)
    assert temporal_split(rows, seed=0) == first
    seeds = {
        tuple(r.item for r in temporal_split(rows, seed=s)["test"]) for s in range(20)
    }
    assert len(seeds) > 1


def test_prepare_refuses_to_overwrite(tmp_path: Path) -> None:
    raw = tmp_path / "raw.json.gz"
    records = [
        {
            "reviewerID": f"u{u}",
            "asin": f"i{i}",
            "unixReviewTime": u * 10 + i,
            "reviewText": f"u{u} i{i}",
        }
        for u in range(6)
        for i in range(6)
    ]
    with gzip.open(raw, "wt", encoding="utf-8") as file:
        file.writelines(json.dumps(record) + "\n" for record in records)
    out = tmp_path / "amazon-magazine-v1"
    manifest = prepare(raw, out, code_version={"commit": "test", "dirty": True})
    assert manifest["splits"]["test"]["interactions"] == 6
    header = (out / "amazon-magazine-v1.train.inter").read_text().splitlines()[0]
    assert header == "user_id:token\titem_id:token\ttimestamp:float"
    with pytest.raises(FileExistsError):
        prepare(raw, out, code_version={})
