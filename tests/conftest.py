"""Shared fixtures: registered toy datasets and small RecBole atomic files."""

import pytest

from recsysup.datasets import DATASETS, DatasetEntry


@pytest.fixture
def toy_datasets(monkeypatch):
    """Register datasets "toy" and "toy-l2o-v1" with a pinned manifest and table "t"."""
    for name in ("toy", "toy-l2o-v1"):
        entry = DatasetEntry(
            name, name, "raw", "r" * 64, "m" * 64, "store", {"t": "f" * 64}
        )
        monkeypatch.setitem(DATASETS, name, entry)


@pytest.fixture
def ranking_data(tmp_path):
    directory = tmp_path / "fixture"
    directory.mkdir()
    rows = {
        "train": [("a", f"i{i}") for i in range(1, 11)]
        + [("b", f"i{i}") for i in range(11, 23)],
        "valid": [("a", "i11"), ("b", "i1")],
        "test": [("a", "cold"), ("b", "i2")],
    }
    for split, pairs in rows.items():
        (directory / f"fixture.{split}.inter").write_text(
            "user_id:token\titem_id:token\n" + "".join(f"{u}\t{i}\n" for u, i in pairs),
            encoding="utf-8",
        )
    return directory
