"""Global-mean baseline: predict the mean training rating for every pair.

Input: `<dataset_path>/train.csv` and `<dataset_path>/test.csv`, each with a
header row and a `rating` column. Other columns are ignored.
"""

import csv
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from recsysup.evaluation.rating import mae, rmse
from recsysup.training.config import RunConfig


def train(config: RunConfig, root: Path) -> dict[str, float]:
    if config.model.params:
        raise ValueError(
            "global-mean takes no parameters, got: "
            + ", ".join(sorted(config.model.params))
        )
    data_dir = root / config.dataset_path
    train_ratings = _read_ratings(data_dir / "train.csv")
    test_ratings = _read_ratings(data_dir / "test.csv")

    mean = float(np.mean(train_ratings))
    predictions = np.full(test_ratings.shape, mean)
    return {
        "test/rmse": rmse(test_ratings, predictions),
        "test/mae": mae(test_ratings, predictions),
    }


def _read_ratings(path: Path) -> NDArray[np.float64]:
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or "rating" not in reader.fieldnames:
            raise ValueError(f"{path} has no 'rating' column")
        ratings = np.array([float(row["rating"]) for row in reader])
    if ratings.size == 0:
        raise ValueError(f"{path} contains no ratings")
    if not np.all(np.isfinite(ratings)):
        raise ValueError(f"{path} contains non-finite ratings")
    return ratings
