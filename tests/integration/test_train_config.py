"""End-to-end tests of `recsysup train-config` on a synthetic fixture.

Outputs go to a temporary directory. W&B is disabled; no credentials or
network are needed.
"""

import json
import math
import re
from pathlib import Path

import pytest
import torch

from recsysup import cli
from recsysup.training.config import config_hash

REPO_ROOT = Path(__file__).parents[2]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "synthetic_ranking" / "config.toml"


@pytest.fixture(autouse=True)
def _run_from_repository_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)


def train(config: Path, output_root: Path, *extra: str) -> int:
    return cli.main(
        ["train-config", str(config), "--output-root", str(output_root), *extra]
    )


def run_dirs(output_root: Path) -> list[Path]:
    artifacts = output_root / "000-synthetic-fixture" / "artifacts"
    return sorted(p for p in artifacts.iterdir() if p.is_dir())


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_development_run_writes_config_metrics_and_provenance(tmp_path: Path) -> None:
    assert train(FIXTURE, tmp_path, "--mode", "development", "--wandb", "disabled") == 0

    [run_dir] = run_dirs(tmp_path)
    config = read_json(run_dir / "config.json")
    metrics = read_json(run_dir / "metrics.json")
    run = read_json(run_dir / "run.json")

    assert config["config_hash"] == config_hash(config["config"])
    assert config["config"]["protocol_id"] == "synthetic-fixture"
    assert config["config"]["protocol_version"] == "2-recbole"
    assert config["config"]["model"]["name"] == "BPR"
    assert set(metrics) == {
        f"{split}/{metric}@{k}"
        for split in ("valid", "test")
        for metric in ("ndcg", "recall", "hit", "mrr")
        for k in (1, 3)
    }
    assert all(0 <= value <= 1 for value in metrics.values())
    assert (run_dir / "best.pt").is_file()
    native = read_json(run_dir / "recbole-config.json")
    assert native["model"] == "BPR"
    assert native["log_wandb"] is False
    assert set(read_json(run_dir / "data-identity.json")) == {
        f"synthetic_ranking.{split}.inter" for split in ("train", "valid", "test")
    }
    _check_native_ranking(run_dir, metrics)

    assert run["run_id"] == run_dir.name
    assert run["run_name"] == "000-bpr-s0-a1"
    assert run["run_class"] == "development"
    assert run["attempt"] == 1
    assert run["status"] == "finished"
    assert run["error"] is None
    assert run["config_hash"] == config["config_hash"]
    assert run["protocol_id"] == "synthetic-fixture"
    assert run["protocol_version"] == "2-recbole"
    assert run["command"][:2] == ["recsysup", "train-config"]
    assert run["started_at"] <= run["ended_at"]
    assert re.fullmatch(r"[0-9a-f]{40}", run["git"]["commit"])
    assert isinstance(run["git"]["dirty"], bool)
    assert run["environment"]["python"].startswith("3.12.")
    assert set(run["environment"]["packages"]) == {"recsysup", "numpy", "wandb"}
    assert run["wandb"] == {
        "mode": "disabled",
        "project": "recsysup",
        "entity": None,
        "id": None,
        "url": None,
    }


def _check_native_ranking(run_dir: Path, metrics: dict) -> None:
    """Independent single-positive rank formulas and real optimizer evidence."""
    from recbole.data import create_dataset

    checkpoint = torch.load(run_dir / "best.pt", weights_only=False, map_location="cpu")
    assert checkpoint["optimizer"]["state"]
    assert any(
        state["exp_avg"].abs().sum() > 0
        for state in checkpoint["optimizer"]["state"].values()
    )
    dataset = create_dataset(checkpoint["config"])
    state = checkpoint["state_dict"]
    scores = state["user_embedding.weight"] @ state["item_embedding.weight"].T
    expected = {key: 0.0 for key in metrics}
    for user_index, user in enumerate("abcd"):
        uid = dataset.token2id("user_id", user)
        history = set(range(1 + 3 * user_index, 4 + 3 * user_index))
        for split, target in (("valid", 13 + user_index), ("test", 17 + user_index)):
            excluded = history | ({13 + user_index} if split == "test" else set())
            excluded_ids = {0} | {
                dataset.token2id("item_id", str(item)) for item in excluded
            }
            target_id = dataset.token2id("item_id", str(target))
            ranked = sorted(
                (item for item in range(dataset.item_num) if item not in excluded_ids),
                key=lambda item: -float(scores[uid, item]),
            )
            rank = ranked.index(target_id) + 1
            for k in (1, 3):
                hit = float(rank <= k)
                expected[f"{split}/hit@{k}"] += hit / 4
                expected[f"{split}/recall@{k}"] += hit / 4
                expected[f"{split}/mrr@{k}"] += hit / rank / 4
                expected[f"{split}/ndcg@{k}"] += hit / math.log2(rank + 1) / 4
    assert metrics == pytest.approx(expected, abs=0.00005)


def test_run_without_validation_finishes_and_saves_test_metrics(tmp_path: Path) -> None:
    config = tmp_path / "no-validation.toml"
    config.write_text(
        FIXTURE.read_text(encoding="utf-8").replace(
            "epochs = 2", "epochs = 1\neval_step = 0"
        ),
        encoding="utf-8",
    )
    output = tmp_path / "experiments"
    assert train(config, output, "--wandb", "disabled") == 0
    [run_dir] = run_dirs(output)
    metrics = read_json(run_dir / "metrics.json")
    assert set(metrics) == {
        f"test/{metric}@{k}"
        for metric in ("ndcg", "recall", "hit", "mrr")
        for k in (1, 3)
    }
    assert all(math.isfinite(value) and 0 <= value <= 1 for value in metrics.values())
    record = read_json(run_dir / "run.json")
    assert record["status"] == "finished"
    assert record["exit_code"] == 0
    assert record["error"] is None
    checkpoint = torch.load(run_dir / "best.pt", weights_only=False, map_location="cpu")
    assert checkpoint["epoch"] == 0
    assert checkpoint["optimizer"]["state"]


def test_repeated_run_gets_new_id_and_next_attempt(tmp_path: Path) -> None:
    assert train(FIXTURE, tmp_path) == 0
    assert train(FIXTURE, tmp_path) == 0

    runs = [read_json(d / "run.json") for d in run_dirs(tmp_path)]
    assert len({r["run_id"] for r in runs}) == 2
    assert sorted(r["attempt"] for r in runs) == [1, 2]
    assert sorted(r["run_name"] for r in runs) == [
        "000-bpr-s0-a1",
        "000-bpr-s0-a2",
    ]


def test_official_mode_is_rejected_without_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert train(FIXTURE, tmp_path, "--mode", "official") == 2
    assert "--mode official is not available" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_invalid_config_is_rejected_without_outputs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        FIXTURE.read_text(encoding="utf-8").replace(
            'protocol_id = "synthetic-fixture"\n', ""
        ),
        encoding="utf-8",
    )
    output_root = tmp_path / "experiments"
    assert train(config, output_root) == 2
    assert "missing required key 'protocol_id'" in capsys.readouterr().err
    assert not output_root.exists()


def test_failed_run_is_recorded(tmp_path: Path) -> None:
    config = tmp_path / "config.toml"
    config.write_text(
        FIXTURE.read_text(encoding="utf-8").replace(
            "tests/fixtures/synthetic_ranking", "tests/fixtures/does-not-exist"
        ),
        encoding="utf-8",
    )
    output_root = tmp_path / "experiments"
    with pytest.raises(FileNotFoundError):
        train(config, output_root)

    [run_dir] = run_dirs(output_root)
    run = read_json(run_dir / "run.json")
    assert run["status"] == "failed"
    assert run["error"].startswith("FileNotFoundError")
    assert run["ended_at"] is not None
    assert not (run_dir / "metrics.json").exists()
    assert "FileNotFoundError" in (run_dir / "error.log").read_text()


def test_help_lists_train_config(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    assert "train-config" in capsys.readouterr().out
