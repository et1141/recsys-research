from pathlib import Path

from recsysup.recbole_compat import apply_numpy2_compat


def test_recbole_config_builds_under_numpy2(tmp_path: Path) -> None:
    apply_numpy2_compat()
    from recbole.config import Config

    config = Config(
        model="BPR",
        dataset="tiny",
        config_dict={"data_path": str(tmp_path), "device": "cpu"},
    )

    assert config["model"] == "BPR"
    assert config["dataset"] == "tiny"
