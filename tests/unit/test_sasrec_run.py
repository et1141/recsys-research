from types import SimpleNamespace

from recsysup.training.sasrec_run import configuration_hash, upload_configuration


def test_configuration_hash_is_order_independent_and_sensitive():
    assert configuration_hash({"a": 1, "b": 2}) == configuration_hash({"b": 2, "a": 1})
    assert configuration_hash({"a": 1}) != configuration_hash({"a": 2})


def test_uploads_actual_training_files_and_config_artifact(tmp_path, monkeypatch):
    import wandb

    for name in ("config.json", "dataset-manifest.json", "source-manifest.json"):
        (tmp_path / name).write_text("{}")
    saved, members, artifacts = [], [], []
    artifact = SimpleNamespace(add_file=lambda path, name: members.append((path, name)))
    monkeypatch.setattr(wandb, "Artifact", lambda *args, **kwargs: artifact)
    tracker = SimpleNamespace(
        save=lambda *args, **kwargs: saved.append((args, kwargs)),
        log_artifact=artifacts.append,
    )
    upload_configuration(tracker, tmp_path, "0123abcd")
    assert {name for _, name in members} == {
        "config.json",
        "dataset-manifest.json",
        "source-manifest.json",
    }
    assert len(saved) == 3
    assert artifacts == [artifact]
