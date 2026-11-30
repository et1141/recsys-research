"""Validation screens must never call held-out evaluation."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from recsysup.training.recbole_run import _evaluate_test, _fit


@pytest.mark.parametrize(
    "value, expected", [(None, True), (True, True), (False, False)]
)
def test_test_evaluation_policy(value, expected):
    assert _evaluate_test({"evaluate_test": value}) is expected


@pytest.mark.parametrize("value", ["false", 0, 1, [], {}])
def test_test_evaluation_policy_rejects_non_boolean(value):
    with pytest.raises(ValueError, match="boolean"):
        _evaluate_test({"evaluate_test": value})


@pytest.mark.parametrize("enabled", [False, True])
def test_fit_defers_test_without_changing_validation_or_checkpoint(
    tmp_path, monkeypatch, enabled
):
    from recbole import utils

    model = Mock()
    trainer = Mock()
    trainer.tensorboard = SimpleNamespace(close=Mock())

    def fit(*args, **kwargs):
        torch.save(
            {"state_dict": {"weight": torch.tensor([3.0])}}, trainer.saved_model_file
        )
        return 0.5, {"ndcg@10": 0.5}

    trainer.fit.side_effect = fit
    trainer.evaluate.return_value = {"ndcg@10": 0.4}
    monkeypatch.setattr(utils, "get_trainer", lambda *_: lambda *_: trainer)
    result = _fit(
        {
            "MODEL_TYPE": "general",
            "model": "stub",
            "device": "cpu",
            "evaluate_test": enabled,
        },
        model,
        "train",
        "valid",
        "held-out",
        tmp_path,
    )
    assert (tmp_path / "best.pt").is_file()
    assert result["valid/ndcg@10"] == 0.5
    trainer.tensorboard.close.assert_called_once()
    if enabled:
        trainer.evaluate.assert_called_once_with(
            "held-out", load_best_model=False, show_progress=False
        )
        assert result["test/ndcg@10"] == 0.4
        model.load_state_dict.assert_called_once()
    else:
        trainer.evaluate.assert_not_called()
        model.load_state_dict.assert_not_called()
        assert set(result) == {"valid/ndcg@10"}
