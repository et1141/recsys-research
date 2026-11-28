"""Analytic losses and native ranking/masking/checkpoint integration."""

import json
import math

import numpy as np
import pytest
import torch

from recsysup.models.profile import ProfileBPR, similarity_penalty
from recsysup.training.engine import evaluate, load_checkpoint
from recsysup.training.ranking import (
    BPRSettings,
    load_benchmark,
    train_bpr,
    validate_neighbours,
)


def test_similarity_has_full_neighbour_gradient_and_ignores_empty_rows():
    users = torch.tensor([[0.0], [1.0], [3.0], [7.0]], requires_grad=True)
    indices, weights = validate_neighbours(
        np.array([[0, 0], [2, 3], [0, 0], [0, 0]]),
        np.array([[0, 0], [0.25, 0.75], [0, 0], [0, 0]]),
        4,
    )
    penalty = similarity_penalty(users, torch.tensor([1, 1, 2]), indices, weights)
    assert penalty.item() == 25
    penalty.backward()
    assert users.grad is not None
    assert users.grad[:, 0].tolist() == [0, -10, 2.5, 7.5]


def test_empty_similarity_rows_produce_zero_gradient():
    users = torch.tensor([[0.0], [4.0]], requires_grad=True)
    indices, weights = validate_neighbours(
        np.zeros((2, 1), dtype=int), np.zeros((2, 1)), 2
    )
    similarity_penalty(users, torch.tensor([1]), indices, weights).backward()
    assert users.grad is not None
    assert torch.equal(users.grad, torch.zeros_like(users))


@pytest.mark.parametrize("weight", [0.5, -1.0, float("nan")])
def test_invalid_neighbour_weights_rejected(weight):
    with pytest.raises(ValueError, match="weights|sum"):
        validate_neighbours(
            np.array([[0], [2], [1]]), np.array([[0.0], [weight], [0]]), 3
        )


def test_native_bpr_extension_matches_analytic_loss(ranking_data):
    from recbole.data.interaction import Interaction

    benchmark = load_benchmark(
        ranking_data,
        "fixture",
        BPRSettings(embedding_size=1, l2=0.1, similarity_weight=0.2),
    )
    model = ProfileBPR(benchmark.config, benchmark.train_loader.dataset)
    with torch.no_grad():
        model.user_embedding.weight.fill_(1)
        model.user_embedding.weight[2] = 2
        model.item_embedding.weight.fill_(3)
        model.item_embedding.weight[2] = 4
    model.set_neighbours(np.array([[0], [2], [1]]), np.array([[0.0], [1], [1]]))
    loss = model.calculate_loss(
        Interaction(
            {
                "user_id": torch.tensor([1]),
                "item_id": torch.tensor([1]),
                "neg_item_id": torch.tensor([2]),
            }
        )
    )
    # Scores 3 and 4; L2=1+9+16; profile squared distance=1.
    assert loss.item() == pytest.approx(math.log1p(math.exp(1)) + 2.6 + 0.2)
    loss.backward()
    assert model.user_embedding.weight.grad is not None
    assert model.user_embedding.weight.grad[2].item() == pytest.approx(0.4)


def test_recbole_fixed_splits_and_sampler_masks(ranking_data):
    benchmark = load_benchmark(ranking_data, "fixture", BPRSettings())
    assert "cold" in benchmark.item_tokens
    for user in benchmark.valid:
        assert (
            set(benchmark.valid_loader.uid2history_item[user].tolist())
            == benchmark.train[user]
        )
        assert (
            set(benchmark.test_loader.uid2history_item[user].tolist())
            == benchmark.train[user] | benchmark.valid[user]
        )
        assert benchmark.train_loader._sampler.used_ids[user] == benchmark.train[user]


def test_native_metrics_and_exports_match_hand_computed_ranking(ranking_data, tmp_path):
    benchmark = load_benchmark(ranking_data, "fixture", BPRSettings(embedding_size=1))
    model = ProfileBPR(benchmark.config, benchmark.train_loader.dataset)
    with torch.no_grad():
        model.user_embedding.weight.fill_(1)
        model.item_embedding.weight.zero_()
        for item, score in (("i11", 100), ("i1", 90), ("cold", 80), ("i2", 70)):
            model.item_embedding.weight[benchmark.dataset.token2id("item_id", item)] = (
                score
            )
    valid = evaluate(
        model, benchmark, split="valid", output_path=tmp_path / "valid.jsonl"
    )
    test = evaluate(model, benchmark, split="test", output_path=tmp_path / "test.jsonl")
    assert valid["valid/ndcg@10"] == 1
    assert test["test/ndcg@10"] == pytest.approx((1 + 1 / math.log2(3)) / 2)
    assert test["test/mrr@10"] == 0.75
    assert test["test/recall@20"] == 1
    for split in ("valid", "test"):
        rows = [
            json.loads(line)
            for line in (tmp_path / f"{split}.jsonl").read_text().splitlines()
        ]
        for row in rows:
            user = benchmark.dataset.token2id("user_id", row["user_id"])
            excluded = benchmark.train[user] | (
                benchmark.valid[user] if split == "test" else set()
            )
            assert not set(row["top_items"]) & {
                str(benchmark.item_tokens[i]) for i in excluded | {0}
            }
        assert np.mean([r["metrics"]["ndcg@10"] for r in rows]) == pytest.approx(
            (valid if split == "valid" else test)[f"{split}/ndcg@10"]
        )


def test_native_training_checkpoint_updates_and_restores(ranking_data, tmp_path):
    settings = BPRSettings(embedding_size=4, epochs=2)
    benchmark = load_benchmark(ranking_data, "fixture", settings)
    initial = ProfileBPR(benchmark.config, benchmark.train_loader.dataset)
    original = initial.user_embedding.weight.detach().clone()
    result = train_bpr(
        ranking_data,
        "fixture",
        tmp_path / "run",
        settings=settings,
        evaluate_test=False,
    )
    model = ProfileBPR(benchmark.config, benchmark.train_loader.dataset)
    state = load_checkpoint(result["checkpoint"], model, benchmark)
    assert "optimizer" in state and "state_dict" in state
    assert not torch.equal(model.user_embedding.weight, original)
    assert not any(k.startswith("test/") for k in result["metrics"])
    assert not (tmp_path / "run/test-topk.jsonl").exists()
    assert result["engine"] == "recbole" and result["epochs_completed"] == 2
    with torch.no_grad():
        model.user_embedding.weight.add_(10)
    load_checkpoint(result["checkpoint"], model, benchmark)
    restored = evaluate(model, benchmark, split="valid")
    assert restored == result["metrics"]
    benchmark.user_tokens[1] = "other"
    with pytest.raises(ValueError, match="token map"):
        load_checkpoint(result["checkpoint"], model, benchmark)


def test_native_train_rejects_expired_budget(ranking_data, tmp_path):
    with pytest.raises(TimeoutError):
        train_bpr(
            ranking_data,
            "fixture",
            tmp_path / "expired",
            settings=BPRSettings(epochs=1),
            max_seconds=1e-12,
        )
