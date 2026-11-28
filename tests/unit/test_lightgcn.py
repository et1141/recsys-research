"""Independent analytic LightGCN fixtures; no training runs or downloads."""

import json
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from recsysup.models.lightgcn import LightGCN, normalized_bipartite_graph
from recsysup.training.lightgcn import (
    LightGCNSettings,
    evaluate,
    load_checkpoint,
    load_lightgcn_benchmark,
    objective,
    save_checkpoint,
)
from recsysup.training.ranking import Benchmark, validate_neighbours


def scalar_model(n_layers=1):
    model = LightGCN(3, 5, {1: {1}, 2: {2}}, embedding_size=1, n_layers=n_layers)
    with torch.no_grad():
        model.user_embedding.weight.copy_(torch.tensor([[0.0], [1], [5]]))
        model.item_embedding.weight.copy_(torch.tensor([[0.0], [3], [7], [10], [0]]))
    return model


def benchmark():
    return Benchmark(
        config=None,
        dataset=SimpleNamespace(
            field2id_token={
                "user_id": np.array(["[PAD]", "a", "b"]),
                "item_id": np.array(["[PAD]", "x", "y", "z", "extra"]),
            }
        ),
        train_loader=None,
        valid_loader=None,
        test_loader=None,
        train={1: {1}, 2: {2}},
        valid={1: {2}},
        test={1: {3}},
    )


def batch():
    return {
        "user_id": torch.tensor([1]),
        "item_id": torch.tensor([1]),
        "neg_item_id": torch.tensor([2]),
    }


def test_normalization_and_one_layer_hand_computed():
    model = LightGCN(4, 5, {1: {1, 2}, 2: {2}}, embedding_size=1, n_layers=1)
    graph = model.normalized_graph.to_dense()
    expected = torch.zeros(9, 9)
    expected[1, 5] = expected[5, 1] = 1 / math.sqrt(2)
    expected[1, 6] = expected[6, 1] = 0.5
    expected[2, 6] = expected[6, 2] = 1 / math.sqrt(2)
    torch.testing.assert_close(graph, expected)
    with torch.no_grad():
        model.user_embedding.weight.copy_(torch.tensor([[0.0], [2], [4], [8]]))
        model.item_embedding.weight.copy_(torch.tensor([[0.0], [6], [10], [12], [14]]))
    users, items = model()
    torch.testing.assert_close(
        users[:, 0],
        torch.tensor(
            [
                0,
                (2 + 6 / math.sqrt(2) + 5) / 2,
                (4 + 10 / math.sqrt(2)) / 2,
                4,
            ]
        ),
    )
    torch.testing.assert_close(
        items[:, 0],
        torch.tensor(
            [
                0,
                (6 + 2 / math.sqrt(2)) / 2,
                (10 + 1 + 4 / math.sqrt(2)) / 2,
                6,
                7,
            ]
        ),
    )


def test_layer_zero_and_multilayer_averaging_and_empty_graph():
    model = scalar_model(n_layers=0)
    users, items = model()
    torch.testing.assert_close(users, model.user_embedding.weight)
    torch.testing.assert_close(items, model.item_embedding.weight)
    model = scalar_model(n_layers=2)
    users, items = model()
    assert users[1].item() == pytest.approx((1 + 3 + 1) / 3)
    assert items[1].item() == pytest.approx((3 + 1 + 3) / 3)
    assert items[3].item() == pytest.approx(10 / 3)
    empty = LightGCN(3, 4, {}, embedding_size=2, n_layers=3)
    users, items = empty()
    torch.testing.assert_close(users, empty.user_embedding.weight / 4)
    torch.testing.assert_close(items, empty.item_embedding.weight / 4)
    assert torch.equal(users[0], torch.zeros(2))


def test_objective_uses_final_scores_and_initial_l2_and_finite_gradients():
    model = scalar_model()
    loss, terms = objective(model, batch(), LightGCNSettings(l2=0.1))
    # Final user=2, positive=2, negative=6; score difference is 12-4=8.
    expected_bpr = torch.nn.functional.softplus(torch.tensor(8.0))
    assert terms["bpr"].item() == pytest.approx(expected_bpr.item())
    assert terms["l2"].item() == 59
    assert loss.item() == pytest.approx(expected_bpr.item() + 5.9)
    loss.backward()
    for parameter in model.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert torch.equal(parameter.grad[0], torch.zeros(1))


def test_similarity_final_embeddings_full_gradient_and_zero_lambda_equivalence():
    model = scalar_model()
    neighbours = validate_neighbours(
        np.array([[0], [2], [0]]), np.array([[0.0], [1], [0]]), 3
    )
    settings = LightGCNSettings(l2=0)
    plain, _ = objective(model, batch(), settings)
    zero, _ = objective(model, batch(), settings, neighbours)
    assert torch.equal(plain, zero)
    plain_grads = torch.autograd.grad(plain, tuple(model.parameters()))
    zero_grads = torch.autograd.grad(zero, tuple(model.parameters()))
    for first, second in zip(plain_grads, zero_grads, strict=True):
        assert torch.equal(first, second)
    loss, terms = objective(
        model, batch(), replace(settings, similarity_weight=0.25), neighbours
    )
    assert terms["similarity"].item() == 16  # final users 2 and 6
    assert loss.item() == pytest.approx(plain.item() + 4)
    terms["similarity"].backward()
    assert model.user_embedding.weight.grad is not None
    assert model.item_embedding.weight.grad is not None
    assert model.user_embedding.weight.grad[2].item() == 4
    assert model.item_embedding.weight.grad[2].item() == 4
    with pytest.raises(ValueError, match="requires neighbours"):
        objective(model, batch(), replace(settings, similarity_weight=1))


def test_evaluation_uses_propagated_scores_and_split_masks(tmp_path):
    model = scalar_model()
    with torch.no_grad():
        model.user_embedding.weight[2] = 100
        model.item_embedding.weight[2] = 1
    # Raw item z=10 beats y=1; propagated y=50.5 beats isolated z=5.
    path = tmp_path / "valid.jsonl"
    metrics = evaluate(
        model, benchmark(), split="valid", settings=LightGCNSettings(), output_path=path
    )
    row = json.loads(path.read_text())
    assert row["top_items"] == ["y", "z", "extra"]
    assert metrics["valid/ndcg@10"] == 1
    test_path = tmp_path / "test.jsonl"
    evaluate(
        model,
        benchmark(),
        split="test",
        settings=LightGCNSettings(),
        output_path=test_path,
    )
    assert json.loads(test_path.read_text())["top_items"] == ["z", "extra"]


def test_checkpoint_roundtrip_rejects_graph_layers_and_map(tmp_path):
    model, data = scalar_model(), benchmark()
    path = tmp_path / "best.pt"
    save_checkpoint(
        path,
        model,
        torch.optim.Adam(model.parameters()),
        epoch=2,
        settings=LightGCNSettings(embedding_size=1, n_layers=1),
        benchmark=data,
        best_score=0.5,
    )
    original = tuple(t.detach().clone() for t in model())
    with torch.no_grad():
        model.user_embedding.weight[1].add_(10)
    assert not torch.equal(model()[0], original[0])
    state = load_checkpoint(path, model, data)
    assert state["epoch"] == 2
    for actual, expected in zip(model(), original, strict=True):
        torch.testing.assert_close(actual, expected)
    with pytest.raises(ValueError, match="settings"):
        load_checkpoint(path, scalar_model(n_layers=2), data)
    other = LightGCN(3, 5, {1: {2}, 2: {1}}, embedding_size=1, n_layers=1)
    before = other.normalized_graph.to_dense().clone()
    with pytest.raises(ValueError, match="training graph"):
        load_checkpoint(path, other, data)
    assert torch.equal(other.normalized_graph.to_dense(), before)
    data.user_tokens[1] = "different"
    with pytest.raises(ValueError, match="token map"):
        load_checkpoint(path, model, data)


@pytest.mark.parametrize(
    "train",
    [{0: {1}}, {3: {1}}, {1: {0}}, {1: {5}}, {1: [1, 1]}, {1.5: {1}}, {1: {1.5}}],
)
def test_invalid_graph_inputs(train):
    with pytest.raises(ValueError):
        normalized_bipartite_graph(3, 5, train)


@pytest.mark.parametrize("value", [-1, 0.5, True])
def test_invalid_layers(value):
    with pytest.raises(ValueError, match="n_layers"):
        LightGCNSettings(n_layers=value)
    with pytest.raises(ValueError, match="n_layers"):
        LightGCN(3, 5, {}, n_layers=value)


def test_fixed_split_loader_graph_excludes_validation_test_and_cold_item(tmp_path):
    directory = tmp_path / "fixture"
    directory.mkdir()
    rows = {
        "train": [("a", "x"), ("b", "y")],
        "valid": [("a", "y"), ("b", "z")],
        "test": [("a", "z"), ("b", "cold")],
    }
    for split, pairs in rows.items():
        (directory / f"fixture.{split}.inter").write_text(
            "user_id:token\titem_id:token\n" + "".join(f"{u}\t{i}\n" for u, i in pairs),
            encoding="utf-8",
        )
    data = load_lightgcn_benchmark(directory, "fixture", LightGCNSettings())
    model = LightGCN(len(data.user_tokens), len(data.item_tokens), data.train)
    graph = model.normalized_graph.to_dense()
    assert graph.count_nonzero() == 4
    cold = list(data.item_tokens).index("cold")
    assert graph[model.n_users + cold].count_nonzero() == 0
    for user, history in data.valid.items():
        assert all(graph[user, model.n_users + item] == 0 for item in history)
    for user in data.train:
        assert data.train_loader._sampler.used_ids[user] == data.train[user]
