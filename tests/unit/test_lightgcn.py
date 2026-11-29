"""Check native LightGCN graph, propagation, loss scaling and training isolation."""

import numpy as np
import pytest
import torch

from recsysup.models.lightgcn import LightGCN
from recsysup.models.profile import ProfileLightGCN
from recsysup.training.engine import load_checkpoint
from recsysup.training.lightgcn import (
    LightGCNSettings,
    load_lightgcn_benchmark,
    train_lightgcn,
)


def test_native_lightgcn_graph_contains_only_training_edges(ranking_data):
    benchmark = load_lightgcn_benchmark(
        ranking_data, "fixture", LightGCNSettings(n_layers=1)
    )
    model = LightGCN(benchmark.config, benchmark.train_loader.dataset)
    graph = model.norm_adj_matrix.to_dense()
    for split in (benchmark.valid, benchmark.test):
        for user, items in split.items():
            assert all(graph[user, model.n_users + item] == 0 for item in items)
    assert torch.count_nonzero(graph[0]) == 0
    assert torch.count_nonzero(graph[:, model.n_users]) == 0
    for user, items in benchmark.train.items():
        for item in items:
            degree = sum(item in history for history in benchmark.train.values())
            assert graph[user, model.n_users + item] == pytest.approx(
                1 / np.sqrt(len(items) * degree)
            )
    users, items = model.forward()
    initial = torch.cat((model.user_embedding.weight, model.item_embedding.weight))
    expected = (initial + graph @ initial) / 2
    torch.testing.assert_close(torch.cat((users, items)), expected)


def test_profile_lightgcn_uses_native_loss_and_full_neighbour_gradients(ranking_data):
    from recbole.data.interaction import Interaction

    settings = LightGCNSettings(
        embedding_size=1, n_layers=0, l2=0.1, similarity_weight=0.2
    )
    benchmark = load_lightgcn_benchmark(ranking_data, "fixture", settings)
    model = ProfileLightGCN(benchmark.config, benchmark.train_loader.dataset)
    with torch.no_grad():
        model.user_embedding.weight.fill_(1)
        model.user_embedding.weight[2] = 2
        model.item_embedding.weight.fill_(3)
        model.item_embedding.weight[2] = 4
    model.set_neighbours(np.array([[0], [2], [1]]), np.array([[0.0], [1], [1]]))
    batch = Interaction(
        {
            "user_id": torch.tensor([1]),
            "item_id": torch.tensor([1]),
            "neg_item_id": torch.tensor([2]),
        }
    )
    loss = model.calculate_loss(batch)
    assert loss.item() == pytest.approx(np.logaddexp(0, 1) + 2.6 + 0.2)
    loss.backward()
    assert model.user_embedding.weight.grad is not None
    assert model.user_embedding.weight.grad[2].item() == pytest.approx(0.4)


def test_lightgcn_native_checkpoint_preserves_graph_boundary(ranking_data, tmp_path):
    settings = LightGCNSettings(embedding_size=4, n_layers=1, epochs=1)
    result = train_lightgcn(
        ranking_data,
        "fixture",
        tmp_path / "run",
        settings=settings,
        evaluate_test=False,
    )
    benchmark = load_lightgcn_benchmark(ranking_data, "fixture", settings)
    model = ProfileLightGCN(benchmark.config, benchmark.train_loader.dataset)
    load_checkpoint(result["checkpoint"], model, benchmark)
    assert result["engine"] == "recbole"
    benchmark.train_loader.dataset.inter_feat["item_id"][0] = 2
    with pytest.raises(ValueError, match="training data"):
        load_checkpoint(result["checkpoint"], model, benchmark)


@pytest.mark.parametrize("layers", [-1, True, 1.5])
def test_invalid_layer_count(layers):
    with pytest.raises(ValueError):
        LightGCNSettings(n_layers=layers)
