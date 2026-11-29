"""Check native LightGCN graph, propagation, loss scaling and training isolation."""

import json
from unittest.mock import patch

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


@pytest.mark.parametrize("require_pow", [True, False])
def test_zero_weight_matches_native_loss_and_gradients(ranking_data, require_pow):
    from recbole.data.interaction import Interaction
    from recbole.model.general_recommender.lightgcn import LightGCN as NativeLightGCN

    benchmark = load_lightgcn_benchmark(
        ranking_data, "fixture", LightGCNSettings(n_layers=2, l2=0.1)
    )
    benchmark.config["require_pow"] = require_pow
    model = ProfileLightGCN(benchmark.config, benchmark.train_loader.dataset)
    batch = Interaction(
        {
            "user_id": torch.tensor([1, 2, 2]),
            "item_id": torch.tensor([1, 11, 12]),
            "neg_item_id": torch.tensor([11, 1, 2]),
        }
    )
    native = NativeLightGCN.calculate_loss(model, batch)
    rng_state = torch.random.get_rng_state()
    with patch.object(model, "forward", wraps=model.forward) as forward:
        scalar = model.calculate_loss(batch)
        forward.assert_called_once()
    instrumented, components = model.calculate_loss_with_components(batch)
    assert set(components) == {"train/bpr", "train/l2_weighted"}
    for loss in (scalar, instrumented):
        torch.testing.assert_close(loss, native, atol=0, rtol=0)
        for actual, expected in zip(
            torch.autograd.grad(loss, tuple(model.parameters())),
            torch.autograd.grad(native, tuple(model.parameters()), retain_graph=True),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(rng_state, torch.random.get_rng_state())


def test_active_lightgcn_matches_two_forward_reference(ranking_data):
    from recbole.data.interaction import Interaction
    from recbole.model.general_recommender.lightgcn import LightGCN as NativeLightGCN

    for split, rows in {
        "train": "c\ti1\nd\ti11\n",
        "valid": "c\ti11\nd\ti1\n",
        "test": "c\ti2\nd\ti2\n",
    }.items():
        with (ranking_data / f"fixture.{split}.inter").open("a") as file:
            file.write(rows)
    settings = LightGCNSettings(n_layers=2, l2=0.1, similarity_weight=0.2)
    benchmark = load_lightgcn_benchmark(ranking_data, "fixture", settings)
    model = ProfileLightGCN(benchmark.config, benchmark.train_loader.dataset)
    model.set_neighbours(
        np.array([[0, 0], [3, 4], [0, 0], [4, 0], [0, 0]]),
        np.array([[0, 0], [0.25, 0.75], [0, 0], [1, 0], [0, 0]]),
    )
    batch = Interaction(
        {
            "user_id": torch.tensor([1, 1, 2, 3]),
            "item_id": torch.tensor([1, 2, 11, 1]),
            "neg_item_id": torch.tensor([11, 12, 2, 11]),
        }
    )
    native = NativeLightGCN.calculate_loss(model, batch)
    users, _ = model.forward()
    # Count user 1 once, skip user 2's empty row, and include non-batch neighbour 4.
    penalty = (
        (users[1] - (0.25 * users[3] + 0.75 * users[4])).square().sum()
        + (users[3] - users[4]).square().sum()
    ) / 2
    reference = native + settings.similarity_weight * penalty
    parameters = tuple(model.parameters())
    user_grad, item_grad = torch.autograd.grad(penalty, parameters, retain_graph=True)
    assert (user_grad[[1, 3, 4]].norm(dim=1) > 0).all()
    assert item_grad.norm() > 0

    with torch.no_grad():
        model.full_sort_predict(batch)
    assert model.restore_user_e is not None and model.restore_item_e is not None
    with patch.object(model, "forward", wraps=model.forward) as forward:
        actual = model.calculate_loss(batch)
        forward.assert_called_once()
    assert model.restore_user_e is None and model.restore_item_e is None
    torch.testing.assert_close(actual, reference)
    for gradient, expected in zip(
        torch.autograd.grad(actual, parameters),
        torch.autograd.grad(reference, parameters),
        strict=True,
    ):
        torch.testing.assert_close(gradient, expected, atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize("weight", [0.0, 0.2])
def test_lightgcn_native_checkpoint_preserves_graph_boundary(
    ranking_data, tmp_path, weight
):
    settings = LightGCNSettings(
        embedding_size=4,
        n_layers=1,
        epochs=1,
        train_batch_size=8,
        l2=0.1,
        similarity_weight=weight,
    )
    reports = []
    result = train_lightgcn(
        ranking_data,
        "fixture",
        tmp_path / "run",
        settings=settings,
        neighbours=(np.array([[0], [2], [1]]), np.array([[0.0], [1], [1]]))
        if weight
        else None,
        evaluate_test=False,
        on_epoch=reports.append,
    )
    record = json.loads((tmp_path / "run" / "epochs.jsonl").read_text())
    assert reports == [record]
    total = record["train/bpr"] + record["train/l2_weighted"]
    if weight:
        assert record["train/profile_raw"] > 0
        assert record["train/profile_weighted"] == pytest.approx(
            weight * record["train/profile_raw"]
        )
        total += record["train/profile_weighted"]
    else:
        assert "train/profile_raw" not in record
        assert "train/profile_weighted" not in record
    assert record["train/loss"] == pytest.approx(total)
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
