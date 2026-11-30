"""Independent edge objectives and gradients for profile-loss treatments."""

from unittest.mock import patch

import pytest
import torch

from recsysup.models.profile import ProfileBPR, ProfileLightGCN, ProfileLoss
from recsysup.training.lightgcn import LightGCNSettings, load_lightgcn_benchmark


class LossFixture(ProfileLoss):
    def __init__(self, loss_type="mean", level="final"):
        super().__init__()
        self.n_users, self.device = 5, torch.device("cpu")
        self.init_profiles(
            {
                "similarity_weight": 0.01,
                "profile_loss_type": loss_type,
                "profile_embedding_level": level,
            }
        )


def install_graph(model, compact):
    if compact:
        model.set_neighbours_csr([0, 0, 2, 2, 3, 3], [2, 4, 4], [0.25, 0.75, 1])
    else:
        model.set_neighbours(
            [[0, 0], [2, 4], [0, 0], [4, 0], [0, 0]],
            [[0, 0], [0.25, 0.75], [0, 0], [1, 0], [0, 0]],
        )


def explicit_edges(x, loss_type):
    # Two unique nonempty anchors, including a neighbour outside the minibatch.
    def distance(u, v):
        if loss_type == "pairwise_cosine":
            # Independent scalar normalization, including the specified epsilon.
            a = x[u] / x[u].norm().clamp_min(1e-8)
            b = x[v] / x[v].norm().clamp_min(1e-8)
            return 1 - (a * b).sum()
        return (x[u] - x[v]).square().sum()

    if loss_type == "mean":
        return (
            (x[1] - (0.25 * x[2] + 0.75 * x[4])).square().sum()
            + (x[3] - x[4]).square().sum()
        ) / 2
    return (0.25 * distance(1, 2) + 0.75 * distance(1, 4) + distance(3, 4)) / 2


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("loss_type", ["mean", "pairwise_l2", "pairwise_cosine"])
def test_edge_reference_values_gradients_and_checkpoint(compact, loss_type):
    model = LossFixture(loss_type)
    install_graph(model, compact)
    x = torch.tensor(
        [[0.0, 0.0], [1.0, 2.0], [3.0, -1.0], [2.0, 4.0], [-2.0, 3.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    reference_x = x.detach().clone().requires_grad_()
    actual = model.profile_loss(x, torch.tensor([1, 1, 2, 3, 0]))
    reference = 0.01 * explicit_edges(reference_x, loss_type)
    torch.testing.assert_close(actual, reference)
    actual.backward()
    reference.backward()
    torch.testing.assert_close(x.grad, reference_x.grad)
    assert x.grad[4].norm() > 0  # Full non-batch neighbour gradient.
    restored = LossFixture(loss_type)
    restored.load_state_dict(model.state_dict(), strict=True)
    torch.testing.assert_close(restored.profile_loss(x, torch.tensor([3, 1])), actual)
    # The two new controls do not add checkpoint keys.
    assert set(model.state_dict()) == {
        "neighbour_indptr",
        "neighbour_indices",
        "neighbour_weights",
    }


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("loss_type", ["mean", "pairwise_l2", "pairwise_cosine"])
def test_empty_anchors_have_finite_zero_gradients(compact, loss_type):
    model = LossFixture(loss_type)
    install_graph(model, compact)
    for anchors in (torch.tensor([0, 2, 2, 4]), torch.tensor([], dtype=torch.long)):
        x = torch.randn(5, 2, requires_grad=True)
        loss = model.profile_loss(x, anchors)
        assert loss.item() == 0
        loss.backward()
        assert torch.equal(x.grad, torch.zeros_like(x))


@pytest.mark.parametrize("compact", [False, True])
def test_cosine_zero_and_tiny_norms_are_finite(compact):
    model = LossFixture("pairwise_cosine")
    install_graph(model, compact)
    x = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [1e-15, 0.0], [1.0, 0.0], [0.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    reference_x = x.detach().clone().requires_grad_()
    loss = model.profile_loss(x, torch.tensor([1, 3]))
    reference = 0.01 * explicit_edges(reference_x, "pairwise_cosine")
    torch.testing.assert_close(loss, reference)
    loss.backward()
    reference.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()
    torch.testing.assert_close(x.grad, reference_x.grad)


@pytest.mark.parametrize(
    "loss_type,level",
    [
        ("bad", "final"),
        (None, "final"),
        ("mean", "bad"),
        ("mean", None),
        ("pairwise_cosine", "initial"),
    ],
)
def test_invalid_options_fail_at_initialization(loss_type, level):
    with pytest.raises(ValueError):
        LossFixture(loss_type, level)


@pytest.mark.parametrize("loss_type", ["mean", "pairwise_l2"])
@pytest.mark.parametrize("level", ["final", "initial"])
def test_lightgcn_level_gradient_paths_and_single_forward(
    ranking_data, loss_type, level
):
    from recbole.data.interaction import Interaction

    benchmark = load_lightgcn_benchmark(
        ranking_data,
        "fixture",
        LightGCNSettings(n_layers=1, embedding_size=2, similarity_weight=0.01),
    )
    benchmark.config["profile_loss_type"] = loss_type
    benchmark.config["profile_embedding_level"] = level
    model = ProfileLightGCN(benchmark.config, benchmark.train_loader.dataset)
    model.set_neighbours_csr([0, 0, 1, 2], [2, 1], [1.0, 1.0])
    with torch.no_grad():
        model.user_embedding.weight.copy_(
            torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]])
        )
        model.item_embedding.weight.copy_(
            torch.arange(model.n_items * 2).reshape(model.n_items, 2) / 10
        )
    batch = Interaction(
        {
            "user_id": torch.tensor([1, 1]),
            "item_id": torch.tensor([1, 2]),
            "neg_item_id": torch.tensor([11, 12]),
        }
    )
    with patch.object(model, "forward", wraps=model.forward) as forward:
        loss, components = model.calculate_loss_with_components(batch)
        forward.assert_called_once()
    raw = components["train/profile_raw"]
    users, _ = model.forward()
    x = model.user_embedding.weight if level == "initial" else users
    torch.testing.assert_close(raw, (x[1] - x[2]).square().sum())
    user_grad, item_grad = torch.autograd.grad(
        raw,
        (model.user_embedding.weight, model.item_embedding.weight),
        retain_graph=True,
        allow_unused=True,
    )
    assert user_grad[2].norm() > 0
    if level == "initial":
        assert item_grad is None
    else:
        assert item_grad.norm() > 0
    torch.testing.assert_close(
        loss, components["train/bpr"] + components["train/l2_weighted"] + 0.01 * raw
    )
    loss.backward()
    assert torch.isfinite(model.item_embedding.weight.grad).all()


@pytest.mark.parametrize(
    "option",
    [
        {"profile_loss_type": "pairwise_l2"},
        {"profile_embedding_level": "initial"},
    ],
)
def test_mf_rejects_unsupported_treatment(ranking_data, option):
    benchmark = load_lightgcn_benchmark(ranking_data, "fixture", LightGCNSettings())
    for key, value in option.items():
        benchmark.config[key] = value
    with pytest.raises(ValueError, match="ProfileBPR supports only"):
        ProfileBPR(benchmark.config, benchmark.train_loader.dataset)


@pytest.mark.parametrize("loss_type", ["pairwise_l2", "pairwise_cosine"])
def test_sparse_pairwise_storage_uses_only_node_moments(monkeypatch, loss_type):
    model = LossFixture(loss_type)
    install_graph(model, True)
    calls = []
    original = torch.sparse.mm

    def inspect(matrix, values):
        calls.append((matrix.layout, values.shape))
        return original(matrix, values)

    monkeypatch.setattr(torch.sparse, "mm", inspect)
    x = torch.randn(5, 7, requires_grad=True)
    model.profile_loss(x, torch.tensor([1, 3])).backward()
    assert calls == [
        (torch.sparse_csr, torch.Size([5, 8 if loss_type == "pairwise_l2" else 7]))
    ]
