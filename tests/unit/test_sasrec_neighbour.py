"""Independent arithmetic, capacity, gradient, and graph sampling checks."""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch

from recsysup.data.sequential import load_recbole_sequential
from recsysup.models.sasrec_neighbour import NeighbourSASRec, SASRec
from recsysup.training.sasrec import SASRecSettings


@pytest.fixture
def native(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    benchmark = SimpleNamespace(
        user_tokens=np.array(["[PAD]", "u1", "u2", "u3"]),
        item_tokens=np.array(["[PAD]", "a", "b", "c", "d", "e", "f"]),
        train={1: [1, 2, 3], 2: [2, 1], 3: [3, 2]},
        valid={1: 4, 2: 5, 3: 4},
        test={1: 5, 2: 6, 3: 6},
        manifest_sha256="fixture",
    )
    settings = SASRecSettings(
        embedding_size=4, max_length=3, n_blocks=1, n_heads=2, dropout=0, epochs=1
    )
    try:
        yield load_recbole_sequential(benchmark, tmp_path / "data", settings)
    finally:
        torch.set_num_threads(previous_threads)


def model_for(native, mode, weight=1):
    native.config["neighbour_mode"] = mode
    native.config["similarity_weight"] = weight
    return NeighbourSASRec(native.config, native.dataset)


def batch(model, users=(1,)):
    count = len(users)
    return {
        model.USER_ID: torch.tensor(users),
        model.ITEM_SEQ: torch.tensor([[1, 2, 0]] * count),
        model.ITEM_SEQ_LEN: torch.tensor([2] * count),
        model.POS_ITEM_ID: torch.tensor([4] * count),
        model.NEG_ITEM_ID: torch.tensor([5] * count),
        model.ITEM_ID: torch.tensor([4] * count),
    }


def graph(model):
    model.set_neighbours([[0], [2], [1], [0]], [[0.0], [1.0], [1.0], [0.0]])
    model.set_train_contexts([[0, 0, 0], [1, 2, 0], [3, 0, 0], [3, 2, 0]], [0, 2, 1, 2])


@pytest.mark.parametrize("mode", ["query", "target"])
def test_native_capacity_scores_and_zero_weight_loss_are_identical(native, mode):
    torch.manual_seed(19)
    original = SASRec(native.config, native.dataset).eval()
    torch.manual_seed(19)
    model = model_for(native, mode, 0).eval()
    assert model.user_embedding is None
    assert set(model.state_dict()) == set(original.state_dict())
    interaction = batch(model, (1, 2))
    torch.testing.assert_close(
        model.full_sort_predict(interaction), original.full_sort_predict(interaction)
    )
    torch.testing.assert_close(
        model.predict(interaction), original.predict(interaction)
    )
    torch.testing.assert_close(
        model.calculate_loss(interaction), original.calculate_loss(interaction)
    )


def test_residual_control_and_static_share_capacity_and_backbone(native):
    torch.manual_seed(31)
    control = model_for(native, "residual", 0).eval()
    torch.manual_seed(31)
    static = model_for(native, "static", 0).eval()
    for key, value in control.state_dict().items():
        torch.testing.assert_close(value, static.state_dict()[key])
    interaction = batch(control)
    with torch.no_grad():
        control.user_embedding.weight[1].fill_(2)
    expected = (
        control.forward(
            interaction[control.ITEM_SEQ], interaction[control.ITEM_SEQ_LEN]
        )
        + 2
    )
    torch.testing.assert_close(control.query(interaction), expected)
    torch.testing.assert_close(
        control.predict(interaction),
        (expected * control.item_embedding(interaction[control.ITEM_ID])).sum(-1),
    )


def test_static_arithmetic_gradients_and_zero_degree_exclusion(native):
    model = model_for(native, "static")
    graph(model)
    with torch.no_grad():
        model.user_embedding.weight.zero_()
        model.user_embedding.weight[1] = torch.tensor([2.0, 4.0, 0.0, 0.0])
    # Squared distance / 4 = 5, excluding the zero-degree third user's row.
    penalty = model.neighbourhood_loss(batch(model, (1, 3)))
    assert penalty.item() == pytest.approx(5)
    penalty.backward()
    torch.testing.assert_close(
        model.user_embedding.weight.grad[1], torch.tensor([1.0, 2.0, 0.0, 0.0])
    )
    torch.testing.assert_close(
        model.user_embedding.weight.grad[2], torch.tensor([-1.0, -2.0, 0.0, 0.0])
    )
    assert model.user_embedding.weight.grad[3].abs().sum() == 0


@pytest.mark.parametrize("mode,expected", [("query", 2.5), ("target", 25.0)])
def test_context_objectives_use_anchor_item_pair_and_reach_both_contexts(
    native, mode, expected
):
    model = model_for(native, mode)
    graph(model)
    # First item 1 identifies the current context; first item 3 is neighbour's.
    table = torch.nn.Parameter(torch.zeros(7, 4))
    with torch.no_grad():
        table[1] = torch.tensor([3.0, 1.0, 0.0, 0.0])
        table[3] = torch.tensor([0.0, 0.0, 0.0, 0.0])
        model.item_embedding.weight[4] = torch.tensor([2.0, -1.0, 0.0, 0.0])
        model.item_embedding.weight[5].zero_()
    model.forward = MethodType(lambda self, seq, length: table[seq[:, 0]], model)
    penalty = model.neighbourhood_loss(batch(model))
    assert penalty.item() == pytest.approx(expected)
    penalty.backward()
    assert table.grad[1].abs().sum() > 0
    torch.testing.assert_close(table.grad[1], -table.grad[3])
    if mode == "target":
        # margin=(3*2 + 1*(-1))=5, squared=25; shared items receive gradients.
        torch.testing.assert_close(table.grad[1], torch.tensor([20.0, -10.0, 0.0, 0.0]))
        assert model.item_embedding.weight.grad[4].abs().sum() > 0
        torch.testing.assert_close(
            model.item_embedding.weight.grad[4], -model.item_embedding.weight.grad[5]
        )


def test_weighted_sampling_matches_directed_expectation_and_seed(native):
    model = model_for(native, "static")
    model.set_neighbours(
        [[0, 0], [2, 3], [0, 0], [0, 0]],
        [[0.0, 0.0], [0.25, 0.75], [0.0, 0.0], [0.0, 0.0]],
    )
    with torch.no_grad():
        model.user_embedding.weight.zero_()
        model.user_embedding.weight[2].fill_(2)  # distance 4
        model.user_embedding.weight[3].fill_(4)  # distance 16
    interaction = batch(model, (1,) * 20000)
    torch.manual_seed(23)
    first = model.neighbourhood_loss(interaction)
    torch.manual_seed(23)
    torch.testing.assert_close(first, model.neighbourhood_loss(interaction))
    assert first.item() == pytest.approx(0.25 * 4 + 0.75 * 16, abs=0.15)


def test_missing_inputs_and_all_zero_graph(native):
    model = model_for(native, "query")
    with pytest.raises(ValueError, match="set_neighbours"):
        model.calculate_loss(batch(model))
    model.set_neighbours([[0], [0], [0], [0]], [[0.0], [0.0], [0.0], [0.0]])
    loss = model.calculate_loss(batch(model))
    assert torch.isfinite(loss)
    loss.backward()
    model.set_neighbours([[0], [2], [0], [0]], [[0.0], [1.0], [0.0], [0.0]])
    with pytest.raises(ValueError, match="set_train_contexts"):
        model.calculate_loss(batch(model))


@pytest.mark.parametrize(
    "indices,weights,match",
    [
        ([[0], [1], [0], [0]], [[0.0], [1.0], [0.0], [0.0]], "self"),
        ([[0], [0], [0], [0]], [[0.0], [1.0], [0.0], [0.0]], "PAD"),
        ([[0], [4], [0], [0]], [[0.0], [1.0], [0.0], [0.0]], "bounds"),
        ([[0], [2], [0], [0]], [[0.0], [0.2], [0.0], [0.0]], "sum"),
        ([[0], [2], [0], [0]], [[0.0], [float("nan")], [0.0], [0.0]], "finite"),
    ],
)
def test_graph_validation(native, indices, weights, match):
    with pytest.raises(ValueError, match=match):
        model_for(native, "static").set_neighbours(indices, weights)


def test_context_validation_and_nonpersistent_buffers(native):
    model = model_for(native, "query")
    graph(model)
    with pytest.raises(ValueError, match="nonempty"):
        model.set_train_contexts(
            [[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0]], [0, 1, 0, 0]
        )
    with pytest.raises(ValueError, match="prefixes"):
        model.set_train_contexts(
            [[0, 0, 0], [1, 0, 0], [0, 3, 0], [0, 0, 0]], [0, 1, 1, 0]
        )
    with pytest.raises(ValueError, match="bounds"):
        model.set_train_contexts(
            [[0, 0, 0], [1, 0, 0], [7, 0, 0], [0, 0, 0]], [0, 1, 1, 0]
        )
    checkpoint = model.state_dict()
    assert not any(key.startswith(("neighbour_", "train_")) for key in checkpoint)
    restored = model_for(native, "query")
    restored.load_state_dict(checkpoint)
    assert restored.neighbour_indices is None


def test_total_loss_scaling_and_real_backbone_gradients(native):
    model = model_for(native, "target", 0.3).eval()
    graph(model)
    interaction = batch(model)
    query = model.query(interaction)
    pos = model.item_embedding(interaction[model.POS_ITEM_ID])
    neg = model.item_embedding(interaction[model.NEG_ITEM_ID])
    base = model.loss_fct((query * pos).sum(-1), (query * neg).sum(-1))
    penalty = model.neighbourhood_loss(interaction, query, pos, neg)
    loss = model.calculate_loss(interaction)
    torch.testing.assert_close(loss, base + 0.3 * penalty)
    loss.backward()
    assert (
        model.trm_encoder.layer[0].multi_head_attention.query.weight.grad.abs().sum()
        > 0
    )


def test_model_optimizer_and_rng_restore_continue_same_update(native, tmp_path):
    native.config["hidden_dropout_prob"] = 0.2
    native.config["attn_dropout_prob"] = 0.2
    model = model_for(native, "query", 0.2).train()
    graph(model)
    interaction = batch(model, (1, 2))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    def step(net, optim):
        optim.zero_grad()
        loss = net.calculate_loss(interaction)
        loss.backward()
        optim.step()
        return loss.detach()

    step(model, optimizer)
    path = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": torch.get_rng_state(),
        },
        path,
    )
    expected_loss = step(model, optimizer)
    restored = model_for(native, "query", 0.2).train()
    graph(restored)  # External graph/context identity must be verified by the runner.
    restored_optimizer = torch.optim.Adam(restored.parameters(), lr=0.001)
    saved = torch.load(path, weights_only=True)
    restored.load_state_dict(saved["model"])
    restored_optimizer.load_state_dict(saved["optimizer"])
    torch.set_rng_state(saved["rng"])
    torch.testing.assert_close(
        step(restored, restored_optimizer), expected_loss, rtol=0, atol=0
    )
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
