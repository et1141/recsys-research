"""Analytical checks for the small extension of native RecBole SASRec."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from recsysup.data.sequential import load_recbole_sequential
from recsysup.models.sasrec import ProfileSASRec
from recsysup.training.sasrec import SASRecSettings


@pytest.fixture
def native(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    benchmark = SimpleNamespace(
        user_tokens=np.array(["[PAD]", "u1", "u2"]),
        item_tokens=np.array(["[PAD]", "a", "b", "c", "d", "e", "f"]),
        train={1: [1, 2, 3], 2: [2, 1]},
        valid={1: 4, 2: 5},
        test={1: 5, 2: 6},
        manifest_sha256="fixture",
    )
    settings = SASRecSettings(
        embedding_size=4, max_length=3, n_blocks=1, n_heads=2, dropout=0, epochs=1
    )
    try:
        yield load_recbole_sequential(benchmark, tmp_path / "data", settings)
    finally:
        torch.set_num_threads(previous_threads)


def test_user_residual_adds_exact_dot_product_without_changing_backbone(native):
    model = ProfileSASRec(native.config, native.dataset).eval()
    interaction = next(iter(native.train_loader))
    backbone = model.forward(
        interaction[model.ITEM_SEQ], interaction[model.ITEM_SEQ_LEN]
    )
    with torch.no_grad():
        model.user_embedding.weight.fill_(2)
        model.item_embedding.weight.fill_(3)
    # Recompute after changing the tied item table.
    backbone = model.forward(
        interaction[model.ITEM_SEQ], interaction[model.ITEM_SEQ_LEN]
    )
    expected = backbone @ model.item_embedding.weight.T + 24
    torch.testing.assert_close(model.full_sort_predict(interaction), expected)
    torch.testing.assert_close(model.query(interaction), backbone + 2)


def test_profile_penalty_gradient_reaches_neighbor_user_only(native):
    model = ProfileSASRec(native.config, native.dataset).eval()
    model.profile_weight = 0.5
    # Fixed zero item scores isolate the profile penalty from BPR gradients.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.user_embedding.weight[1, 0] = 2
        model.user_embedding.weight[2, 0] = 0
    indices = torch.tensor([[0], [2], [1]])
    weights = torch.tensor([[0.0], [1.0], [1.0]])
    model.set_neighbours(indices, weights)
    interaction = next(iter(native.train_loader))
    interaction = interaction[interaction[model.USER_ID] == 1]
    loss = model.calculate_loss(interaction)
    # Native BPR has epsilon inside log; isolate against the same zero-score baseline.
    zero = torch.zeros(len(interaction))
    base = model.loss_fct(zero, zero)
    assert (loss - base).item() == pytest.approx(2.0)
    loss.backward()
    assert model.user_embedding.weight.grad is not None
    torch.testing.assert_close(
        model.user_embedding.weight.grad[:, 0], torch.tensor([0.0, 2.0, -2.0])
    )


def test_profile_loss_requires_neighbours(native):
    model = ProfileSASRec(native.config, native.dataset)
    model.profile_weight = 0.1
    with pytest.raises(ValueError, match="neighbours"):
        model.calculate_loss(next(iter(native.train_loader)))


def test_numpy_neighbours_restore_into_fresh_native_checkpoint_model(native):
    model = ProfileSASRec(native.config, native.dataset).eval()
    model.set_neighbours(np.array([[0], [2], [1]]), np.array([[0.0], [1.0], [1.0]]))
    restored = ProfileSASRec(native.config, native.dataset).eval()
    restored.load_state_dict(model.state_dict())
    interaction = next(iter(native.train_loader))
    torch.testing.assert_close(
        restored.full_sort_predict(interaction), model.full_sort_predict(interaction)
    )
    assert restored.neighbour_indices.shape == (3, 1)


def test_native_ce_loss_accepts_positive_only_batch(native):
    from torch import nn

    native.config["loss_type"] = "CE"
    model = ProfileSASRec(native.config, native.dataset).eval()
    interaction = native.train_loader.dataset.inter_feat[:2]
    assert model.NEG_ITEM_ID not in interaction
    expected = nn.functional.cross_entropy(
        model.query(interaction) @ model.item_embedding.weight.T,
        interaction[model.POS_ITEM_ID],
    )
    loss = model.calculate_loss(interaction)
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert model.user_embedding.weight.grad is not None
