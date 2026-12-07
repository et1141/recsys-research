"""Neighbour query/target consistency on native SASRec and GRU4Rec."""

import numpy as np
import pytest
import torch
from test_models_profile import fit_two_epochs, ring, tiny_recbole

from recsysup.models.sequential import NeighbourGRU4Rec, NeighbourSASRec
from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.model.sequential_recommender.gru4rec import GRU4Rec
from recbole.model.sequential_recommender.sasrec import SASRec

MODELS = {
    "SASRec": (
        SASRec,
        NeighbourSASRec,
        {
            "n_layers": 1,
            "n_heads": 2,
            "hidden_size": 8,
            "inner_size": 16,
            "hidden_dropout_prob": 0.2,
            "attn_dropout_prob": 0.2,
        },
    ),
    "GRU4Rec": (
        GRU4Rec,
        NeighbourGRU4Rec,
        {"embedding_size": 8, "hidden_size": 8, "dropout_prob": 0.2},
    ),
}
MAX_LEN = 4


@pytest.fixture(scope="module", params=list(MODELS))
def sequential(request, tmp_path_factory):
    native, cls, params = MODELS[request.param]
    params = {**params, "MAX_ITEM_LIST_LENGTH": MAX_LEN}
    data = tiny_recbole(tmp_path_factory.mktemp(request.param), request.param, params)
    return (native, cls, *data)


def contexts(dataset, n_users):
    """Last MAX_LEN training targets per user (a stand-in for the views' contexts)."""
    sequences = np.zeros((n_users, MAX_LEN), dtype=np.int64)
    lengths = np.zeros(n_users, dtype=np.int64)
    history = {}
    feat = dataset.inter_feat
    for user, item in zip(
        feat["user_id"].tolist(), feat["item_id"].tolist(), strict=True
    ):
        history.setdefault(user, []).append(item)
    for user, items in history.items():
        sequences[user, : len(items[-MAX_LEN:])] = items[-MAX_LEN:]
        lengths[user] = len(items[-MAX_LEN:])
    return sequences, lengths


def build(cls, config, dataset, train, weight, mode="query", graph=None):
    config["similarity_weight"], config["neighbour_mode"] = weight, mode
    torch.manual_seed(7)
    model = cls(config, dataset)
    model.set_train_contexts(*contexts(train.dataset, dataset.user_num))
    model.set_neighbours(*(ring() if graph is None else graph))
    return model


@pytest.mark.parametrize("mode", ["query", "target"])
def test_zero_weight_equals_native_loss_predictions_and_rng(sequential, mode):
    native_cls, cls, config, dataset, train, *_ = sequential
    batch = next(iter(train))
    torch.manual_seed(7)
    native = native_cls(config, dataset)
    model = build(cls, config, dataset, train, 0.0, mode)
    assert model.state_dict().keys() == native.state_dict().keys()
    torch.manual_seed(1)  # training mode: dropout consumes the RNG
    expected = native.calculate_loss(batch)
    native_rng = torch.get_rng_state()
    torch.manual_seed(1)
    parts = model.loss_components(batch)
    assert torch.equal(torch.get_rng_state(), native_rng)
    assert torch.equal(parts["base"], expected)
    assert parts["profile"].item() == 0 and parts["profile"].requires_grad
    torch.manual_seed(1)
    assert torch.equal(model.calculate_loss(batch), expected)
    native.eval(), model.eval()
    assert torch.equal(model.full_sort_predict(batch), native.full_sort_predict(batch))


@pytest.mark.parametrize("mode", ["query", "target"])
def test_penalty_reaches_anchor_and_neighbour_paths(sequential, mode):
    _, cls, config, dataset, train, *_ = sequential
    batch = next(iter(train))
    model = build(cls, config, dataset, train, 0.5, mode)
    query = model.forward(batch["item_id_list"], batch["item_length"])
    query = query.detach().requires_grad_()  # parameters now see only the neighbour
    items = tuple(
        model.item_embedding(batch[k]).detach() for k in ("item_id", "neg_item_id")
    )
    margin = (query * items[0]).sum(-1) - (query * items[1]).sum(-1)
    penalty = model.neighbour_loss(batch, query, margin, items)
    assert torch.isfinite(penalty) and penalty > 0
    penalty.backward()
    assert query.grad.abs().sum() > 0
    backbone = [
        p.grad
        for name, p in model.named_parameters()
        if name != "item_embedding.weight"
    ]
    assert any(g is not None and g.abs().sum() > 0 for g in backbone)
    model.zero_grad()
    torch.manual_seed(3)
    parts = model.loss_components(batch)
    torch.manual_seed(3)
    torch.testing.assert_close(
        model.calculate_loss(batch), parts["base"] + 0.5 * parts["profile"]
    )


def test_query_penalty_hand_value_and_zero_degree_rows(sequential):
    _, cls, config, dataset, train, *_ = sequential
    batch = next(iter(train))
    users = batch["user_id"]
    indices, weights = ring()
    weights[users[0].item()] = 0  # anchor without neighbours
    indices[users[0].item()] = 0
    model = build(cls, config, dataset, train, 1.0, "query", (indices, weights)).eval()
    with torch.no_grad():
        query = model.forward(batch["item_id_list"], batch["item_length"])
        penalty = model.loss_components(batch)["profile"]
        eligible = users != users[0]
        neighbours = torch.as_tensor(indices)[users[eligible], 0]
        other = model.forward(
            model.train_sequences[neighbours], model.train_lengths[neighbours]
        )
    expected = (query[eligible] - other).square().mean()
    torch.testing.assert_close(penalty, expected)
    # A batch made only of zero-degree anchors gives zero and samples nothing.
    model.set_neighbours(np.zeros_like(indices), np.zeros_like(weights))
    state = torch.get_rng_state()
    assert model.loss_components(batch)["profile"].item() == 0
    assert torch.equal(torch.get_rng_state(), state)


def test_validation(sequential):
    _, cls, config, dataset, train, *_ = sequential
    with pytest.raises(ValueError, match="neighbour_mode"):
        build(cls, config, dataset, train, 0.5, "residual")
    with pytest.raises(ValueError, match="neighbour_mode"):
        build(cls, config, dataset, train, 0.5, None)
    build(cls, config, dataset, train, 0.0, None)  # baseline needs no mode
    with pytest.raises(ValueError, match="similarity_weight"):
        build(cls, config, dataset, train, float("nan"))
    model = build(cls, config, dataset, train, 0.5)
    sequences, lengths = contexts(train.dataset, dataset.user_num)
    bad = sequences.copy()
    bad[1, 0] = 0
    with pytest.raises(ValueError, match="prefixes"):
        model.set_train_contexts(bad, lengths)
    empty = lengths.copy()
    empty[2] = 0
    sequences[2] = 0
    with pytest.raises(ValueError, match="nonempty"):
        model.set_train_contexts(sequences, empty)


@pytest.mark.parametrize("mode", ["query", "target"])
def test_two_epoch_fit(sequential, mode, tmp_path):
    _, cls, config, dataset, train, valid, test = sequential
    model = build(cls, config, dataset, train, 0.1, mode)
    fit_two_epochs(tmp_path, config, model, train, valid, test)
