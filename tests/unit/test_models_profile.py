"""Mean profile penalty on native BPR and LightGCN."""

import math
import random
import sys
from contextlib import chdir
from unittest import mock

import numpy as np
import pytest
import torch

from recsysup.models.lightgcn import LightGCN
from recsysup.models.profile import (
    ProfileBPR,
    ProfileLightGCN,
    similarity_penalty,
    validate_neighbours,
)
from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.config import Config
from recbole.data import create_dataset, data_preparation
from recbole.model.general_recommender.bpr import BPR
from recbole.trainer import Trainer

N_USERS = 12  # real users; internal ids 1..N_USERS, 0 = PAD


def tiny_recbole(tmp_path, model, params):
    """Tiny timestamped atomic dataset, leave-last-two split, full ranking."""
    rng = random.Random(3)
    lines = ["user_id:token\titem_id:token\ttimestamp:float"]
    for user in range(N_USERS):
        items = rng.sample(range(20), 7)
        lines += [f"u{user:02d}\ti{item:02d}\t{t}" for t, item in enumerate(items)]
    (tmp_path / "tiny").mkdir()
    (tmp_path / "tiny" / "tiny.inter").write_text("\n".join(lines) + "\n")
    config_dict = {
        "data_path": str(tmp_path),
        "checkpoint_dir": str(tmp_path / "saved"),
        "eval_args": {
            "split": {"LS": "valid_and_test"},
            "order": "TO",
            "group_by": "user",
            "mode": "full",
        },
        "train_neg_sample_args": {"distribution": "uniform", "sample_num": 1},
        "loss_type": "BPR",
        "load_col": None,
        "metrics": ["NDCG"],
        "topk": [10],
        "valid_metric": "NDCG@10",
        "epochs": 2,
        "train_batch_size": 16,
        "eval_batch_size": 256,
        "use_gpu": False,
        "device": "cpu",
        "seed": 0,
        "show_progress": False,
        **params,
    }
    with mock.patch.object(sys, "argv", sys.argv[:1]):
        config = Config(model=model, dataset="tiny", config_dict=config_dict)
    dataset = create_dataset(config)
    train, valid, test = data_preparation(config, dataset)
    return config, dataset, train, valid, test


def ring(n_users=N_USERS + 1):
    """Each real user's single neighbour is the next real user; PAD row empty."""
    indices = np.array([[0]] + [[u % (n_users - 1) + 1] for u in range(1, n_users)])
    return indices, (indices > 0).astype(np.float32)


def fit_two_epochs(tmp_path, config, model, train, valid, test):
    with chdir(tmp_path):  # RecBole's TensorBoard writes to the working directory
        trainer = Trainer(config, model)
        trainer.fit(train, valid, saved=False, show_progress=False)
        result = trainer.evaluate(test, load_best_model=False)
    assert trainer.start_epoch == 0 and len(trainer.train_loss_dict) == 2
    assert all(math.isfinite(v) for v in trainer.train_loss_dict.values())
    assert all(math.isfinite(v) for v in result.values())


@pytest.fixture(scope="module", params=["BPR", "LightGCN"])
def general(request, tmp_path_factory):
    params = {"embedding_size": 4, "l2": 0.0, "n_layers": 2, "reg_weight": 1e-4}
    model = request.param
    native = {"BPR": (BPR, ProfileBPR), "LightGCN": (LightGCN, ProfileLightGCN)}
    data = tiny_recbole(tmp_path_factory.mktemp(model), model, params)
    return (*native[model], *data)


def build(cls, config, dataset, weight, graph=True):
    config["similarity_weight"] = weight
    torch.manual_seed(7)
    model = cls(config, dataset)
    if graph:
        model.set_neighbours(*ring())
    return model


def test_penalty_matches_hand_value_and_skips_zero_degree_users():
    embeddings = torch.tensor([[0.0, 0], [1, 0], [0, 2], [3, 1]], requires_grad=True)
    indices = torch.tensor([[0, 0], [2, 3], [1, 0], [0, 0]])
    weights = torch.tensor([[0.0, 0], [0.5, 0.5], [1, 0], [0, 0]])
    # u1: ||(1,0) - (1.5,1.5)||^2 = 2.5; u2: ||(0,2) - (1,0)||^2 = 5; u3 has no edges.
    penalty = similarity_penalty(
        embeddings, torch.tensor([1, 1, 2, 3]), indices, weights
    )
    assert penalty.item() == pytest.approx(3.75)
    penalty.backward()
    assert embeddings.grad[3].abs().sum() > 0  # u3 is reached only as a neighbour
    only_zero = similarity_penalty(embeddings, torch.tensor([3, 0]), indices, weights)
    assert only_zero.item() == 0 and only_zero.requires_grad


@pytest.mark.parametrize(
    ("indices", "weights", "match"),
    [
        ([[0], [2]], [[0.0], [1.0]], "shape"),
        ([[0], [2], [1]], [[0.0], [0.5], [1.0]], "sum to zero or one"),
        ([[0], [1], [1]], [[0.0], [1.0], [1.0]], "self"),
        ([[0], [0], [1]], [[0.0], [1.0], [1.0]], "PAD"),
        ([[1], [2], [1]], [[1.0], [1.0], [1.0]], "PAD"),
        ([[0], [2], [1]], [[0.0], [np.nan], [1.0]], "finite"),
        ([[0], [2], [3]], [[0.0], [1.0], [1.0]], "outside"),
        ([[0.0], [2.0], [1.0]], [[0.0], [1.0], [1.0]], "integers"),
    ],
)
def test_neighbour_validation(indices, weights, match):
    with pytest.raises(ValueError, match=match):
        validate_neighbours(np.array(indices), np.array(weights), 3)


def test_invalid_weights_rejected(general):
    _, cls, config, dataset, *_ = general
    for weight in (-0.1, math.inf):
        with pytest.raises(ValueError, match="similarity_weight"):
            build(cls, config, dataset, weight, graph=False)
    with pytest.raises(ValueError, match="set_neighbours"):
        build(cls, config, dataset, 0.5, graph=False).calculate_loss(
            next(iter(general[4]))
        )


def test_zero_weight_equals_native_loss_predictions_and_rng(general):
    native_cls, cls, config, dataset, train, *_ = general
    batch = next(iter(train))
    torch.manual_seed(7)
    native = native_cls(config, dataset)
    model = build(cls, config, dataset, 0.0)
    assert model.state_dict().keys() == native.state_dict().keys()
    torch.manual_seed(1)
    expected = native.calculate_loss(batch)
    native_rng = torch.get_rng_state()
    torch.manual_seed(1)
    parts = model.loss_components(batch)
    assert torch.equal(torch.get_rng_state(), native_rng)
    assert torch.equal(parts["base"], expected)
    assert parts["profile"].item() == 0 and parts["profile"].requires_grad
    assert torch.equal(model.calculate_loss(batch), expected)
    native.eval(), model.eval()
    assert torch.equal(model.full_sort_predict(batch), native.full_sort_predict(batch))


def test_penalty_is_scaled_and_reaches_anchor_and_neighbour(general):
    _, cls, config, dataset, train, *_ = general
    batch = next(iter(train))
    model = build(cls, config, dataset, 0.5)
    parts = model.loss_components(batch)
    users = batch[model.USER_ID]
    torch.testing.assert_close(
        model.calculate_loss(batch), parts["base"] + 0.5 * parts["profile"]
    )
    # LightGCN: final propagated vectors; BPR: the user table.
    lightgcn = cls is ProfileLightGCN
    vectors = model.forward()[0] if lightgcn else model.user_embedding.weight
    indices, weights = (torch.as_tensor(a) for a in ring())
    expected = similarity_penalty(vectors, users, indices, weights.float())
    torch.testing.assert_close(parts["profile"], expected)
    assert torch.isfinite(parts["profile"]) and parts["profile"] > 0
    parts["profile"].backward()
    grad = model.user_embedding.weight.grad
    anchor = users[0]
    neighbour = indices[anchor, 0]
    assert grad[anchor].abs().sum() > 0 and grad[neighbour].abs().sum() > 0
    assert grad[0].abs().sum() == 0


def test_lightgcn_propagates_once_per_loss(general):
    _, cls, config, dataset, train, *_ = general
    if cls is not ProfileLightGCN:
        pytest.skip("LightGCN only")
    batch = next(iter(train))
    model = build(cls, config, dataset, 0.5)
    with mock.patch.object(
        LightGCN.__mro__[1], "forward", autospec=True, side_effect=LightGCN.forward
    ) as native_forward:
        model.calculate_loss(batch)
    assert native_forward.call_count == 1
    assert model.propagated is None  # no graph kept between batches


def test_bpr_l2_is_sampled_squared_norm(general):
    _, cls, config, dataset, train, *_ = general
    if cls is not ProfileBPR:
        pytest.skip("BPR only")
    batch = next(iter(train))
    config["l2"] = 0.3
    model = build(cls, config, dataset, 0.0)
    config["l2"] = 0.0
    users, pos, neg = (batch[k] for k in ("user_id", "item_id", "neg_item_id"))
    norms = (
        model.user_embedding(users).square().sum()
        + model.item_embedding(pos).square().sum()
        + model.item_embedding(neg).square().sum()
    ) / len(users)
    torch.testing.assert_close(
        model.loss_components(batch)["base"],
        BPR.calculate_loss(model, batch) + 0.3 * norms,
    )


def test_two_epoch_fit(general, tmp_path):
    _, cls, config, dataset, train, valid, test = general
    fit_two_epochs(
        tmp_path, config, build(cls, config, dataset, 0.1), train, valid, test
    )


def test_bpr_inv_degree_penalty_weighting_matches_analytic(general):
    _, cls, config, dataset, train, *_ = general
    if cls is not ProfileBPR:
        pytest.skip("BPR only")
    batch = next(iter(train))
    config["penalty_weighting"] = "inv_degree"
    try:
        model = build(cls, config, dataset, 0.5)
    finally:
        config["penalty_weighting"] = None
    users = batch[model.USER_ID].unique()
    users = users[model.neighbour_weights[users].sum(dim=1) > 0]
    counts = torch.bincount(
        dataset.inter_feat[model.USER_ID], minlength=model.n_users
    ).float()
    emb = model.user_embedding.weight
    means = (
        emb[model.neighbour_indices[users]] * model.neighbour_weights[users, :, None]
    ).sum(dim=1)
    expected = (
        (emb[users] - means).square().sum(dim=1) * (1.0 / counts[users].clamp_min(1.0))
    ).mean()
    torch.testing.assert_close(model.loss_components(batch)["profile"], expected)

    config["penalty_weighting"] = "bogus"
    try:
        with pytest.raises(ValueError, match="penalty_weighting"):
            build(cls, config, dataset, 0.5)
    finally:
        config["penalty_weighting"] = None
