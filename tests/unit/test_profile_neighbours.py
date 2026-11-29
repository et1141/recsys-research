"""Independent graph examples, analytic gradients, and native loading without fitting."""

import hashlib
import json

import numpy as np
import pytest
import torch

from recsysup.data.profile_neighbours import (
    build_neighbours,
    main,
    save_graph,
    validate_csr,
)
from recsysup.data.text_profiles import cosine_neighbours
from recsysup.models.profile import ProfileLoss, similarity_penalty
from recsysup.training import recbole_run
from recsysup.training.config import ModelConfig, RunConfig
from recsysup.training.ranking import BPRSettings, load_benchmark


@pytest.mark.parametrize(
    "selection,k,tau,expected",
    [
        ("topk", 3, None, [2, 3, 4]),
        ("threshold", None, 0.6, [2, 3]),
        ("topk_threshold", 1, 0.6, [2]),
    ],
)
@pytest.mark.parametrize("weighting", ["uniform", "cosine"])
def test_independent_selection_and_weights(selection, k, tau, expected, weighting):
    # Unit cosines from user 1: 1, .6, .28, 0, -1, missing.
    profiles = [[9, 0], [1, 0], [1, 0], [3, 4], [7, 24], [0, 1], [-1, 0], [0, 0]]
    ptr, ids, weights = build_neighbours(
        profiles,
        selection=selection,
        k=k,
        threshold=tau,
        weighting=weighting,
        block_size=2,
    )
    a, b = ptr[1:3]
    assert ids[a:b].tolist() == expected
    raw = np.array([1, 0.6, 0.28][: len(expected)])
    expected_weights = (
        np.ones(len(expected)) / len(expected)
        if weighting == "uniform"
        else raw / raw.sum()
    )
    np.testing.assert_allclose(weights[a:b], expected_weights, rtol=1e-6)
    assert ptr[1] == 0  # Nonzero padding profile is still excluded.
    assert not np.any(ids == 0)
    assert ptr[-1] == ptr[-2]  # Missing profile has no outgoing edges.


def test_threshold_no_cap_positive_only_and_ties():
    profiles = np.ones((27, 1))
    ptr, ids, _ = build_neighbours(profiles, selection="threshold", k=None, threshold=1)
    assert ptr[2] - ptr[1] == 25
    assert ids[ptr[1] : ptr[2]].tolist() == list(range(2, 27))
    ptr, ids, _ = build_neighbours(
        [[0, 0], [1, 0], [0, 1], [-1, 0]], selection="threshold", k=None, threshold=0
    )
    assert ptr[2] == ptr[1]  # Orthogonal and negative cosines are excluded.
    assert len(ids) == 0


@pytest.mark.parametrize(
    "options",
    [
        {"selection": "bad"},
        {"weighting": "bad"},
        {"k": 0},
        {"k": 1.5},
        {"k": True},
        {"threshold": 0.5},
        {"selection": "threshold", "threshold": 0.5},
        {"selection": "threshold", "k": None},
        {"selection": "threshold", "k": None, "threshold": float("nan")},
        {"selection": "threshold", "k": None, "threshold": 1.1},
        {"block_size": 0},
    ],
)
def test_invalid_options(options):
    with pytest.raises(ValueError):
        build_neighbours(np.eye(3), **options)


def test_legacy_top20_recipe_regression():
    # Historical arrays retain exact order, padding, and FP32 weights.
    profiles = np.array([[0, 0], [1, 0], [1, 0], [3, 4], [-1, 0]], dtype=np.float32)
    ids, weights = cosine_neighbours(profiles)
    expected_ids = np.zeros((5, 20), dtype=np.int64)
    expected_ids[1, :2], expected_ids[2, :2], expected_ids[3, :2] = (
        [2, 3],
        [1, 3],
        [1, 2],
    )
    expected_weights = np.zeros((5, 20), dtype=np.float32)
    expected_weights[1:3, :2] = np.array([1, 0.6], dtype=np.float32) / np.float32(1.6)
    expected_weights[3, :2] = 0.5
    np.testing.assert_array_equal(ids, expected_ids)
    np.testing.assert_array_equal(weights, expected_weights)
    ptr, new_ids, new_weights = build_neighbours(profiles)
    for u in range(5):
        count = ptr[u + 1] - ptr[u]
        np.testing.assert_array_equal(new_ids[ptr[u] : ptr[u + 1]], ids[u, :count])
        np.testing.assert_allclose(
            new_weights[ptr[u] : ptr[u + 1]], weights[u, :count], rtol=1e-6
        )


class LossFixture(ProfileLoss):
    def __init__(self):
        super().__init__()
        self.n_users, self.device = 4, torch.device("cpu")
        self.init_profiles({"similarity_weight": 1})


def test_sparse_loss_gradient_checkpoint_and_legacy_restore():
    model = LossFixture()
    graph = ([0, 0, 2, 2, 2], [2, 3], [0.25, 0.75])
    model.set_neighbours_csr(*graph)
    x = torch.tensor([[0.0], [1.0], [3.0], [7.0]], requires_grad=True)
    anchors = torch.tensor([1, 1, 2])
    loss = model.profile_loss(x, anchors)
    assert loss.item() == 25
    loss.backward()
    assert x.grad[:, 0].tolist() == [0, -10, 2.5, 7.5]
    dense_x = x.detach().clone().requires_grad_()
    dense_ids = torch.tensor([[0, 0], [2, 3], [0, 0], [0, 0]])
    dense_w = torch.tensor([[0, 0], [0.25, 0.75], [0, 0], [0, 0]])
    dense_loss = similarity_penalty(dense_x, anchors, dense_ids, dense_w)
    dense_loss.backward()
    assert torch.equal(x.grad, dense_x.grad)
    restored = LossFixture()
    restored.load_state_dict(model.state_dict(), strict=True)
    assert restored.profile_loss(x, anchors).item() == 25
    legacy = {"neighbour_indices": dense_ids, "neighbour_weights": dense_w}
    restored.load_state_dict(legacy, strict=True)
    assert restored.profile_loss(x, anchors).item() == 25
    bad = {**legacy, "neighbour_indices": dense_ids.float()}
    with pytest.raises(ValueError, match="integers"):
        restored.load_state_dict(bad)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        restored.load_state_dict({**legacy, "unrecognized": torch.tensor(1)})


def test_empty_graph_is_installed_and_missing_graph_rejected():
    model = LossFixture()
    x = torch.randn(4, 2, requires_grad=True)
    with pytest.raises(ValueError, match="requires neighbours"):
        model.profile_loss(x, torch.tensor([1]))
    model.set_neighbours_csr([0] * 5, np.array([], dtype=int), [])
    model.profile_loss(x, torch.tensor([1])).backward()
    assert torch.equal(x.grad, torch.zeros_like(x))
    restored = LossFixture()
    restored.load_state_dict(model.state_dict())
    assert restored.profile_loss(x, torch.tensor([1])).item() == 0


@pytest.mark.parametrize(
    "graph",
    [
        ([0, 0, 2, 2, 2], [2, 2], [0.5, 0.5]),
        ([0, 0, 1, 1, 1], [1], [1]),
        ([0, 0, 1, 1, 1], [0], [1]),
        ([0, 0, 1, 1, 1], [2.5], [1]),
        ([0, 0, 1, 1, 1], [2], [0.5]),
        ([0, 0, 1, 1, 1], [2], [float("nan")]),
        ([0, 0, 1, 1, 1], [2], [0]),
        ([0, 0, 3, 2, 2], [2, 3], [0.5, 0.5]),
        (np.array([0, 0, 2, 1, 1], dtype=np.uint64), [2], [1]),
        ([0, 0, 2, 2, 2], [2, 3], [1e-100, 1]),
    ],
)
def test_malformed_csr_rejected(graph):
    with pytest.raises(ValueError):
        validate_csr(*graph, 4)


def test_high_degree_sparse_aggregation(monkeypatch):
    # 600 users above threshold; no rectangular degree padding or edge-vector gather.
    graph = build_neighbours(
        np.ones((601, 1)), selection="threshold", k=None, threshold=1, block_size=7
    )
    model = LossFixture()
    model.n_users = 601
    model.set_neighbours_csr(*graph)
    assert model.neighbour_indices.ndim == 1
    calls = []
    original = torch.sparse.mm

    def inspect(matrix, embeddings):
        calls.append((matrix.layout, embeddings.shape))
        return original(matrix, embeddings)

    monkeypatch.setattr(torch.sparse, "mm", inspect)
    x = torch.randn(601, 3, requires_grad=True)
    model.profile_loss(x, torch.tensor([1, 500])).backward()
    assert calls == [(torch.sparse_csr, torch.Size([601, 3]))]
    assert torch.isfinite(x.grad).all()


def test_cli_artifact(tmp_path, capsys):
    source, output = tmp_path / "profiles.npz", tmp_path / "graph.npz"
    np.savez(source, profiles=[[0, 0], [1, 0], [1, 0]], user_tokens=["[PAD]", "a", "b"])
    args = [str(source), str(output), "--selection", "threshold", "--threshold", "1"]
    assert main(args) == 0
    metadata = json.loads(capsys.readouterr().out)
    assert (
        metadata["profile_source_sha256"]
        == hashlib.sha256(source.read_bytes()).hexdigest()
    )
    assert metadata["statistics"]["edges"] == 2
    with pytest.raises(FileExistsError):
        main(args)


@pytest.mark.parametrize("name", ["ProfileBPR", "ProfileLightGCN"])
@pytest.mark.parametrize("compact", [True, False])
def test_actual_models_load_same_graph_without_training(
    name, compact, ranking_data, tmp_path, monkeypatch
):
    benchmark = load_benchmark(ranking_data, "fixture", BPRSettings())
    path = tmp_path / "graph.npz"
    if compact:
        save_graph(
            path,
            ([0, 0, 1, 2], [2, 1], [1.0, 1.0]),
            benchmark.user_tokens,
            {
                "profile_source_sha256": "a" * 64,
                "profile_source": "portable/profiles.npz",
                "selection": "topk",
                "k": 20,
                "threshold": None,
                "weighting": "cosine",
            },
        )
    else:
        np.savez(
            path,
            indices=[[0], [2], [1]],
            weights=[[0.0], [1.0], [1.0]],
            user_tokens=benchmark.user_tokens.astype(str),
        )
    output = tmp_path / "output"
    output.mkdir()
    params = {
        "use_gpu": False,
        "benchmark_filename": ["train", "valid", "test"],
        "load_col": {"inter": ["user_id", "item_id"]},
        "filter_inter_by_user_or_item": False,
        "metrics": ["NDCG"],
        "topk": [10],
        "valid_metric": "NDCG@10",
        "similarity_weight": 1,
        "profile_neighbours": str(path),
        "embedding_size": 1,
        "eval_args": {"mode": "full", "order": "TO", "group_by": "user"},
    }
    config = RunConfig(
        "000-synthetic-fixture",
        "profiles",
        0,
        "fixture",
        "1",
        "fixture",
        "custom-fixture",
        "1",
        ModelConfig(name, params),
    )

    def inspect(native, model, train, valid, test, run_dir):
        x = torch.tensor([[0.0], [1.0], [3.0]], requires_grad=True)
        loss = model.profile_loss(x, torch.tensor([1]))
        assert loss.item() == 4
        loss.backward()
        assert x.grad[:, 0].tolist() == [0, -4, 4]
        restored = type(model)(native, train.dataset)
        restored.load_state_dict(model.state_dict(), strict=True)
        assert restored.profile_loss(x, torch.tensor([1])).item() == 4
        return {"inspected": 1.0}

    monkeypatch.setattr(recbole_run, "_fit", inspect)
    assert recbole_run.train_recbole(config, tmp_path, output) == {"inspected": 1.0}
    identity = json.loads((output / "profile-identity.json").read_text())
    assert identity["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    "field",
    [
        "selection",
        "k",
        "threshold",
        "weighting",
        "profile_source",
        "profile_source_sha256",
        "format",
        "cosine_precision",
        "weight_precision",
        "threshold_comparison",
        "statistics",
    ],
)
def test_loader_rejects_missing_compact_recipe_fields(tmp_path, field):
    _assert_bad_metadata_rejected(tmp_path, missing=field)


@pytest.mark.parametrize(
    "field,value",
    [
        ("selection", []),
        ("selection", "unsupported"),
        ("weighting", {}),
        ("weighting", "softmax"),
        ("k", True),
        ("k", 1.5),
        ("threshold", 0.7),
        ("profile_source", " "),
        ("profile_source", 7),
        ("profile_source_sha256", "x" * 64),
        ("format", "profile-csr-v2"),
        ("cosine_precision", "float32"),
        ("weight_precision", "float64"),
        ("threshold_comparison", "cosine>threshold"),
        ("statistics", {"edges": 999}),
        ("statistics", None),
        ("block_size", "256"),
    ],
)
def test_loader_rejects_invalid_compact_recipe(tmp_path, field, value):
    _assert_bad_metadata_rejected(tmp_path, replacement=(field, value))


def _complete_recipe():
    return {
        "selection": "topk",
        "k": 20,
        "threshold": None,
        "weighting": "cosine",
        "profile_source": "source/on/another/machine/profiles.npz",
        "profile_source_sha256": "a" * 64,
    }


def _assert_bad_metadata_rejected(tmp_path, *, missing=None, replacement=None):
    from types import SimpleNamespace

    graph = ([0, 0, 1, 2], [2, 1], [1.0, 1.0])
    tokens = ["[PAD]", "a", "b"]
    original = tmp_path / "original.npz"
    metadata = save_graph(original, graph, tokens, _complete_recipe())
    if missing:
        metadata.pop(missing)
    if replacement:
        metadata[replacement[0]] = replacement[1]
    path = tmp_path / "malformed.npz"
    np.savez(
        path,
        indptr=graph[0],
        indices=graph[1],
        weights=graph[2],
        user_tokens=tokens,
        metadata=json.dumps(metadata),
    )
    dataset = SimpleNamespace(field2id_token={"user_id": np.array(tokens)})
    native = {"profile_neighbours": str(path), "USER_ID_FIELD": "user_id"}
    with pytest.raises(ValueError):
        recbole_run._load_neighbours(None, native, tmp_path, dataset, tmp_path)


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"profile_source_sha256": "a" * 64},
        {**_complete_recipe(), "selection": "threshold"},
        {**_complete_recipe(), "cosine_precision": "float32"},
        {**_complete_recipe(), "statistics": {"edges": 777}},
        {**_complete_recipe(), "profile_source": ""},
    ],
)
def test_save_requires_complete_consistent_recipe(tmp_path, metadata):
    path = tmp_path / "invalid.npz"
    with pytest.raises(ValueError):
        save_graph(
            path, ([0, 0, 1, 2], [2, 1], [1.0, 1.0]), ["[PAD]", "a", "b"], metadata
        )
    assert not path.exists()


@pytest.mark.parametrize("metadata", [[], None, "recipe", 123])
def test_loader_rejects_nonmapping_metadata(tmp_path, metadata):
    from recsysup.data.profile_neighbours import validate_metadata

    with pytest.raises(TypeError, match="mapping"):
        validate_metadata(metadata, ([0, 0], [], []))


@pytest.mark.parametrize("compact", [True, False])
@pytest.mark.parametrize("integer_dtype", [torch.uint64, torch.int16])
def test_checkpoint_canonicalizes_numeric_graph_buffers(compact, integer_dtype):
    model = LossFixture()
    if compact:
        model.set_neighbours_csr([0, 0, 2, 2, 2], [2, 3], [0.25, 0.75])
    else:
        model.set_neighbours(
            [[0, 0], [2, 3], [0, 0], [0, 0]], [[0, 0], [0.25, 0.75], [0, 0], [0, 0]]
        )
    checkpoint = model.state_dict()
    checkpoint["neighbour_indices"] = checkpoint["neighbour_indices"].to(integer_dtype)
    checkpoint["neighbour_weights"] = checkpoint["neighbour_weights"].double()
    if compact:
        checkpoint["neighbour_indptr"] = checkpoint["neighbour_indptr"].to(
            integer_dtype
        )
    else:
        checkpoint.pop("neighbour_indptr")  # True legacy strict-load path.
    restored = LossFixture()
    restored.load_state_dict(checkpoint, strict=True)
    assert restored.neighbour_indptr.dtype == torch.int64
    assert restored.neighbour_indices.dtype == torch.int64
    assert restored.neighbour_weights.dtype == torch.float32
    x = torch.tensor([[0.0], [1.0], [3.0], [7.0]], requires_grad=True)
    assert restored.profile_loss(x, torch.tensor([1])).item() == 25
    restored.profile_loss(x, torch.tensor([1])).backward()
    assert x.grad[:, 0].tolist() == [0, -10, 2.5, 7.5]
    second_restore = LossFixture()
    second_restore.load_state_dict(restored.state_dict(), strict=True)
    assert second_restore.profile_loss(x, torch.tensor([1])).item() == 25
