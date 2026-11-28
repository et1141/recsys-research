"""Native RecBole sequential boundaries and a tiny CPU training diagnostic."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from recsysup.data.sequential import load_recbole_sequential
from recsysup.training.sasrec import SASRecSettings, build_model, train_sasrec


def benchmark():
    return SimpleNamespace(
        user_tokens=np.array(["[PAD]", "u1", "u2"]),
        item_tokens=np.array(["[PAD]", "a", "b", "c", "d", "e", "f"]),
        train={1: [1, 2, 3], 2: [2, 1]},
        valid={1: 4, 2: 5},
        test={1: 5, 2: 6},
        manifest_sha256="fixture-manifest",
    )


def settings(**kwargs):
    defaults: dict[str, Any] = {
        "embedding_size": 4,
        "max_length": 3,
        "n_blocks": 1,
        "n_heads": 2,
        "dropout": 0,
        "epochs": 1,
    }
    defaults.update(kwargs)
    return SASRecSettings(**defaults)


def test_native_prefixes_preserve_chronological_boundaries(tmp_path):
    native = load_recbole_sequential(benchmark(), tmp_path / "data", settings())

    def decoded(loader):
        rows = loader.dataset.inter_feat
        return [
            (
                str(native.user_tokens[u]),
                [str(native.item_tokens[i]) for i in seq if i],
                str(native.item_tokens[target]),
            )
            for u, seq, target in zip(
                rows["user_id"].tolist(),
                rows["item_id_list"].tolist(),
                rows["item_id"].tolist(),
                strict=True,
            )
        ]

    assert decoded(native.train_loader) == [
        ("u1", ["a"], "b"),
        ("u1", ["a", "b"], "c"),
        ("u2", ["b"], "a"),
    ]
    assert decoded(native.valid_loader) == [
        ("u1", ["a", "b", "c"], "d"),
        ("u2", ["b", "a"], "e"),
    ]
    assert decoded(native.test_loader) == [
        ("u1", ["b", "c", "d"], "e"),
        ("u2", ["b", "a", "e"], "f"),
    ]


def test_native_sampler_excludes_entire_train_but_not_heldout(tmp_path):
    native = load_recbole_sequential(benchmark(), tmp_path / "data", settings())
    u1 = list(native.user_tokens).index("u1")
    items = {token: i for i, token in enumerate(native.item_tokens)}
    sampler = native.train_loader._sampler
    values = sampler.sample_by_user_ids(
        np.array([u1]), np.array([items["b"]]), 1000
    ).tolist()
    assert set(values) == {items["d"], items["e"], items["f"]}


def test_dense_heldout_history_does_not_prevent_training_sampling(tmp_path):
    data = SimpleNamespace(
        user_tokens=np.array(["[PAD]", "u1"]),
        item_tokens=np.array(["[PAD]", "a", "b", "c", "d", "e"]),
        train={1: [1, 2, 3]},
        valid={1: 4},
        test={1: 5},
        manifest_sha256="dense-fixture",
    )
    native = load_recbole_sequential(data, tmp_path / "data", settings())
    items = {str(token): i for i, token in enumerate(native.item_tokens)}
    batch = next(iter(native.train_loader))
    negatives = batch["neg_item_id"].tolist()
    assert len(negatives) == 2
    assert set(negatives) <= {items["d"], items["e"]}
    for loader, excluded, target in (
        (native.valid_loader, {"a", "b", "c"}, "d"),
        (native.test_loader, {"a", "b", "c", "d"}, "e"),
    ):
        _, history, _, positive_i = next(iter(loader))
        assert {str(native.item_tokens[i]) for i in history[1].tolist()} == excluded
        assert positive_i.tolist() == [items[target]]


def test_native_eval_masks_full_history_and_preserves_targets(tmp_path):
    native = load_recbole_sequential(
        benchmark(), tmp_path / "data", settings(max_length=2)
    )
    for loader, expected in (
        (native.valid_loader, {"u1": {"a", "b", "c"}, "u2": {"a", "b"}}),
        (native.test_loader, {"u1": {"a", "b", "c", "d"}, "u2": {"a", "b", "e"}}),
    ):
        interaction, history, positive_u, positive_i = next(iter(loader))
        for row, user in enumerate(interaction["user_id"].tolist()):
            excluded = {
                str(native.item_tokens[item])
                for r, item in zip(*[x.tolist() for x in history], strict=True)
                if r == row
            }
            assert excluded == expected[str(native.user_tokens[user])]
        assert not set(
            zip(positive_u.tolist(), positive_i.tolist(), strict=True)
        ) & set(zip(history[0].tolist(), history[1].tolist(), strict=True))


def test_baseline_is_native_sasrec_and_residual_preserves_backbone(tmp_path):
    from recbole.model.sequential_recommender.sasrec import SASRec

    from recsysup.models.sasrec import ProfileSASRec

    native = load_recbole_sequential(benchmark(), tmp_path / "data", settings())
    pure = build_model(native, settings(), "sasrec")
    residual = build_model(native, settings(), "sasrec-user")
    assert type(pure) is SASRec
    assert isinstance(residual, ProfileSASRec)
    for name, value in pure.state_dict().items():
        torch.testing.assert_close(value, residual.state_dict()[name], rtol=0, atol=0)


def test_one_epoch_delegates_to_native_trainer_and_updates_parameters(
    tmp_path, monkeypatch
):
    from recsysup.training import engine

    fit = engine.fit_model
    updates = []

    def checked_fit(benchmark, model, *args, **kwargs):
        initial = {
            name: value.detach().clone() for name, value in model.named_parameters()
        }
        result = fit(benchmark, model, *args, **kwargs)
        updates.append(
            any(
                not torch.equal(initial[name], value)
                for name, value in model.named_parameters()
            )
        )
        assert all(torch.isfinite(value).all() for value in model.parameters())
        # Same embedding/table shapes do not make a different head count compatible.
        original_heads = benchmark.config["n_heads"]
        benchmark.config["n_heads"] = 1 if original_heads != 1 else 2
        try:
            with pytest.raises(ValueError, match="n_heads"):
                engine.load_checkpoint(result["checkpoint"], model, benchmark)
        finally:
            benchmark.config["n_heads"] = original_heads
        return result

    monkeypatch.setattr(engine, "fit_model", checked_fit)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = benchmark()
        data.item_tokens = np.array(
            [*data.item_tokens, *[f"i{i}" for i in range(7, 26)]]
        )
        data.train[2].extend(range(7, 26))
        result = train_sasrec(
            data,
            tmp_path / "run",
            settings=settings(),
            variant="sasrec",
            max_seconds=60,
            evaluate_test=False,
        )
        assert result["best_epoch"] >= 0
        assert "valid/ndcg@10" in result["metrics"]
        assert not any(k.startswith("test/") for k in result["metrics"])
        assert Path(result["checkpoint"]).exists()
        assert updates == [True]
    finally:
        torch.set_num_threads(previous)


def test_profile_variant_requires_profile_loss():
    with pytest.raises(ValueError, match="positive similarity_weight"):
        train_sasrec(
            benchmark(), Path("unused"), settings=settings(), variant="sasrec-profile"
        )
