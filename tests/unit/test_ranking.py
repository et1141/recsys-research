"""Analytic ranking/objective fixtures; no fitting or training diagnostics."""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from recsysup.training.ranking import (
    Benchmark,
    BPRSettings,
    evaluate,
    load_benchmark,
    load_checkpoint,
    objective,
    rank_candidates,
    save_checkpoint,
    similarity_penalty,
    user_metrics,
    validate_neighbours,
)


def test_metrics_hand_computed_multiple_relevant_items():
    metrics = user_metrics([8, 2, 4, 3, 9], {2, 3, 7}, ks=(1, 3, 5))
    ideal = 1 + 1 / math.log2(3) + 1 / math.log2(4)
    assert metrics["ndcg@5"] == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(5)) / ideal
    )
    assert metrics["ndcg@3"] == pytest.approx((1 / math.log2(3)) / ideal)
    assert metrics["recall@5"] == pytest.approx(2 / 3)
    assert metrics["hitrate@1"] == 0
    assert metrics["mrr@3"] == 0.5
    assert metrics["mrr@1"] == 0


def test_ties_reproducible_and_do_not_change_unequal_order():
    scores = np.array([999, 3, 3, 3, 2, 1.0])
    first = rank_candidates(scores, {2}, user=7, seed=0, k=20)
    assert first == rank_candidates(scores, {2}, user=7, seed=0, k=20)
    assert set(first[:2]) == {1, 3}
    assert first[2:] == [4, 5]
    assert (
        len(
            {
                tuple(rank_candidates(scores, set(), user=7, seed=s, k=20))
                for s in range(10)
            }
        )
        > 1
    )


def test_partition_topk_matches_full_sort_with_boundary_ties():
    scores = np.tile(np.arange(4, dtype=float), 25)
    excluded = {5, 16, 22}
    rng = np.random.default_rng(np.random.SeedSequence([3, 7]))
    tie_keys = rng.random(len(scores))
    reference = sorted(
        (i for i in range(1, len(scores)) if i not in excluded),
        key=lambda i: (-scores[i], tie_keys[i]),
    )[:20]
    assert rank_candidates(scores, excluded, user=7, seed=3, k=20) == reference


class TinyMF(torch.nn.Module):
    USER_ID, ITEM_ID, NEG_ITEM_ID = "user_id", "item_id", "neg_item_id"

    def __init__(self):
        super().__init__()
        self.user_embedding = torch.nn.Embedding.from_pretrained(
            torch.tensor([[0.0], [1.0], [2.0]]), freeze=False
        )
        self.item_embedding = torch.nn.Embedding.from_pretrained(
            torch.tensor([[100.0], [10.0], [9.0], [8.0], [7.0], [6.0]]), freeze=False
        )

    def calculate_loss(self, interaction):
        u = self.user_embedding(interaction[self.USER_ID])
        p = self.item_embedding(interaction[self.ITEM_ID])
        n = self.item_embedding(interaction[self.NEG_ITEM_ID])
        return torch.nn.functional.softplus(-(u * (p - n)).sum(dim=1)).mean()


def tiny_benchmark():
    return Benchmark(
        config=None,
        dataset=SimpleNamespace(
            field2id_token={
                "user_id": np.array(["[PAD]", "a", "b"]),
                "item_id": np.array(["[PAD]", "x", "y", "z", "cold", "extra"]),
            }
        ),
        train_loader=None,
        valid_loader=None,
        test_loader=None,
        train={1: {1}, 2: {1}},
        valid={1: {2}, 2: {3}},
        test={1: {3}, 2: {2}},
    )


def test_full_ranking_masks_and_per_user_mean(tmp_path):
    benchmark = tiny_benchmark()
    model = TinyMF()
    valid_path, test_path = tmp_path / "valid.jsonl", tmp_path / "test.jsonl"
    valid = evaluate(
        model, benchmark, split="valid", settings=BPRSettings(), output_path=valid_path
    )
    test = evaluate(
        model, benchmark, split="test", settings=BPRSettings(), output_path=test_path
    )
    val_rows = [json.loads(line) for line in valid_path.read_text().splitlines()]
    test_rows = [json.loads(line) for line in test_path.read_text().splitlines()]
    assert val_rows[0]["top_items"] == ["y", "z", "cold", "extra"]
    assert test_rows[0]["top_items"] == ["z", "cold", "extra"]
    assert test_rows[1]["top_items"] == ["y", "cold", "extra"]
    assert valid["valid/ndcg@10"] == pytest.approx((1 + 1 / math.log2(3)) / 2)
    assert test["test/ndcg@10"] == 1
    assert test["test/recall@20"] == 1


def test_similarity_has_full_neighbour_gradient_and_ignores_empty_rows():
    users = torch.tensor([[0.0], [1.0], [3.0], [7.0]], requires_grad=True)
    indices, weights = validate_neighbours(
        np.array([[0, 0], [2, 3], [0, 0], [0, 0]]),
        np.array([[0, 0], [0.25, 0.75], [0, 0], [0, 0]]),
        4,
    )
    # Mean = 6.0; squared distance (1 - 6)^2 = 25.
    penalty = similarity_penalty(users, torch.tensor([1, 1, 2]), indices, weights)
    assert penalty.item() == 25
    penalty.backward()
    assert users.grad is not None
    assert users.grad[:, 0].tolist() == [0, -10, 2.5, 7.5]


def test_empty_similarity_rows_produce_zero_gradient():
    users = torch.tensor([[0.0], [4.0]], requires_grad=True)
    indices, weights = validate_neighbours(
        np.zeros((2, 1), dtype=int), np.zeros((2, 1)), 2
    )
    similarity_penalty(users, torch.tensor([1]), indices, weights).backward()
    assert users.grad is not None
    assert torch.equal(users.grad, torch.zeros_like(users))


def test_objective_explicit_l2_and_similar_baseline():
    model = TinyMF()
    batch = {
        "user_id": torch.tensor([1, 2]),
        "item_id": torch.tensor([2, 3]),
        "neg_item_id": torch.tensor([4, 5]),
    }
    settings = BPRSettings(l2=0.1)
    loss, terms = objective(model, batch, settings)
    # Sampled squared norms: users=5, positives=145, negatives=85, divided by 2.
    assert terms["l2"].item() == 117.5
    expected_bpr = (
        torch.nn.functional.softplus(torch.tensor(-2.0))
        + torch.nn.functional.softplus(torch.tensor(-4.0))
    ) / 2
    assert loss.item() == pytest.approx(expected_bpr.item() + 11.75)
    neighbours = validate_neighbours(
        np.array([[0], [2], [1]]), np.array([[0.0], [1], [1]]), 3
    )
    sim_loss, sim_terms = objective(
        model, batch, BPRSettings(l2=0.1, similarity_weight=0.2), neighbours
    )
    assert sim_loss.item() == pytest.approx(loss.item() + 0.2)
    assert sim_terms["l2"].item() == terms["l2"].item()
    sim_loss.backward()
    assert model.user_embedding.weight.grad is not None
    assert torch.isfinite(model.user_embedding.weight.grad).all()


@pytest.mark.parametrize(
    "weights",
    [
        np.array([[0.0], [0.5], [0]]),
        np.array([[0.0], [-1], [0]]),
        np.array([[0.0], [np.nan], [0]]),
    ],
)
def test_invalid_neighbour_weights_rejected(weights):
    with pytest.raises(ValueError, match="weights|sum"):
        validate_neighbours(np.array([[0], [2], [1]]), weights, 3)


def test_checkpoint_restores_weights_and_rejects_changed_mapping(tmp_path):
    model, benchmark = TinyMF(), tiny_benchmark()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    path = tmp_path / "best.pt"
    save_checkpoint(
        path,
        model,
        optimizer,
        epoch=3,
        settings=BPRSettings(),
        benchmark=benchmark,
        best_score=0.4,
    )
    original = model.user_embedding.weight.detach().clone()
    with torch.no_grad():
        model.user_embedding.weight.add_(10)
    state = load_checkpoint(path, model, benchmark)
    assert torch.equal(model.user_embedding.weight, original)
    assert state["epoch"] == 3
    benchmark.user_tokens[1] = "different"
    with pytest.raises(ValueError, match="token map"):
        load_checkpoint(path, model, benchmark)


def test_recbole_fixed_splits_and_sampler_masks(tmp_path):
    directory = tmp_path / "fixture"
    directory.mkdir()
    # cold appears only in test; must survive the shared map.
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
    benchmark = load_benchmark(directory, "fixture", BPRSettings())
    assert set(benchmark.item_tokens) == {"[PAD]", "x", "y", "z", "cold"}
    for user in benchmark.valid:
        assert (
            set(benchmark.valid_loader.uid2history_item[user].tolist())
            == benchmark.train[user]
        )
        assert (
            set(benchmark.test_loader.uid2history_item[user].tolist())
            == benchmark.train[user] | benchmark.valid[user]
        )
        assert benchmark.train_loader._sampler.used_ids[user] == benchmark.train[user]


def test_recbole_metrics_match_hand_computed_fixture():
    from recsysup.recbole_compat import apply_numpy2_compat

    apply_numpy2_compat()
    from recbole.evaluator.metrics import MRR, NDCG, Hit, Recall

    hits = np.array([[False, True, False, True, False]])
    counts = np.array([3])
    own = user_metrics([8, 2, 4, 3, 9], {2, 3, 7}, ks=(5,))
    config = {"topk": [5], "metric_decimal_place": 10}
    assert NDCG(config).metric_info(hits, counts)[0, -1] == pytest.approx(own["ndcg@5"])
    assert Recall(config).metric_info(hits, counts)[0, -1] == pytest.approx(
        own["recall@5"]
    )
    assert Hit(config).metric_info(hits)[0, -1] == own["hitrate@5"]
    assert MRR(config).metric_info(hits)[0, -1] == own["mrr@5"]
