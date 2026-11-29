"""Analytical loss and gradient checks for pairwise profile BPR."""

import numpy as np
import pytest
import torch

from recsysup.models.profile import (
    PairwiseProfileBPR,
    ProfileBPR,
    pairwise_similarity_penalty,
    similarity_penalty,
)


def test_pairwise_loss_sums_latent_dimensions_and_updates_both_endpoints():
    embeddings = torch.tensor(
        [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [-1.0, 0.0]], requires_grad=True
    )
    indices = torch.tensor([[0, 0], [2, 3], [0, 0], [0, 0]])
    weights = torch.tensor([[0.0, 0.0], [0.25, 0.75], [0.0, 0.0], [0.0, 0.0]])
    users = torch.tensor([1, 1])
    loss = pairwise_similarity_penalty(embeddings, users, indices, weights)
    # Each squared distance is 8. The barycenter squared distance is only 2.
    assert loss.item() == 8
    assert similarity_penalty(embeddings, users, indices, weights).item() == 2
    loss.backward()
    assert embeddings.grad is not None
    torch.testing.assert_close(embeddings.grad[1], torch.tensor([2.0, 2.0]))
    torch.testing.assert_close(embeddings.grad[2], torch.tensor([1.0, 1.0]))
    torch.testing.assert_close(embeddings.grad[3], torch.tensor([-3.0, -3.0]))
    torch.testing.assert_close(embeddings.grad.sum(0), torch.zeros(2))


def test_unique_user_mean_includes_users_without_edges():
    embeddings = torch.tensor([[0.0], [1.0], [3.0]], requires_grad=True)
    indices = torch.tensor([[0], [2], [0]])
    weights = torch.tensor([[0.0], [1.0], [0.0]])
    loss = pairwise_similarity_penalty(
        embeddings, torch.tensor([1, 1, 2]), indices, weights
    )
    assert loss.item() == 2
    loss.backward()
    torch.testing.assert_close(embeddings.grad, torch.tensor([[0.0], [-2.0], [2.0]]))


@pytest.mark.parametrize(
    "users", [torch.tensor([1]), torch.tensor([], dtype=torch.long)]
)
def test_no_edges_or_empty_batch_has_finite_zero_gradients(users):
    embeddings = torch.tensor([[0.0], [1.0]], requires_grad=True)
    loss = pairwise_similarity_penalty(
        embeddings, users, torch.zeros((2, 2), dtype=torch.long), torch.zeros((2, 2))
    )
    assert loss.item() == 0
    loss.backward()
    torch.testing.assert_close(embeddings.grad, torch.zeros_like(embeddings))


class Dataset:
    @staticmethod
    def num(field):
        return {"user_id": 4, "item_id": 6}[field]


def model_config(weight):
    return {
        "USER_ID_FIELD": "user_id",
        "ITEM_ID_FIELD": "item_id",
        "NEG_PREFIX": "neg_",
        "device": torch.device("cpu"),
        "embedding_size": 3,
        "l2": 0.03,
        "similarity_weight": weight,
    }


def test_zero_lambda_matches_original_loss_and_gradients():
    from recbole.data.interaction import Interaction

    torch.manual_seed(11)
    reference = ProfileBPR(model_config(0), Dataset())
    changed = PairwiseProfileBPR(model_config(0), Dataset())
    changed.load_state_dict(reference.state_dict())
    changed.set_neighbours(
        np.array([[0], [2], [1], [1]]), np.array([[0], [1], [1], [1]], dtype=np.float32)
    )
    batch = Interaction(
        {
            "user_id": torch.tensor([1, 1, 2]),
            "item_id": torch.tensor([1, 2, 3]),
            "neg_item_id": torch.tensor([4, 5, 1]),
        }
    )
    expected, actual = reference.calculate_loss(batch), changed.calculate_loss(batch)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    expected.backward()
    actual.backward()
    for (old_name, old), (new_name, new) in zip(
        reference.named_parameters(), changed.named_parameters(), strict=True
    ):
        assert old_name == new_name
        torch.testing.assert_close(new.grad, old.grad, rtol=0, atol=0)


def test_subclass_scales_pairwise_loss_and_requires_neighbours():
    model = PairwiseProfileBPR(model_config(0.3), Dataset())
    embeddings = torch.tensor([[0.0], [1.0], [3.0], [4.0]], requires_grad=True)
    with pytest.raises(ValueError, match="requires neighbours"):
        model.profile_loss(embeddings, torch.tensor([1]))
    model.set_neighbours(
        np.array([[0], [2], [1], [1]]), np.array([[0], [1], [1], [1]], dtype=np.float32)
    )
    loss = model.profile_loss(embeddings, torch.tensor([1, 1, 2]))
    assert loss.item() == pytest.approx(1.2)
    loss.backward()
    torch.testing.assert_close(
        embeddings.grad, torch.tensor([[0.0], [-1.2], [1.2], [0.0]])
    )
