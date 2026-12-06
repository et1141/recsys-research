"""Profile-neighbour penalties on native RecBole models.

Architecture and prediction stay native. Each model reports
``loss_components -> {"base", "profile"}`` (profile unscaled) and trains on
``base + similarity_weight * profile``. The neighbour graph is a pair of
non-persistent buffers: runs attach it with ``set_neighbours`` and record its
hash, so checkpoints never carry it.
"""

import math

import numpy as np
import torch

from recsysup.models.lightgcn import LightGCN
from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.model.general_recommender.bpr import BPR


def nonnegative(config, key: str) -> float:
    value = float(config[key] or 0)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} must be finite and nonnegative")
    return value


def validate_neighbours(indices, weights, n_users: int):
    """Padded graph rows on internal ids: PAD row 0 empty, no PAD/self edges."""
    indices, weights = np.asarray(indices), np.asarray(weights, dtype=np.float64)
    if indices.ndim != 2 or indices.shape[0] != n_users or indices.shape[1] == 0:
        raise ValueError("neighbour indices must have shape (n_users, k >= 1)")
    if weights.shape != indices.shape:
        raise ValueError("neighbour weights must match the indices shape")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("neighbour indices must be integers")
    if (indices < 0).any() or (indices >= n_users).any():
        raise ValueError("neighbour index outside the user map")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("neighbour weights must be finite and nonnegative")
    rows = np.arange(n_users)[:, None]
    if ((weights > 0) & ((indices == 0) | (indices == rows) | (rows == 0))).any():
        raise ValueError("weighted edges must exclude PAD and self edges")
    sums = weights.sum(axis=1)
    if not (np.isclose(sums, 0, atol=1e-6) | np.isclose(sums, 1, atol=1e-6)).all():
        raise ValueError("neighbour weights must sum to zero or one per row")
    return torch.as_tensor(indices, dtype=torch.long), torch.as_tensor(
        weights, dtype=torch.float32
    )


def similarity_penalty(embeddings, users, indices, weights):
    """Mean over unique batch users with neighbours of ||e_u - sum_v w_uv e_v||^2."""
    users = users.unique()
    users = users[weights[users].sum(dim=1) > 0]
    if users.numel() == 0:
        return embeddings.sum() * 0
    means = (embeddings[indices[users]] * weights[users, :, None]).sum(dim=1)
    return (embeddings[users] - means).square().sum(dim=1).mean()


class ProfileLoss:
    """Mixin placed before the native class: ``class X(ProfileLoss, Native)``."""

    n_users: int

    def init_profiles(self, config):
        self.similarity_weight = nonnegative(config, "similarity_weight")
        self.register_buffer("neighbour_indices", None, persistent=False)
        self.register_buffer("neighbour_weights", None, persistent=False)

    def set_neighbours(self, indices, weights):
        indices, weights = validate_neighbours(indices, weights, self.n_users)
        device = next(self.parameters()).device
        self.neighbour_indices = indices.to(device)
        self.neighbour_weights = weights.to(device)

    def require_graph(self):
        if self.neighbour_indices is None:
            raise ValueError("similarity_weight > 0 requires set_neighbours")

    def profile_loss(self, embeddings, users):
        if self.similarity_weight == 0:
            return embeddings.sum() * 0
        self.require_graph()
        return similarity_penalty(
            embeddings, users, self.neighbour_indices, self.neighbour_weights
        )

    def calculate_loss(self, interaction):
        parts = self.loss_components(interaction)
        return parts["base"] + self.similarity_weight * parts["profile"]


class ProfileBPR(ProfileLoss, BPR):
    """Native BPR plus sampled squared L2 (``l2``) and the mean penalty."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.l2 = nonnegative(config, "l2")
        self.init_profiles(config)

    def loss_components(self, interaction):
        users = interaction[self.USER_ID]
        regularizer = (
            self.user_embedding(users).square().sum()
            + self.item_embedding(interaction[self.ITEM_ID]).square().sum()
            + self.item_embedding(interaction[self.NEG_ITEM_ID]).square().sum()
        ) / len(users)
        base = BPR.calculate_loss(self, interaction) + self.l2 * regularizer
        profile = self.profile_loss(self.user_embedding.weight, users)
        return {"base": base, "profile": profile}


class ProfileLightGCN(ProfileLoss, LightGCN):
    """Native LightGCN loss; penalty on final propagated user vectors.

    One propagation per batch serves both terms (RecBole's loss, inlined).
    """

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.init_profiles(config)

    def loss_components(self, interaction):
        self.restore_user_e, self.restore_item_e = None, None
        users = interaction[self.USER_ID]
        positive = interaction[self.ITEM_ID]
        negative = interaction[self.NEG_ITEM_ID]
        user_all, item_all = self.forward()
        anchors = user_all[users]
        base = self.mf_loss(
            (anchors * item_all[positive]).sum(dim=1),
            (anchors * item_all[negative]).sum(dim=1),
        ) + self.reg_weight * self.reg_loss(
            self.user_embedding(users),
            self.item_embedding(positive),
            self.item_embedding(negative),
            require_pow=self.require_pow,
        )
        return {"base": base, "profile": self.profile_loss(user_all, users)}
