"""Research loss extensions; architecture and prediction remain in RecBole."""

import torch

from recsysup.models.lightgcn import LightGCN
from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.model.general_recommender.bpr import BPR


def similarity_penalty(user_embeddings, users, indices, weights):
    """Unique profiled batch users; gradients also reach their neighbours."""
    users = users.unique()
    users = users[weights[users].sum(dim=1) > 0]
    if users.numel() == 0:
        return user_embeddings.sum() * 0
    means = (user_embeddings[indices[users]] * weights[users, :, None]).sum(dim=1)
    return (user_embeddings[users] - means).square().sum(dim=1).mean()


class ProfileLoss(torch.nn.Module):
    """Non-trainable neighbour buffers are part of the native checkpoint."""

    n_users: int
    device: torch.device
    neighbour_indices: torch.Tensor
    neighbour_weights: torch.Tensor

    def init_profiles(self, config):
        self.profile_weight = float(config["similarity_weight"] or 0)
        self.register_buffer(
            "neighbour_indices", torch.zeros(self.n_users, 0, dtype=torch.long)
        )
        self.register_buffer("neighbour_weights", torch.zeros(self.n_users, 0))

    def set_neighbours(self, indices, weights):
        from recsysup.training.ranking import validate_neighbours

        indices, weights = validate_neighbours(indices, weights, self.n_users)
        self.neighbour_indices = indices.to(self.device)
        self.neighbour_weights = weights.to(self.device)

    def profile_loss(self, embeddings, users):
        if not self.profile_weight:
            return embeddings.sum() * 0
        return self.profile_weight * self._raw_profile_loss(embeddings, users)

    def _raw_profile_loss(self, embeddings, users):
        if self.neighbour_indices.shape[1] == 0:
            raise ValueError("similarity_weight requires neighbours")
        return similarity_penalty(
            embeddings, users, self.neighbour_indices, self.neighbour_weights
        )

    def load_state_dict(self, state_dict, strict=True, assign=False):
        for key in ("neighbour_indices", "neighbour_weights"):
            if key in state_dict:
                setattr(
                    self, key, torch.empty_like(state_dict[key], device=self.device)
                )
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class ProfileBPR(ProfileLoss, BPR):
    """RecBole BPR plus sampled squared L2 and optional profile loss."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.l2 = float(config["l2"] or 0)
        self.init_profiles(config)

    def calculate_loss(self, interaction):
        users = interaction[self.USER_ID]
        regularizer = (
            self.user_embedding(users).square().sum()
            + self.item_embedding(interaction[self.ITEM_ID]).square().sum()
            + self.item_embedding(interaction[self.NEG_ITEM_ID]).square().sum()
        ) / len(users)
        return (
            super().calculate_loss(interaction)
            + self.l2 * regularizer
            + self.profile_loss(self.user_embedding.weight, users)
        )


class ProfileLightGCN(ProfileLoss, LightGCN):
    """Native LightGCN loss plus a penalty on final propagated user vectors."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.init_profiles(config)

    def calculate_loss(self, interaction):
        if not self.profile_weight:
            return super().calculate_loss(interaction)
        loss, _ = self.calculate_loss_with_components(interaction)
        return loss

    def calculate_loss_with_components(self, interaction):
        """Use one propagation for the loss and report its named batch means."""
        self.restore_user_e, self.restore_item_e = None, None
        users = interaction[self.USER_ID]
        positive = interaction[self.ITEM_ID]
        negative = interaction[self.NEG_ITEM_ID]
        user_embeddings, item_embeddings = self.forward()
        anchors = user_embeddings[users]

        # RecBole 1.2's LightGCN selects BPR and regularization samples separately.
        bpr = self.mf_loss(
            (anchors * item_embeddings[positive]).sum(dim=1),
            (anchors * item_embeddings[negative]).sum(dim=1),
        )
        l2 = self.reg_weight * self.reg_loss(
            self.user_embedding(users),
            self.item_embedding(positive),
            self.item_embedding(negative),
            require_pow=self.require_pow,
        )
        loss = bpr + l2
        components = {"train/bpr": bpr, "train/l2_weighted": l2}
        if self.profile_weight:
            raw_profile = self._raw_profile_loss(user_embeddings, users)
            weighted_profile = self.profile_weight * raw_profile
            loss = loss + weighted_profile
            components["train/profile_raw"] = raw_profile
            components["train/profile_weighted"] = weighted_profile
        return loss, components
