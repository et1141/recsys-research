"""RecBole SASRec with a static user residual and optional profile penalty.

The native backbone replaces the historical exp007 author-style transformer.
Historical checkpoints require their archived source.
"""

import torch
from torch import nn

from recsysup.models.profile import ProfileLoss
from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()

from recbole.model.sequential_recommender.sasrec import SASRec


class ProfileSASRec(ProfileLoss, SASRec):
    """Add p_u only to the output query; regularize it against fixed neighbours."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.user_embedding = nn.Embedding(
            dataset.user_num, self.hidden_size, padding_idx=0
        )
        self._init_weights(self.user_embedding)
        with torch.no_grad():
            self.user_embedding.weight[0].zero_()
        self.n_users = dataset.user_num
        self.init_profiles(config)

    def query(self, interaction):
        return self.forward(
            interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN]
        ) + self.user_embedding(interaction[self.USER_ID])

    def calculate_loss(self, interaction):
        query = self.query(interaction)
        if self.loss_type == "BPR":
            positive = self.item_embedding(interaction[self.POS_ITEM_ID])
            negative = self.item_embedding(interaction[self.NEG_ITEM_ID])
            loss = self.loss_fct((query * positive).sum(-1), (query * negative).sum(-1))
        else:
            loss = self.loss_fct(
                query @ self.item_embedding.weight.T, interaction[self.POS_ITEM_ID]
            )
        return loss + self.profile_loss(
            self.user_embedding.weight, interaction[self.USER_ID]
        )

    def predict(self, interaction):
        return (
            self.query(interaction) * self.item_embedding(interaction[self.ITEM_ID])
        ).sum(-1)

    def full_sort_predict(self, interaction):
        return self.query(interaction) @ self.item_embedding.weight.T
