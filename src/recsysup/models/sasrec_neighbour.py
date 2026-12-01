"""Controlled neighbourhood objectives on the native RecBole SASRec backbone.

``residual`` and ``static`` add the same learned user residual. ``query`` and
``target`` retain native SASRec capacity. All graph objectives average over
eligible batch anchors and sample one directed neighbour from fixed normalized
weights. Thus each is an unbiased estimate of its weighted all-neighbour loss.
Query/static distance is mean squared error per hidden dimension; target loss
is squared error between scalar BPR margins on the anchor's SAME item pair.
Both context encodings use ordinary training dropout, with independent masks.

Graph and TRAIN-only last-prefix contexts are external, nonpersistent buffers:
checkpoint callers must restore and hash the same inputs. Constructing residual
models consumes extra RNG for the user table; initialize compared backbones with
the same seed before each constructor, then reseed the training/sampling stream.
"""

import math

import torch
from torch import nn

from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.model.sequential_recommender.sasrec import SASRec


class NeighbourSASRec(SASRec):
    """Native BPR SASRec with one explicitly selected neighbourhood treatment."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        self.neighbour_mode = config["neighbour_mode"] or "residual"
        if self.neighbour_mode not in {"residual", "static", "query", "target"}:
            raise ValueError(
                "neighbour_mode must be residual, static, query, or target"
            )
        weight = config["similarity_weight"]
        self.similarity_weight = float(0.0 if weight is None else weight)
        if not math.isfinite(self.similarity_weight) or self.similarity_weight < 0:
            raise ValueError("similarity_weight must be finite and nonnegative")
        if self.loss_type != "BPR":
            raise ValueError("NeighbourSASRec requires native BPR loss")
        if self.neighbour_mode == "residual" and self.similarity_weight != 0:
            raise ValueError("residual control requires similarity_weight=0")
        self.n_users = dataset.user_num
        self.user_embedding = None
        if self.neighbour_mode in {"residual", "static"}:
            self.user_embedding = nn.Embedding(
                self.n_users, self.hidden_size, padding_idx=0
            )
            self._init_weights(self.user_embedding)
            with torch.no_grad():
                self.user_embedding.weight[0].zero_()
        for name in (
            "neighbour_indices",
            "neighbour_weights",
            "train_sequences",
            "train_lengths",
        ):
            self.register_buffer(name, None, persistent=False)

    def _integers(self, value, name):
        value = torch.as_tensor(value, device=self.item_embedding.weight.device)
        if value.dtype == torch.bool or value.is_floating_point() or value.is_complex():
            raise ValueError(f"{name} must contain integers")
        return value.long()

    def set_neighbours(self, indices, weights):
        indices = self._integers(indices, "neighbour indices")
        weights = torch.as_tensor(
            weights, dtype=self.item_embedding.weight.dtype, device=indices.device
        )
        if (
            indices.ndim != 2
            or indices.shape[0] != self.n_users
            or indices.shape[1] == 0
        ):
            raise ValueError(
                "neighbour indices must have shape (n_users, positive topk)"
            )
        if (
            weights.shape != indices.shape
            or not torch.isfinite(weights).all()
            or (weights < 0).any()
        ):
            raise ValueError(
                "neighbour weights must match indices and be finite nonnegative"
            )
        if ((indices < 0) | (indices >= self.n_users)).any():
            raise ValueError("neighbour indices out of bounds")
        active = weights > 0
        rows = torch.arange(self.n_users, device=indices.device)[:, None]
        if (active & ((indices == 0) | (indices == rows) | (rows == 0))).any():
            raise ValueError("positive neighbour edges must exclude PAD and self edges")
        sums = weights.sum(dim=1)
        if not (
            (sums == 0)
            | torch.isclose(sums, torch.ones_like(sums), atol=1e-6, rtol=1e-6)
        ).all():
            raise ValueError("neighbour weights must sum to zero or one in each row")
        if (
            self.train_lengths is not None
            and (self.train_lengths[indices[active]] == 0).any()
        ):
            raise ValueError("actual neighbours must have nonempty TRAIN contexts")
        self.neighbour_indices = indices.clone()
        self.neighbour_weights = weights.clone()

    def set_train_contexts(self, sequences, lengths):
        sequences = self._integers(sequences, "TRAIN sequences")
        lengths = self._integers(lengths, "TRAIN lengths")
        if sequences.ndim != 2 or sequences.shape[0] != self.n_users:
            raise ValueError("TRAIN sequences must have shape (n_users, max_length)")
        if sequences.shape[1] != self.max_seq_length:
            raise ValueError("TRAIN sequence width must equal model max_length")
        if (
            lengths.shape != (self.n_users,)
            or ((lengths < 0) | (lengths > sequences.shape[1])).any()
        ):
            raise ValueError("TRAIN lengths have invalid shape or exceed max_length")
        if ((sequences < 0) | (sequences >= self.n_items)).any():
            raise ValueError("TRAIN item tokens out of bounds")
        positions = torch.arange(sequences.shape[1], device=sequences.device)[None, :]
        active = positions < lengths[:, None]
        if ((active & (sequences == 0)) | (~active & (sequences != 0))).any():
            raise ValueError("TRAIN contexts must be nonzero prefixes followed by PAD")
        if lengths[0] != 0:
            raise ValueError("PAD user must have an empty TRAIN context")
        if self.neighbour_weights is not None:
            neighbours = self.neighbour_indices[self.neighbour_weights > 0]
            if (lengths[neighbours] == 0).any():
                raise ValueError("actual neighbours must have nonempty TRAIN contexts")
        self.train_sequences = sequences.clone()
        self.train_lengths = lengths.clone()

    def query(self, interaction):
        query = self.forward(interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN])
        if self.user_embedding is not None:
            query = query + self.user_embedding(interaction[self.USER_ID])
        return query

    def neighbourhood_loss(self, interaction, query=None, positive=None, negative=None):
        """Return the unscaled sampled penalty; zero-degree anchors are excluded."""
        if self.neighbour_mode == "residual" or self.similarity_weight == 0:
            return self.item_embedding.weight.sum() * 0
        if self.neighbour_indices is None:
            raise ValueError(
                "set_neighbours is required for neighbourhood regularization"
            )
        users = interaction[self.USER_ID]
        weights = self.neighbour_weights[users]
        eligible = weights.sum(dim=1) > 0
        if not eligible.any():
            return self.item_embedding.weight.sum() * 0
        # No all-zero row reaches multinomial, and positive PAD edges are rejected.
        choices = torch.multinomial(weights[eligible], 1).squeeze(1)
        neighbours = self.neighbour_indices[users[eligible], choices]
        if self.neighbour_mode == "static":
            return (
                (self.user_embedding(users[eligible]) - self.user_embedding(neighbours))
                .square()
                .mean()
            )
        if self.train_sequences is None:
            raise ValueError(
                "set_train_contexts is required for query/target regularization"
            )
        if query is None:
            query = self.query(interaction)
        neighbour_query = self.forward(
            self.train_sequences[neighbours], self.train_lengths[neighbours]
        )
        if self.neighbour_mode == "query":
            return (query[eligible] - neighbour_query).square().mean()
        if positive is None:
            positive = self.item_embedding(interaction[self.POS_ITEM_ID])
        if negative is None:
            negative = self.item_embedding(interaction[self.NEG_ITEM_ID])
        pair = (positive - negative)[eligible]
        anchor_margin = (query[eligible] * pair).sum(-1)
        neighbour_margin = (neighbour_query * pair).sum(-1)
        return (anchor_margin - neighbour_margin).square().mean()

    def calculate_loss(self, interaction):
        query = self.query(interaction)
        positive = self.item_embedding(interaction[self.POS_ITEM_ID])
        negative = self.item_embedding(interaction[self.NEG_ITEM_ID])
        base = self.loss_fct((query * positive).sum(-1), (query * negative).sum(-1))
        return base + self.similarity_weight * self.neighbourhood_loss(
            interaction, query, positive, negative
        )

    def predict(self, interaction):
        return (
            self.query(interaction) * self.item_embedding(interaction[self.ITEM_ID])
        ).sum(-1)

    def full_sort_predict(self, interaction):
        return self.query(interaction) @ self.item_embedding.weight.T
