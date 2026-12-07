"""Neighbour consistency penalties on native RecBole sequential models (from 007).

Per batch, each anchor row whose user has neighbours samples ONE neighbour from
the fixed normalized weights, so the penalty is an unbiased estimate of the
weighted all-neighbour loss. The neighbour is encoded from its TRAIN context
(``set_train_contexts``: last ``max_length`` stage-train items) with ordinary
training dropout.

- ``query``: mean squared error per hidden dimension between the anchor query
  and the neighbour query.
- ``target``: squared difference of the BPR margins of both queries on the
  anchor's own (positive, negative) item pair.
- ``query-mean`` (014): mean squared error per hidden dimension between the
  anchor query and the weighted mean of ALL its neighbours' queries. The
  neighbour queries are encoded once per epoch (``start_epoch``) in eval mode,
  without gradient, from the same TRAIN contexts: the anchor is pulled toward a
  fixed target for one epoch. Exact per-batch means with gradient would need up
  to k extra forward passes per row.

With ``similarity_weight = 0`` the loss returns before any sampling or extra
forward pass, so training equals the native model and consumes the same RNG.
"""

import torch

from recsysup.methods import NEIGHBOUR_MODES as MODES
from recsysup.models.profile import ProfileLoss
from recsysup.recbole_compat import apply_numpy2_compat

apply_numpy2_compat()
from recbole.model.sequential_recommender.gru4rec import GRU4Rec
from recbole.model.sequential_recommender.sasrec import SASRec


class NeighbourSequentialMixin(ProfileLoss):
    """Put first in the bases: ``class X(NeighbourSequentialMixin, Native)``."""

    def __init__(self, config, dataset):
        super().__init__(config, dataset)
        if self.loss_type != "BPR":
            raise ValueError(f"{type(self).__name__} requires loss_type BPR")
        self.n_users = dataset.user_num
        self.init_profiles(config)
        self.neighbour_mode = config["neighbour_mode"]
        if self.neighbour_mode not in MODES and (
            self.neighbour_mode is not None or self.similarity_weight > 0
        ):
            raise ValueError(f"neighbour_mode must be one of {MODES}")
        self.register_buffer("train_sequences", None, persistent=False)
        self.register_buffer("train_lengths", None, persistent=False)
        self.register_buffer("neighbour_means", None, persistent=False)

    def set_neighbours(self, indices, weights):
        super().set_neighbours(indices, weights)
        self.neighbour_means = None
        self.check_neighbour_contexts()

    def set_train_contexts(self, sequences, lengths):
        sequences, lengths = torch.as_tensor(sequences), torch.as_tensor(lengths)
        if sequences.is_floating_point() or lengths.is_floating_point():
            raise ValueError("TRAIN contexts must contain integers")
        if sequences.shape != (self.n_users, self.max_seq_length):
            raise ValueError("TRAIN sequences must have shape (n_users, max_length)")
        if lengths.shape != (self.n_users,) or lengths[0] != 0:
            raise ValueError("TRAIN lengths must have shape (n_users,), PAD empty")
        if ((lengths < 0) | (lengths > self.max_seq_length)).any():
            raise ValueError("TRAIN lengths exceed max_length")
        if ((sequences < 0) | (sequences >= self.n_items)).any():
            raise ValueError("TRAIN item ids out of bounds")
        positions = torch.arange(self.max_seq_length, device=lengths.device)
        active = positions[None, :] < lengths[:, None]
        if ((sequences == 0) == active).any():
            raise ValueError("TRAIN contexts must be nonzero prefixes, then PAD")
        device = next(self.parameters()).device
        self.train_sequences = sequences.long().to(device)
        self.train_lengths = lengths.long().to(device)
        self.neighbour_means = None
        self.check_neighbour_contexts()

    def check_neighbour_contexts(self):
        if self.neighbour_indices is None or self.train_lengths is None:
            return
        neighbours = self.neighbour_indices[self.neighbour_weights > 0]
        if (self.train_lengths[neighbours] == 0).any():
            raise ValueError("weighted neighbours must have nonempty TRAIN contexts")

    @torch.no_grad()
    def start_epoch(self, batch_size: int = 4096):
        """``query-mean``: refresh each user's weighted neighbour-mean query."""
        if self.neighbour_mode != "query-mean" or self.similarity_weight == 0:
            return
        self.require_graph()
        if self.train_lengths is None:
            raise ValueError("similarity_weight > 0 requires set_train_contexts")
        training = self.training
        self.eval()
        try:
            queries = None
            users = (self.train_lengths > 0).nonzero().squeeze(1)
            if len(users) == 0:
                self.neighbour_means = None
                return
            for start in range(0, len(users), batch_size):
                chunk = users[start : start + batch_size]
                out = self.forward(
                    self.train_sequences[chunk], self.train_lengths[chunk]
                )
                if queries is None:
                    queries = out.new_zeros((self.n_users, out.shape[1]))
                queries[chunk] = out
            means = queries.new_zeros(queries.shape)
            for start in range(0, self.n_users, batch_size):
                end = min(start + batch_size, self.n_users)
                idx = self.neighbour_indices[start:end]
                w = self.neighbour_weights[start:end, :, None].to(queries.dtype)
                means[start:end] = (queries[idx] * w).sum(1)
            self.neighbour_means = means
        finally:
            self.train(training)

    def loss_components(self, interaction):
        query = self.forward(interaction[self.ITEM_SEQ], interaction[self.ITEM_SEQ_LEN])
        items = (
            self.item_embedding(interaction[self.POS_ITEM_ID]),
            self.item_embedding(interaction[self.NEG_ITEM_ID]),
        )
        positive, negative = ((query * item).sum(-1) for item in items)
        return {
            "base": self.loss_fct(positive, negative),
            "profile": self.neighbour_loss(
                interaction, query, positive - negative, items
            ),
        }

    def neighbour_loss(self, interaction, query, margin, items):
        zero = query.sum() * 0
        if self.similarity_weight == 0:
            return zero
        self.require_graph()
        if self.train_lengths is None:
            raise ValueError("similarity_weight > 0 requires set_train_contexts")
        users = interaction[self.USER_ID]
        weights = self.neighbour_weights[users]
        eligible = weights.sum(dim=1) > 0
        if not eligible.any():
            return zero
        if self.neighbour_mode == "query-mean":
            if self.neighbour_means is None:
                raise ValueError("query-mean requires start_epoch before training")
            target = self.neighbour_means[users[eligible]]
            return (query[eligible] - target).square().mean()
        choices = torch.multinomial(weights[eligible], 1).squeeze(1)
        neighbours = self.neighbour_indices[users[eligible], choices]
        other = self.forward(
            self.train_sequences[neighbours], self.train_lengths[neighbours]
        )
        if self.neighbour_mode == "query":
            return (query[eligible] - other).square().mean()
        positive, negative = ((other * item[eligible]).sum(-1) for item in items)
        return (margin[eligible] - (positive - negative)).square().mean()


class NeighbourSASRec(NeighbourSequentialMixin, SASRec):
    pass


class NeighbourGRU4Rec(NeighbourSequentialMixin, GRU4Rec):
    pass
